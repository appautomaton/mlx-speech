"""Pure-MLX checkpoint loading, mixed-precision quantization, and remapping for Cohere Transcribe 2."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from ...checkpoints.sharded import load_state_dict
from .config import CohereAsrV2Config

_ENC_LAYER_RE = re.compile(r"^encoder\.layers\.(\d+)\.")
_SUPPORTED_AFFINE_BITS = (4, 6, 8)
_SUPPORTED_GROUP_SIZES = (32, 64, 128)
_DEFAULT_HIGH_PRECISION_ENCODER_LAYERS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 24, 47)


@dataclass(frozen=True)
class CohereAsrV2QuantizationConfig:
    """Mixed-precision MLX quantization policy for Cohere Transcribe 2.

    The default recipe (`mix6-early8-rest32-dec16`) keeps `alignment_head` in FP32,
    the full decoder, tied embeddings, encoder bridge, subsampling, norms, and depthwise
    convolutions in BF16, sensitive encoder layers (`0..8`, `24`, `47`) in affine 8-bit
    (`group_size=32`), and the remaining encoder linear projections in affine 6-bit
    (`group_size=32`).
    """

    bits: int = 6
    group_size: int = 32
    mode: str = "affine"
    high_precision_encoder_layers: tuple[int, ...] = _DEFAULT_HIGH_PRECISION_ENCODER_LAYERS
    high_precision_bits: int = 8
    high_precision_group_size: int = 32
    quantize_decoder: bool = False
    quantize_embeddings: bool = False
    recipe: str = "mix6-early8-rest32-dec16"

    def __post_init__(self) -> None:
        if self.mode not in ("affine", "mxfp8"):
            raise ValueError(f"Unsupported quantization mode: {self.mode!r}")
        if self.mode == "mxfp8":
            if self.bits != 8 or self.group_size != 32:
                raise ValueError("mxfp8 requires bits=8 and group_size=32")
            if self.high_precision_encoder_layers and (
                self.high_precision_bits != 8 or self.high_precision_group_size != 32
            ):
                raise ValueError("mxfp8 high-precision layers require bits=8 and group_size=32")
        else:
            if self.bits not in _SUPPORTED_AFFINE_BITS:
                raise ValueError(
                    f"Unsupported affine bits={self.bits}; expected one of {_SUPPORTED_AFFINE_BITS}"
                )
            if self.group_size not in _SUPPORTED_GROUP_SIZES:
                raise ValueError(
                    f"Unsupported group_size={self.group_size}; expected one of {_SUPPORTED_GROUP_SIZES}"
                )
            if self.high_precision_bits not in _SUPPORTED_AFFINE_BITS:
                raise ValueError(
                    f"Unsupported high_precision_bits={self.high_precision_bits}; "
                    f"expected one of {_SUPPORTED_AFFINE_BITS}"
                )
            if self.high_precision_group_size not in _SUPPORTED_GROUP_SIZES:
                raise ValueError(
                    f"Unsupported high_precision_group_size={self.high_precision_group_size}; "
                    f"expected one of {_SUPPORTED_GROUP_SIZES}"
                )
        if any(idx < 0 for idx in self.high_precision_encoder_layers):
            raise ValueError("high_precision_encoder_layers indices must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "bits": self.bits,
            "group_size": self.group_size,
            "mode": self.mode,
            "high_precision_encoder_layers": list(self.high_precision_encoder_layers),
            "high_precision_bits": self.high_precision_bits,
            "high_precision_group_size": self.high_precision_group_size,
            "quantize_decoder": self.quantize_decoder,
            "quantize_embeddings": self.quantize_embeddings,
            "recipe": self.recipe,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CohereAsrV2QuantizationConfig":
        raw_layers = data.get("high_precision_encoder_layers")
        layers = (
            tuple(int(i) for i in raw_layers)
            if raw_layers is not None
            else ()
        )
        bits = int(data.get("bits", 6))
        group_size = int(data.get("group_size", 32))
        return cls(
            bits=bits,
            group_size=group_size,
            mode=str(data.get("mode", "affine")),
            high_precision_encoder_layers=layers,
            high_precision_bits=int(data.get("high_precision_bits", bits)),
            high_precision_group_size=int(data.get("high_precision_group_size", group_size)),
            quantize_decoder=bool(data.get("quantize_decoder", False)),
            quantize_embeddings=bool(data.get("quantize_embeddings", False)),
            recipe=str(data.get("recipe", f"int{bits}-g{group_size}")),
        )


def get_cohere_asr_v2_quantization(
    config: CohereAsrV2Config,
) -> CohereAsrV2QuantizationConfig | None:
    payload = config.extra.get("quantization")
    if not isinstance(payload, dict):
        return None
    return CohereAsrV2QuantizationConfig.from_dict(payload)


def quantize_cohere_asr_v2_model(
    model: nn.Module,
    quantization: CohereAsrV2QuantizationConfig | None = None,
    *,
    state_dict: dict[str, mx.array] | None = None,
) -> nn.Module:
    """Apply or reconstruct MLX mixed-precision quantization on a Cohere Transcribe 2 model.

    When `state_dict` is provided (checkpoint load path), per-module `(bits, group_size, mode)`
    are derived directly from the saved `.weight`, `.scales`, and `.biases` tensors so any
    uniform or mixed-precision MLX checkpoint reconstructs cleanly under strict validation.
    """
    if state_dict is not None:
        default_mode = quantization.mode if quantization is not None else "affine"

        def _from_state_dict(path: str, module: Any) -> bool | dict[str, Any]:
            if not isinstance(module, (nn.Linear, nn.Embedding)):
                return False
            scales_key = f"{path}.scales"
            if scales_key not in state_dict:
                return False
            weight_key = f"{path}.weight"
            if weight_key not in state_dict:
                raise ValueError(f"Quantized module {path!r} is missing {weight_key!r}")
            in_dim = int(module.weight.shape[-1])
            scale_groups = int(state_dict[scales_key].shape[-1])
            packed_cols = int(state_dict[weight_key].shape[-1])
            if scale_groups <= 0 or in_dim % scale_groups != 0:
                raise ValueError(
                    f"Cannot infer group_size for {path!r}: in_dim={in_dim}, "
                    f"scales.shape={tuple(state_dict[scales_key].shape)}"
                )
            if (packed_cols * 32) % in_dim != 0:
                raise ValueError(
                    f"Cannot infer bits for {path!r}: in_dim={in_dim}, "
                    f"weight.shape={tuple(state_dict[weight_key].shape)}"
                )
            group_size = in_dim // scale_groups
            bits = (packed_cols * 32) // in_dim
            mode = "affine" if f"{path}.biases" in state_dict else default_mode
            return {"group_size": group_size, "bits": bits, "mode": mode}

        nn.quantize(model, class_predicate=_from_state_dict)
        return model

    if quantization is None:
        quantization = CohereAsrV2QuantizationConfig()

    hi_layers = set(quantization.high_precision_encoder_layers)

    def _from_policy(path: str, module: Any) -> bool | dict[str, Any]:
        if path.startswith(("alignment_head.", "encoder.subsampling.")) or path == "decoder.encoder_bridge":
            return False
        if isinstance(module, nn.Linear):
            in_dim = int(module.weight.shape[-1])
            enc_match = _ENC_LAYER_RE.match(path)
            if enc_match is not None:
                layer_idx = int(enc_match.group(1))
                if layer_idx in hi_layers:
                    bits = quantization.high_precision_bits
                    gs = quantization.high_precision_group_size
                else:
                    bits = quantization.bits
                    gs = quantization.group_size
                if in_dim % gs != 0:
                    return False
                return {"group_size": gs, "bits": bits, "mode": quantization.mode}
            if quantization.quantize_decoder and path.startswith("decoder.layers."):
                if in_dim % quantization.group_size != 0:
                    return False
                return {
                    "group_size": quantization.group_size,
                    "bits": quantization.bits,
                    "mode": quantization.mode,
                }
            return False
        if isinstance(module, nn.Embedding) and quantization.quantize_embeddings:
            in_dim = int(module.weight.shape[-1])
            if in_dim % quantization.group_size != 0:
                return False
            return {
                "group_size": quantization.group_size,
                "bits": quantization.bits,
                "mode": quantization.mode,
            }
        return False

    nn.quantize(model, class_predicate=_from_policy)
    return model


def save_cohere_asr_v2_model(
    model: nn.Module,
    output_dir: str | Path,
    *,
    config: CohereAsrV2Config,
    quantization: CohereAsrV2QuantizationConfig | None = None,
    copy_supporting_from: str | Path | None = None,
) -> Path:
    """Save a Cohere Transcribe 2 MLX model (BF16 or mixed-precision quantized) to disk."""
    output_path = Path(output_dir)
    if (
        copy_supporting_from is not None
        and output_path.resolve() == Path(copy_supporting_from).resolve()
    ):
        raise ValueError("Output directory must differ from the source checkpoint directory")

    output_path.mkdir(parents=True, exist_ok=True)
    weights = tree_flatten(model.parameters(), destination={})
    mx.eval(list(weights.values()))

    metadata = {
        "format": "mlx",
        "quantization": quantization.recipe if quantization is not None else "bf16",
    }
    weights_file = output_path / "model.safetensors"
    mx.save_safetensors(str(weights_file), weights, metadata=metadata)

    payload = config.to_dict()
    if quantization is not None:
        payload["quantization"] = quantization.to_dict()
    else:
        payload.pop("quantization", None)
    with (output_path / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    if copy_supporting_from is not None:
        src_dir = Path(copy_supporting_from)
        skip_names = {"config.json", "README.md", "model.safetensors.index.json"}
        for item in sorted(src_dir.iterdir()):
            if item.name.startswith(".") or item.name in skip_names:
                continue
            if item.is_file():
                if item.suffix == ".safetensors":
                    continue
                shutil.copy2(item, output_path / item.name)
            elif item.is_dir() and item.name == "alignment_tokenizer":
                shutil.copytree(item, output_path / item.name, dirs_exist_ok=True)

    return weights_file


@dataclass(frozen=True)
class AlignmentReport:
    missing_in_model: tuple[str, ...]
    missing_in_checkpoint: tuple[str, ...]
    shape_mismatches: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]

    @property
    def is_exact_match(self) -> bool:
        return (
            not self.missing_in_model
            and not self.missing_in_checkpoint
            and not self.shape_mismatches
        )


@dataclass(frozen=True)
class CohereAsrV2Checkpoint:
    model_dir: Path
    config: CohereAsrV2Config
    state_dict: dict[str, mx.array]
    source_files: tuple[Path, ...]
    skipped_keys: tuple[str, ...]
    renamed_keys: tuple[tuple[str, str], ...]


_SKIP_RE = re.compile(
    r"^preprocessor\."
    r"|\.num_batches_tracked$"
    r"|^proj_out\.weight$"  # HF tied copy of decoder.embed_tokens.weight
)

# Match CTC head keys so we can enforce config.alignment_head.word_timestamp_layer
_NEMO_CTC_HEAD_RE = re.compile(r"^aux_ctc\.heads\.(\d+)\.net\.1\.(weight|bias)$")
_HF_CTC_HEAD_RE = re.compile(r"^alignment_head\.word_timestamp_head\.(\d+)\.(weight|bias)$")

# Keys whose upstream weights are PyTorch 1x1 Conv1d `(C_out, C_in, 1)` mapped to MLX nn.Linear `(C_out, C_in)`.
_SQUEEZE_CONV1X1_RE = re.compile(
    r"^encoder\.layers\.\d+\.conv\.pointwise_conv[12]\.weight$"
    r"|^alignment_head\.ctc_head\.weight$"
    r"|^alignment_head\.blocks\.\d+\.pw\.weight$"
    r"|^alignment_head\.classifier\.weight$"
)

_RENAME_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # --- Upstream NeMo / CohereLabs checkpoint layout ---
    # Encoder subsampling
    (re.compile(r"^encoder\.pre_encode\.conv\.0\.(weight|bias)$"), r"encoder.subsampling.conv0.\1"),
    (re.compile(r"^encoder\.pre_encode\.conv\.2\.weight$"), r"encoder.subsampling.dw_weight_0"),
    (re.compile(r"^encoder\.pre_encode\.conv\.2\.bias$"), r"encoder.subsampling.dw_bias_0"),
    (re.compile(r"^encoder\.pre_encode\.conv\.3\.(weight|bias)$"), r"encoder.subsampling.pw_conv_0.\1"),
    (re.compile(r"^encoder\.pre_encode\.conv\.5\.weight$"), r"encoder.subsampling.dw_weight_1"),
    (re.compile(r"^encoder\.pre_encode\.conv\.5\.bias$"), r"encoder.subsampling.dw_bias_1"),
    (re.compile(r"^encoder\.pre_encode\.conv\.6\.(weight|bias)$"), r"encoder.subsampling.pw_conv_1.\1"),
    (re.compile(r"^encoder\.pre_encode\.out\.(weight|bias)$"), r"encoder.subsampling.linear.\1"),
    # Encoder attention
    (re.compile(r"^(encoder\.layers\.\d+)\.self_attn\.linear_q\.weight$"), r"\1.self_attn.q_proj.weight"),
    (re.compile(r"^(encoder\.layers\.\d+)\.self_attn\.linear_k\.weight$"), r"\1.self_attn.k_proj.weight"),
    (re.compile(r"^(encoder\.layers\.\d+)\.self_attn\.linear_v\.weight$"), r"\1.self_attn.v_proj.weight"),
    (
        re.compile(r"^(encoder\.layers\.\d+)\.self_attn\.linear_out\.(weight|bias)$"),
        r"\1.self_attn.o_proj.\2",
    ),
    # Encoder conv module
    (re.compile(r"^(encoder\.layers\.\d+)\.conv\.depthwise_conv\.weight$"), r"\1.conv.dw_weight"),
    (re.compile(r"^(encoder\.layers\.\d+)\.conv\.depthwise_conv\.bias$"), r"\1.conv.dw_bias"),
    (
        re.compile(
            r"^(encoder\.layers\.\d+)\.conv\.batch_norm\.(weight|bias|running_mean|running_var)$"
        ),
        r"\1.conv.norm.\2",
    ),
    # Encoder final norm
    (re.compile(r"^encoder\.final_norm\.weight$"), r"encoder.out_norm.weight"),
    # Decoder top-level
    (
        re.compile(r"^transf_decoder\._decoder\.embedding\.token_embedding\.weight$"),
        r"decoder.embed_tokens.weight",
    ),
    (
        re.compile(r"^transf_decoder\._decoder\.encoder_bridge\.weight$"),
        r"decoder.encoder_bridge.weight",
    ),
    (re.compile(r"^transf_decoder\._decoder\.final_norm\.weight$"), r"decoder.norm.weight"),
    # Decoder layers
    (
        re.compile(
            r"^transf_decoder\._decoder\.layers\.(\d+)\.self_attention\.(q_proj|k_proj|v_proj|o_proj|q_norm|k_norm)\.weight$"
        ),
        r"decoder.layers.\1.self_attn.\2.weight",
    ),
    (
        re.compile(
            r"^transf_decoder\._decoder\.layers\.(\d+)\.cross_attention\.(q_proj|k_proj|v_proj|o_proj|q_norm|k_norm)\.weight$"
        ),
        r"decoder.layers.\1.encoder_attn.\2.weight",
    ),
    (
        re.compile(
            r"^transf_decoder\._decoder\.layers\.(\d+)\.ffn\.(gate_proj|up_proj|down_proj)\.weight$"
        ),
        r"decoder.layers.\1.mlp.\2.weight",
    ),
    (
        re.compile(r"^transf_decoder\._decoder\.layers\.(\d+)\.self_norm\.weight$"),
        r"decoder.layers.\1.input_layernorm.weight",
    ),
    (
        re.compile(r"^transf_decoder\._decoder\.layers\.(\d+)\.cross_norm\.weight$"),
        r"decoder.layers.\1.post_attention_layernorm.weight",
    ),
    (
        re.compile(r"^transf_decoder\._decoder\.layers\.(\d+)\.ffn_norm\.weight$"),
        r"decoder.layers.\1.final_layernorm.weight",
    ),
    # Alignment heads (NeMo)
    (re.compile(r"^aux_ctc\.boundary_head\.enc_proj\.(weight|bias)$"), r"alignment_head.enc_proj.\1"),
    (re.compile(r"^aux_ctc\.boundary_head\.sub$"), r"alignment_head.subframe_embeddings"),
    (re.compile(r"^aux_ctc\.boundary_head\.mel_proj\.(weight|bias)$"), r"alignment_head.mel_proj.\1"),
    (
        re.compile(r"^aux_ctc\.boundary_head\.blocks\.(\d+)\.(norm|conv|pw)\.(weight|bias)$"),
        r"alignment_head.blocks.\1.\2.\3",
    ),
    (re.compile(r"^aux_ctc\.boundary_head\.out\.(weight|bias)$"), r"alignment_head.classifier.\1"),
    # --- HuggingFace transformers save_pretrained() layout ---
    (re.compile(r"^model\.encoder\.subsampler\.layers\.0\.(weight|bias)$"), r"encoder.subsampling.conv0.\1"),
    (re.compile(r"^model\.encoder\.subsampler\.layers\.2\.weight$"), r"encoder.subsampling.dw_weight_0"),
    (re.compile(r"^model\.encoder\.subsampler\.layers\.2\.bias$"), r"encoder.subsampling.dw_bias_0"),
    (re.compile(r"^model\.encoder\.subsampler\.layers\.3\.(weight|bias)$"), r"encoder.subsampling.pw_conv_0.\1"),
    (re.compile(r"^model\.encoder\.subsampler\.layers\.5\.weight$"), r"encoder.subsampling.dw_weight_1"),
    (re.compile(r"^model\.encoder\.subsampler\.layers\.5\.bias$"), r"encoder.subsampling.dw_bias_1"),
    (re.compile(r"^model\.encoder\.subsampler\.layers\.6\.(weight|bias)$"), r"encoder.subsampling.pw_conv_1.\1"),
    (re.compile(r"^model\.encoder\.subsampler\.linear\.(weight|bias)$"), r"encoder.subsampling.linear.\1"),
    (re.compile(r"^model\.(encoder\.layers\.\d+)\.conv\.depthwise_conv\.weight$"), r"\1.conv.dw_weight"),
    (re.compile(r"^model\.(encoder\.layers\.\d+)\.conv\.depthwise_conv\.bias$"), r"\1.conv.dw_bias"),
    (re.compile(r"^model\.multi_modal_projector\.linear\.weight$"), r"decoder.encoder_bridge.weight"),
    (re.compile(r"^model\.(encoder\..+)$"), r"\1"),
    (re.compile(r"^model\.(decoder\..+)$"), r"\1"),
    (
        re.compile(r"^alignment_head\.projector\.encoder_projection\.(weight|bias)$"),
        r"alignment_head.enc_proj.\1",
    ),
    (
        re.compile(r"^alignment_head\.projector\.subframe_embeddings$"),
        r"alignment_head.subframe_embeddings",
    ),
    (
        re.compile(r"^alignment_head\.projector\.mel_projection\.(weight|bias)$"),
        r"alignment_head.mel_proj.\1",
    ),
    (
        re.compile(r"^alignment_head\.word_boundary_head\.blocks\.(\d+)\.pointwise_conv\.(weight|bias)$"),
        r"alignment_head.blocks.\1.pw.\2",
    ),
    (
        re.compile(r"^alignment_head\.word_boundary_head\.blocks\.(\d+)\.(norm|conv)\.(weight|bias)$"),
        r"alignment_head.blocks.\1.\2.\3",
    ),
    (
        re.compile(r"^alignment_head\.word_boundary_head\.classifier\.(weight|bias)$"),
        r"alignment_head.classifier.\1",
    ),
)


def _apply_rename(key: str) -> str:
    for pattern, replacement in _RENAME_PATTERNS:
        if pattern.match(key):
            return pattern.sub(replacement, key)
    return key


def _convert_weight_layout(new_key: str, value: mx.array) -> mx.array:
    """Convert upstream PyTorch conv layouts to MLX layout."""
    if _SQUEEZE_CONV1X1_RE.match(new_key):
        if value.ndim == 3 and value.shape[-1] == 1:
            return value[:, :, 0]
        return value
    if value.ndim == 4:
        # PyTorch Conv2d (C_out, C_in, H, W) -> MLX (C_out, H, W, C_in)
        return value.transpose(0, 2, 3, 1)
    if value.ndim == 3:
        # PyTorch Conv1d (C_out, C_in, K) -> MLX (C_out, K, C_in)
        return value.transpose(0, 2, 1)
    return value


def sanitize_state_dict(
    weights: dict[str, mx.array],
    *,
    word_timestamp_layer: int | None = None,
) -> tuple[dict[str, mx.array], tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Explicitly remap upstream NeMo or HF Cohere Transcribe 2 keys to MLX module paths."""
    sanitized: dict[str, mx.array] = {}
    skipped: list[str] = []
    renamed: list[tuple[str, str]] = []

    for key, value in weights.items():
        if _SKIP_RE.search(key):
            skipped.append(key)
            continue

        ctc_match = _NEMO_CTC_HEAD_RE.match(key) or _HF_CTC_HEAD_RE.match(key)
        if ctc_match is not None:
            layer_idx = int(ctc_match.group(1))
            if word_timestamp_layer is not None and layer_idx != word_timestamp_layer:
                skipped.append(key)
                continue
            new_key = f"alignment_head.ctc_head.{ctc_match.group(2)}"
        else:
            new_key = _apply_rename(key)

        converted = _convert_weight_layout(new_key, value)
        if new_key in sanitized:
            raise ValueError(f"Duplicate key after sanitization: {new_key!r}")
        sanitized[new_key] = converted
        if new_key != key:
            renamed.append((key, new_key))

    return sanitized, tuple(skipped), tuple(renamed)


def _is_mlx_format(files: tuple[Path, ...]) -> bool:
    try:
        from safetensors import safe_open

        for f in files:
            with safe_open(str(f), framework="numpy") as handle:
                meta = handle.metadata() or {}
                if meta.get("format") == "mlx":
                    return True
    except Exception:
        pass
    return False


def _filter_weight_files(model_dir: Path) -> list[Path]:
    """Select only model weight safetensors (exclude auxiliary fp8_scales.safetensors)."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        return []  # handled by sharded loader
    single = model_dir / "model.safetensors"
    if single.exists():
        return [single]
    return sorted(
        p for p in model_dir.glob("*.safetensors") if p.name != "fp8_scales.safetensors"
    )


def load_cohere_asr_v2_checkpoint(model_dir: str | Path) -> CohereAsrV2Checkpoint:
    """Load upstream or MLX-format Cohere Transcribe 2 weights without torch."""
    model_dir = Path(model_dir)
    config = CohereAsrV2Config.from_path(model_dir)

    weight_files = _filter_weight_files(model_dir)
    sharded_is_mlx = False
    if weight_files:
        weights: dict[str, mx.array] = {}
        for wf in weight_files:
            loaded_part = mx.load(str(wf))
            if not isinstance(loaded_part, dict):
                raise ValueError(f"Expected safetensors dict in {wf}")
            dup = set(weights) & set(loaded_part)
            if dup:
                raise ValueError(f"Duplicate tensor keys across safetensors files: {sorted(dup)[:5]}")
            weights.update(loaded_part)
        source_files = tuple(weight_files)
    else:
        loaded = load_state_dict(model_dir)
        weights = loaded.weights
        source_files = loaded.files
        if loaded.index is not None and loaded.index.metadata.get("format") == "mlx":
            sharded_is_mlx = True

    if sharded_is_mlx or _is_mlx_format(source_files):
        return CohereAsrV2Checkpoint(
            model_dir=model_dir,
            config=config,
            state_dict=weights,
            source_files=source_files,
            skipped_keys=(),
            renamed_keys=(),
        )

    state_dict, skipped, renamed = sanitize_state_dict(
        weights,
        word_timestamp_layer=config.alignment_head.word_timestamp_layer,
    )
    return CohereAsrV2Checkpoint(
        model_dir=model_dir,
        config=config,
        state_dict=state_dict,
        source_files=source_files,
        skipped_keys=skipped,
        renamed_keys=renamed,
    )


def validate_checkpoint_against_model(
    model: nn.Module, checkpoint: CohereAsrV2Checkpoint
) -> AlignmentReport:
    model_params = tree_flatten(model.parameters(), destination={})
    model_keys = set(model_params)
    ckpt_keys = set(checkpoint.state_dict)

    mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    for key in sorted(model_keys & ckpt_keys):
        ms = tuple(int(d) for d in model_params[key].shape)
        cs = tuple(int(d) for d in checkpoint.state_dict[key].shape)
        if ms != cs:
            mismatches.append((key, ms, cs))

    return AlignmentReport(
        missing_in_model=tuple(sorted(ckpt_keys - model_keys)),
        missing_in_checkpoint=tuple(sorted(model_keys - ckpt_keys)),
        shape_mismatches=tuple(mismatches),
    )


def load_checkpoint_into_model(
    model: nn.Module,
    checkpoint: CohereAsrV2Checkpoint,
    *,
    strict: bool = True,
) -> AlignmentReport:
    quantization = get_cohere_asr_v2_quantization(checkpoint.config)
    has_quantized_tensors = any(k.endswith(".scales") for k in checkpoint.state_dict)
    if quantization is not None or has_quantized_tensors:
        quantize_cohere_asr_v2_model(
            model, quantization, state_dict=checkpoint.state_dict
        )

    report = validate_checkpoint_against_model(model, checkpoint)
    if strict and not report.is_exact_match:
        details = []
        if report.missing_in_model:
            details.append(f"unexpected={report.missing_in_model[:5]}")
        if report.missing_in_checkpoint:
            details.append(f"missing={report.missing_in_checkpoint[:5]}")
        if report.shape_mismatches:
            details.append(f"shapes={report.shape_mismatches[:5]}")
        raise ValueError(
            f"Checkpoint alignment failed: "
            f"{len(report.missing_in_model)} unexpected, "
            f"{len(report.missing_in_checkpoint)} missing, "
            f"{len(report.shape_mismatches)} shape mismatches "
            f"({', '.join(details)})."
        )
    model.load_weights(list(checkpoint.state_dict.items()), strict=strict)
    return report
