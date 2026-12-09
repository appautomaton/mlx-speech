"""Configuration dataclasses for Cohere Transcribe 2 (cohere_asr_v2)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CohereAsrV2EncoderConfig:
    """FastConformer v2 encoder configuration."""

    hidden_size: int = 1280
    num_hidden_layers: int = 48
    num_attention_heads: int = 8
    intermediate_size: int = 3840
    head_dim_override: int | None = None
    hidden_act: str = "silu"
    subsampling_act: str = "silu"
    attention_bias: bool = False
    attention_output_bias: bool = True
    mlp_bias: bool = True
    rms_norm_eps: float = 2.44140625e-10
    rope_theta: float = 10000.0
    convolution_bias: bool = True
    conv_kernel_size: int = 9
    subsampling_factor: int = 8
    subsampling_conv_channels: int = 256
    subsampling_conv_kernel_size: int = 3
    subsampling_conv_stride: int = 2
    num_mel_bins: int = 128
    feed_forward_residual_scale: float = 0.5
    qk_norm: bool = True

    def __post_init__(self) -> None:
        if self.subsampling_factor <= 0 or (self.subsampling_factor & (self.subsampling_factor - 1)) != 0:
            raise ValueError(
                f"subsampling_factor must be a positive power of two, got {self.subsampling_factor}"
            )
        if self.head_dim_override is None and self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if self.conv_kernel_size % 2 == 0:
            raise ValueError(f"conv_kernel_size must be odd, got {self.conv_kernel_size}")

    @property
    def head_dim(self) -> int:
        if self.head_dim_override is not None:
            return self.head_dim_override
        return self.hidden_size // self.num_attention_heads

    @property
    def num_subsampling_layers(self) -> int:
        return int(math.log2(self.subsampling_factor))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CohereAsrV2EncoderConfig":
        rope_params = data.get("rope_parameters") or {}
        rope_theta = float(rope_params.get("rope_theta", data.get("rope_theta", 10000.0)))
        sub_act = str(
            data.get("subsampling_act", data.get("subsampler_hidden_act", "silu"))
        )
        raw_head_dim = data.get("head_dim")
        head_dim_override = int(raw_head_dim) if raw_head_dim is not None else None
        return cls(
            hidden_size=int(data.get("hidden_size", 1280)),
            num_hidden_layers=int(data.get("num_hidden_layers", 48)),
            num_attention_heads=int(data.get("num_attention_heads", 8)),
            intermediate_size=int(data.get("intermediate_size", 3840)),
            head_dim_override=head_dim_override,
            hidden_act=str(data.get("hidden_act", "silu")),
            subsampling_act=sub_act,
            attention_bias=bool(data.get("attention_bias", False)),
            attention_output_bias=bool(data.get("attention_output_bias", True)),
            mlp_bias=bool(data.get("mlp_bias", True)),
            rms_norm_eps=float(data.get("rms_norm_eps", 2.44140625e-10)),
            rope_theta=rope_theta,
            convolution_bias=bool(data.get("convolution_bias", True)),
            conv_kernel_size=int(data.get("conv_kernel_size", 9)),
            subsampling_factor=int(data.get("subsampling_factor", 8)),
            subsampling_conv_channels=int(data.get("subsampling_conv_channels", 256)),
            subsampling_conv_kernel_size=int(data.get("subsampling_conv_kernel_size", 3)),
            subsampling_conv_stride=int(data.get("subsampling_conv_stride", 2)),
            num_mel_bins=int(data.get("num_mel_bins", 128)),
            feed_forward_residual_scale=float(data.get("feed_forward_residual_scale", 0.5)),
            qk_norm=bool(data.get("qk_norm", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model_type": "cohere_asr_v2_encoder",
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "intermediate_size": self.intermediate_size,
            "hidden_act": self.hidden_act,
            "subsampling_act": self.subsampling_act,
            "attention_bias": self.attention_bias,
            "attention_output_bias": self.attention_output_bias,
            "mlp_bias": self.mlp_bias,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_parameters": {"rope_type": "default", "rope_theta": self.rope_theta},
            "convolution_bias": self.convolution_bias,
            "conv_kernel_size": self.conv_kernel_size,
            "subsampling_factor": self.subsampling_factor,
            "subsampling_conv_channels": self.subsampling_conv_channels,
            "subsampling_conv_kernel_size": self.subsampling_conv_kernel_size,
            "subsampling_conv_stride": self.subsampling_conv_stride,
            "num_mel_bins": self.num_mel_bins,
            "feed_forward_residual_scale": self.feed_forward_residual_scale,
            "qk_norm": self.qk_norm,
        }
        if self.head_dim_override is not None:
            out["head_dim"] = self.head_dim_override
        return out


@dataclass(frozen=True)
class CohereAsrV2DecoderConfig:
    """Transformer v2 decoder configuration (GQA self-attn + MHA cross-attn)."""

    vocab_size: int = 16384
    hidden_size: int = 1024
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: int = 128
    intermediate_size: int = 3072
    hidden_act: str = "silu"
    rms_norm_eps: float = 2.44140625e-10
    rope_theta: float = 10000.0
    attention_bias: bool = False
    mlp_bias: bool = False
    max_position_embeddings: int = 4096
    pad_token_id: int = 2
    bos_token_id: int = 4
    eos_token_id: int = 3
    encoder_hidden_size: int = 1280

    def __post_init__(self) -> None:
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        default_encoder_hidden_size: int = 1280,
    ) -> "CohereAsrV2DecoderConfig":
        rope_params = data.get("rope_parameters") or {}
        rope_theta = float(rope_params.get("rope_theta", data.get("rope_theta", 10000.0)))
        hidden_size = int(data.get("hidden_size", 1024))
        num_heads = int(data.get("num_attention_heads", 8))
        head_dim = int(data.get("head_dim", hidden_size // num_heads))
        return cls(
            vocab_size=int(data.get("vocab_size", 16384)),
            hidden_size=hidden_size,
            num_hidden_layers=int(data.get("num_hidden_layers", 8)),
            num_attention_heads=num_heads,
            num_key_value_heads=int(data.get("num_key_value_heads", 4)),
            head_dim=head_dim,
            intermediate_size=int(data.get("intermediate_size", 3072)),
            hidden_act=str(data.get("hidden_act", "silu")),
            rms_norm_eps=float(data.get("rms_norm_eps", 2.44140625e-10)),
            rope_theta=rope_theta,
            attention_bias=bool(data.get("attention_bias", False)),
            mlp_bias=bool(data.get("mlp_bias", False)),
            max_position_embeddings=int(data.get("max_position_embeddings", 4096)),
            pad_token_id=int(data.get("pad_token_id", 2)),
            bos_token_id=int(data.get("bos_token_id", 4)),
            eos_token_id=int(data.get("eos_token_id", 3)),
            encoder_hidden_size=int(
                data.get("encoder_hidden_size", default_encoder_hidden_size)
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "cohere_asr_v2_decoder",
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "intermediate_size": self.intermediate_size,
            "hidden_act": self.hidden_act,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_parameters": {"rope_type": "default", "rope_theta": self.rope_theta},
            "attention_bias": self.attention_bias,
            "mlp_bias": self.mlp_bias,
            "max_position_embeddings": self.max_position_embeddings,
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "encoder_hidden_size": self.encoder_hidden_size,
        }


@dataclass(frozen=True)
class CohereAsrV2AlignmentHeadConfig:
    """Word timestamp (CTC) and word boundary (10 ms) alignment head config."""

    word_timestamp_layer: int = 8
    vocab_size: int = 14965
    word_boundary_layer: int = 24
    hidden_size: int = 256
    kernel_size: int = 5
    word_boundary_dilations: tuple[int, ...] = (1, 2, 4, 8)
    hidden_act: str = "gelu"

    def __post_init__(self) -> None:
        if self.kernel_size % 2 == 0:
            raise ValueError(
                f"alignment_head.kernel_size must be odd, got {self.kernel_size}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CohereAsrV2AlignmentHeadConfig":
        dilations = tuple(int(d) for d in data.get("word_boundary_dilations", (1, 2, 4, 8)))
        return cls(
            word_timestamp_layer=int(data.get("word_timestamp_layer", 8)),
            vocab_size=int(data.get("vocab_size", 14965)),
            word_boundary_layer=int(data.get("word_boundary_layer", 24)),
            hidden_size=int(data.get("hidden_size", 256)),
            kernel_size=int(data.get("kernel_size", 5)),
            word_boundary_dilations=dilations,
            hidden_act=str(data.get("hidden_act", "gelu")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "cohere_asr_v2_alignment_head",
            "word_timestamp_layer": self.word_timestamp_layer,
            "vocab_size": self.vocab_size,
            "word_boundary_layer": self.word_boundary_layer,
            "hidden_size": self.hidden_size,
            "kernel_size": self.kernel_size,
            "word_boundary_dilations": list(self.word_boundary_dilations),
            "hidden_act": self.hidden_act,
        }


@dataclass(frozen=True)
class CohereAsrV2Config:
    """Top-level configuration for Cohere Transcribe 2 (2B and Nano)."""

    encoder: CohereAsrV2EncoderConfig = field(default_factory=CohereAsrV2EncoderConfig)
    decoder: CohereAsrV2DecoderConfig = field(default_factory=CohereAsrV2DecoderConfig)
    alignment_head: CohereAsrV2AlignmentHeadConfig = field(
        default_factory=CohereAsrV2AlignmentHeadConfig
    )
    vocab_size: int = 16384
    tie_word_embeddings: bool = True
    pad_token_id: int = 2
    bos_token_id: int = 4
    eos_token_id: int = 3
    decoder_start_token_id: int = 13764
    word_boundary_window_frames: int = 48
    word_boundary_penalty: float = 0.05
    word_boundary_min_duration_frames: int = 6
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.decoder.vocab_size != self.vocab_size:
            raise ValueError(
                f"decoder.vocab_size ({self.decoder.vocab_size}) must match "
                f"vocab_size ({self.vocab_size})"
            )
        n_enc = self.encoder.num_hidden_layers
        if not 0 <= self.alignment_head.word_timestamp_layer < n_enc:
            raise ValueError(
                f"alignment_head.word_timestamp_layer ({self.alignment_head.word_timestamp_layer}) "
                f"must be in [0, {n_enc - 1}]"
            )
        if not 0 <= self.alignment_head.word_boundary_layer < n_enc:
            raise ValueError(
                f"alignment_head.word_boundary_layer ({self.alignment_head.word_boundary_layer}) "
                f"must be in [0, {n_enc - 1}]"
            )

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        processor_data: dict[str, Any] | None = None,
    ) -> "CohereAsrV2Config":
        if data.get("model_type") not in (None, "cohere_asr_v2"):
            raise ValueError(
                f"Expected model_type='cohere_asr_v2', got {data.get('model_type')!r}"
            )
        encoder = CohereAsrV2EncoderConfig.from_dict(data.get("encoder_config") or {})
        decoder = CohereAsrV2DecoderConfig.from_dict(
            data.get("decoder_config") or {},
            default_encoder_hidden_size=encoder.hidden_size,
        )
        alignment_head = CohereAsrV2AlignmentHeadConfig.from_dict(
            data.get("alignment_head_config") or {}
        )
        proc = processor_data or {}

        known_keys = {
            "architectures",
            "model_type",
            "dtype",
            "encoder_config",
            "decoder_config",
            "alignment_head_config",
            "vocab_size",
            "tie_word_embeddings",
            "is_encoder_decoder",
            "pad_token_id",
            "bos_token_id",
            "eos_token_id",
            "decoder_start_token_id",
            "word_boundary_window_frames",
            "word_boundary_penalty",
            "word_boundary_min_duration_frames",
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}

        return cls(
            encoder=encoder,
            decoder=decoder,
            alignment_head=alignment_head,
            vocab_size=int(data.get("vocab_size", decoder.vocab_size)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", True)),
            pad_token_id=int(data.get("pad_token_id", decoder.pad_token_id)),
            bos_token_id=int(data.get("bos_token_id", decoder.bos_token_id)),
            eos_token_id=int(data.get("eos_token_id", decoder.eos_token_id)),
            decoder_start_token_id=int(data.get("decoder_start_token_id", 13764)),
            word_boundary_window_frames=int(
                proc.get(
                    "word_boundary_window_frames",
                    data.get("word_boundary_window_frames", 48),
                )
            ),
            word_boundary_penalty=float(
                proc.get(
                    "word_boundary_penalty",
                    data.get("word_boundary_penalty", 0.05),
                )
            ),
            word_boundary_min_duration_frames=int(
                proc.get(
                    "word_boundary_min_duration_frames",
                    data.get("word_boundary_min_duration_frames", 6),
                )
            ),
            extra=extra,
        )

    @classmethod
    def from_path(cls, path: str | Path) -> "CohereAsrV2Config":
        p = Path(path)
        config_path = p / "config.json" if p.is_dir() else p
        model_dir = config_path.parent
        with config_path.open(encoding="utf-8") as f:
            payload = json.load(f)

        proc_payload: dict[str, Any] | None = None
        proc_path = model_dir / "processor_config.json"
        if proc_path.exists():
            with proc_path.open(encoding="utf-8") as f:
                proc_payload = json.load(f)

        return cls.from_dict(payload, processor_data=proc_payload)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "architectures": ["CohereAsrV2ForConditionalGeneration"],
            "model_type": "cohere_asr_v2",
            "encoder_config": self.encoder.to_dict(),
            "decoder_config": self.decoder.to_dict(),
            "alignment_head_config": self.alignment_head.to_dict(),
            "vocab_size": self.vocab_size,
            "tie_word_embeddings": self.tie_word_embeddings,
            "is_encoder_decoder": True,
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "decoder_start_token_id": self.decoder_start_token_id,
            "word_boundary_window_frames": self.word_boundary_window_frames,
            "word_boundary_penalty": self.word_boundary_penalty,
            "word_boundary_min_duration_frames": self.word_boundary_min_duration_frames,
        }
        out.update(self.extra)
        return out
