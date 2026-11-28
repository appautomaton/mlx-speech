"""Configuration dataclasses for Ming-3.0-tts-tiny (``model_type: lingv3_tts``)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODEL_TYPE = "lingv3_tts"
LLM_MODEL_TYPE = "bailing_moe_v3"
BASE_PROTOCOL = "base_v1"
THINKING_V1_PROTOCOL = "thinking_v1"
_PROTOCOL_ALIASES = {"legacy_antmmf": BASE_PROTOCOL}


def canonical_protocol(value: object) -> str:
    text = str(value)
    return _PROTOCOL_ALIASES.get(text, text)


@dataclass(frozen=True, kw_only=True)
class MingLLMConfig:
    """Ling V3 / BailingMoE-V3 hybrid backbone (KDA + MLA + routed MoE)."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    hidden_act: str
    rms_norm_eps: float
    max_position_embeddings: int
    rope_theta: float
    use_qkv_bias: bool
    use_bias: bool
    eos_token_id: tuple[int, ...]
    pad_token_id: int
    # MoE parameters
    num_experts: int
    num_shared_experts: int
    num_experts_per_tok: int
    n_group: int
    topk_group: int
    moe_intermediate_size: int
    moe_shared_expert_intermediate_size: int
    first_k_dense_replace: int
    routed_scaling_factor: float
    norm_topk_prob: bool
    moe_layer_freq: tuple[int, ...]
    # Hybrid attention parameters
    layer_group_size: int
    q_lora_rank: int | None
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    rope_interleave: bool
    gated_attention_proj_granularity_type: str | None
    # KDA linear-attention parameters
    no_kda_lora: bool
    kda_safe_gate: bool
    kda_lower_bound: float | None
    short_conv_kernel_size: int

    def __post_init__(self) -> None:
        if self.hidden_act != "silu":
            raise NotImplementedError(
                f"MingLLMConfig only supports silu activation, got {self.hidden_act!r}"
            )
        if self.num_hidden_layers <= 0 or self.layer_group_size <= 0:
            raise ValueError("num_hidden_layers and layer_group_size must be positive")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("attention head counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must divide evenly by num_key_value_heads")
        if len(self.moe_layer_freq) != self.num_hidden_layers:
            raise ValueError(
                f"moe_layer_freq length {len(self.moe_layer_freq)} != "
                f"num_hidden_layers {self.num_hidden_layers}"
            )
        if self.num_experts % self.n_group:
            raise ValueError("num_experts must be divisible by n_group")
        if not (1 <= self.topk_group <= self.n_group):
            raise ValueError("topk_group must lie in [1, n_group]")
        if not (1 <= self.num_experts_per_tok <= self.num_experts):
            raise ValueError("num_experts_per_tok must lie in [1, num_experts]")
        if self.gated_attention_proj_granularity_type not in (
            None,
            "head_wise",
            "element_wise",
        ):
            raise NotImplementedError(
                "unsupported gated_attention_proj_granularity_type="
                f"{self.gated_attention_proj_granularity_type!r}"
            )
        if self.qk_rope_head_dim <= 0 or self.qk_rope_head_dim % 2:
            raise ValueError(
                f"qk_rope_head_dim must be positive and even, got {self.qk_rope_head_dim}"
            )
        if self.short_conv_kernel_size < 1:
            raise ValueError("short_conv_kernel_size must be positive")

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def attention_layer_type(self, layer_idx: int) -> str:
        tail_start = (
            self.num_hidden_layers // self.layer_group_size * self.layer_group_size
        )
        if (layer_idx + 1) % self.layer_group_size == 0 or layer_idx >= tail_start:
            return "attention"
        return "linear_attention"

    def is_moe_layer(self, layer_idx: int) -> bool:
        return self.num_experts > 0 and layer_idx >= self.first_k_dense_replace

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MingLLMConfig:
        if data.get("model_type") != LLM_MODEL_TYPE:
            raise ValueError(
                f"llm_config.model_type={data.get('model_type')!r}; "
                f"expected {LLM_MODEL_TYPE!r}"
            )
        if data.get("rope_scaling") is not None:
            raise NotImplementedError("MingLLMConfig does not support rope_scaling")
        if int(data.get("num_nextn_predict_layers", 0)) != 0:
            raise NotImplementedError("MTP layers are not supported in TTS runtime")
        if data.get("scoring_func", "sigmoid") != "sigmoid":
            raise NotImplementedError(
                f"unsupported MoE scoring_func={data.get('scoring_func')!r}"
            )
        if data.get("topk_method", "noaux_tc") != "noaux_tc":
            raise NotImplementedError(
                f"unsupported MoE topk_method={data.get('topk_method')!r}"
            )
        raw_eos = data.get("eos_token_id", (156892, 156895))
        eos_tuple = (
            tuple(int(x) for x in raw_eos)
            if isinstance(raw_eos, (list, tuple))
            else (int(raw_eos),)
        )
        num_layers = int(data["num_hidden_layers"])
        first_dense = int(data.get("first_k_dense_replace", 1))
        raw_freq = data.get("moe_layer_freq")
        if raw_freq is None:
            moe_freq = tuple(
                0 if i < first_dense else 1 for i in range(num_layers)
            )
        else:
            moe_freq = tuple(int(v) for v in raw_freq)
        return cls(
            vocab_size=int(data["vocab_size"]),
            hidden_size=int(data["hidden_size"]),
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=num_layers,
            num_attention_heads=int(data["num_attention_heads"]),
            num_key_value_heads=int(data["num_key_value_heads"]),
            head_dim=int(data.get("head_dim") or int(data["hidden_size"]) // int(data["num_attention_heads"])),
            hidden_act=str(data.get("hidden_act", "silu")),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            max_position_embeddings=int(data.get("max_position_embeddings", 4096)),
            rope_theta=float(data.get("rope_theta", 10000.0)),
            use_qkv_bias=bool(data.get("use_qkv_bias", False)),
            use_bias=bool(data.get("use_bias", False)),
            eos_token_id=eos_tuple,
            pad_token_id=int(data.get("pad_token_id", 156892)),
            num_experts=int(data["num_experts"]),
            num_shared_experts=int(data.get("num_shared_experts", 1)),
            num_experts_per_tok=int(data["num_experts_per_tok"]),
            n_group=int(data["n_group"]),
            topk_group=int(data["topk_group"]),
            moe_intermediate_size=int(data["moe_intermediate_size"]),
            moe_shared_expert_intermediate_size=int(
                data["moe_shared_expert_intermediate_size"]
            ),
            first_k_dense_replace=first_dense,
            routed_scaling_factor=float(data.get("routed_scaling_factor", 2.5)),
            norm_topk_prob=bool(data.get("norm_topk_prob", True)),
            moe_layer_freq=moe_freq,
            layer_group_size=int(data.get("layer_group_size", 4)),
            q_lora_rank=(
                None if data.get("q_lora_rank") is None else int(data["q_lora_rank"])
            ),
            kv_lora_rank=int(data["kv_lora_rank"]),
            qk_nope_head_dim=int(data["qk_nope_head_dim"]),
            qk_rope_head_dim=int(data["qk_rope_head_dim"]),
            v_head_dim=int(data["v_head_dim"]),
            rope_interleave=bool(data.get("rope_interleave", True)),
            gated_attention_proj_granularity_type=data.get(
                "gated_attention_proj_granularity_type"
            ),
            no_kda_lora=bool(data.get("no_kda_lora", True)),
            kda_safe_gate=bool(data.get("kda_safe_gate", True)),
            kda_lower_bound=(
                None
                if data.get("kda_lower_bound") is None
                else float(data["kda_lower_bound"])
            ),
            short_conv_kernel_size=int(data.get("short_conv_kernel_size", 4)),
        )


@dataclass(frozen=True, kw_only=True)
class MingAudioBackboneConfig:
    """Sliding-window causal Qwen2 transformer used inside AudioVAE."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int | None
    max_window_layers: int
    use_sliding_window: bool

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("AudioVAE hidden_size must divide evenly by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("AudioVAE num_attention_heads must divide evenly by num_key_value_heads")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MingAudioBackboneConfig:
        if data.get("model_type", "qwen2") != "qwen2":
            raise ValueError(
                f"AudioVAE backbone model_type={data.get('model_type')!r}; expected 'qwen2'"
            )
        if data.get("hidden_act", "silu") != "silu":
            raise NotImplementedError(
                f"AudioVAE backbone only supports silu, got {data.get('hidden_act')!r}"
            )
        return cls(
            hidden_size=int(data["hidden_size"]),
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            num_attention_heads=int(data["num_attention_heads"]),
            num_key_value_heads=int(data["num_key_value_heads"]),
            max_position_embeddings=int(data.get("max_position_embeddings", 32768)),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(data.get("rope_theta", 1_000_000.0)),
            sliding_window=(
                None if data.get("sliding_window") is None else int(data["sliding_window"])
            ),
            max_window_layers=int(data.get("max_window_layers", 0)),
            use_sliding_window=bool(data.get("use_sliding_window", False)),
        )


@dataclass(frozen=True, kw_only=True)
class MingAudioVAEConfig:
    sample_rate: int
    patch_size: int
    enc_input_dim: int
    enc_hop_size: int
    enc_latent_dim: int
    enc_backbone: MingAudioBackboneConfig
    enc_aggregator_layers: int
    dec_output_dim: int
    dec_latent_dim: int
    dec_backbone: MingAudioBackboneConfig

    def __post_init__(self) -> None:
        if self.enc_latent_dim != self.dec_latent_dim:
            raise ValueError("AudioVAE encoder and decoder latent dims must match")
        if self.enc_input_dim != self.enc_hop_size:
            raise ValueError("AudioVAE enc_input_dim must match enc_hop_size")
        if self.patch_size < 1:
            raise ValueError("AudioVAE patch_size must be positive")

    @property
    def samples_per_latent(self) -> int:
        return self.enc_hop_size * self.patch_size

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MingAudioVAEConfig:
        if data.get("semantic_module_kwargs") is not None:
            raise NotImplementedError(
                "AudioVAE semantic_module_kwargs is not supported"
            )
        enc = data["enc_kwargs"]
        dec = data["dec_kwargs"]
        return cls(
            sample_rate=int(data.get("sample_rate", 44100)),
            patch_size=int(data.get("patch_size", 4)),
            enc_input_dim=int(enc["input_dim"]),
            enc_hop_size=int(enc.get("hop_size", enc["input_dim"])),
            enc_latent_dim=int(enc["latent_dim"]),
            enc_backbone=MingAudioBackboneConfig.from_dict(enc["backbone"]),
            enc_aggregator_layers=4,
            dec_output_dim=int(dec["output_dim"]),
            dec_latent_dim=int(dec["latent_dim"]),
            dec_backbone=MingAudioBackboneConfig.from_dict(dec["backbone"]),
        )


@dataclass(frozen=True, kw_only=True)
class MingDiTConfig:
    in_channels: int
    hidden_size: int
    depth: int
    num_heads: int
    mlp_ratio: float
    qk_norm: str | None = None
    pe_attn_head: int | None = None

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_heads:
            raise ValueError("DiT hidden_size must divide evenly by num_heads")
        if self.qk_norm not in (None, "rms_norm"):
            raise NotImplementedError(f"unsupported DiT qk_norm={self.qk_norm!r}")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @classmethod
    def from_flow_dict(cls, data: dict[str, Any], latent_dim: int) -> MingDiTConfig:
        if data.get("flow_model_type") is not None:
            raise NotImplementedError(
                f"unsupported flow_model_type={data.get('flow_model_type')!r}"
            )
        return cls(
            in_channels=int(data.get("z_channels", latent_dim)),
            hidden_size=int(data.get("hidden_size", 1024)),
            depth=int(data.get("depth", 16)),
            num_heads=int(data.get("num_heads", 16)),
            mlp_ratio=float(data.get("mlp_ratio", 4)),
            qk_norm=data.get("qk_norm"),
            pe_attn_head=data.get("pe_attn_head"),
        )

    @classmethod
    def from_aggregator_dict(cls, data: dict[str, Any], latent_dim: int) -> MingDiTConfig:
        return cls(
            in_channels=int(data.get("in_channels", latent_dim)),
            hidden_size=int(data.get("hidden_size", 1024)),
            depth=int(data.get("depth", 8)),
            num_heads=int(data.get("num_heads", 16)),
            mlp_ratio=float(data.get("mlp_ratio", 4)),
            qk_norm=data.get("qk_norm"),
            pe_attn_head=data.get("pe_attn_head"),
        )


@dataclass(frozen=True, kw_only=True)
class MingTTSProtocolConfig:
    protocol_version: str
    prompt_format: str
    tokenizer_contract: str
    sampling_contract: str
    enable_tts_target_language: bool
    infer_tts_language_from_text: bool
    conditioning_mode: str
    prompt_eos_token_id: int
    sample_rate: int
    speaker_embedding_dim: int
    latent_dim: int
    patch_size: int
    history_size: int
    audio_patch_token_id: int
    audio_start_token_id: int
    audio_end_token_id: int
    speaker_start_token_id: int
    speaker_end_token_id: int
    stop_threshold: float
    minimum_decode_steps: int
    maximum_decode_steps: int
    decode_alignment: str
    task_contract: str | None
    task_decode_alignment: dict[str, str]
    with_rml: bool

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MingTTSProtocolConfig:
        valid_protocols = {BASE_PROTOCOL, THINKING_V1_PROTOCOL}
        valid_sampling = {"native_fp32", "device_dtype"}
        valid_alignments = {"old_shift", "unshifted"}

        def _require_bool(name: str, default: bool) -> bool:
            val = data.get(name, default)
            if not isinstance(val, bool):
                raise ValueError(f"tts_config.{name} must be a boolean, got {val!r}")
            return val

        proto = canonical_protocol(data.get("protocol_version", BASE_PROTOCOL))
        if proto not in valid_protocols:
            raise ValueError(f"unsupported tts_config.protocol_version={proto!r}")
        pfmt = canonical_protocol(data.get("prompt_format", proto))
        if pfmt not in valid_protocols:
            raise ValueError(f"unsupported tts_config.prompt_format={pfmt!r}")
        tcontract = canonical_protocol(data.get("tokenizer_contract", proto))
        if tcontract not in valid_protocols:
            raise ValueError(f"unsupported tts_config.tokenizer_contract={tcontract!r}")
        scontract = str(
            data.get(
                "sampling_contract",
                "native_fp32" if proto == BASE_PROTOCOL else "device_dtype",
            )
        )
        if scontract not in valid_sampling:
            raise ValueError(f"unsupported tts_config.sampling_contract={scontract!r}")
        dalign = str(
            data.get(
                "decode_alignment",
                "old_shift" if proto == BASE_PROTOCOL else "unshifted",
            )
        )
        if dalign not in valid_alignments:
            raise ValueError(f"unsupported tts_config.decode_alignment={dalign!r}")

        raw_task_align = data.get("task_decode_alignment")
        if raw_task_align is None:
            raw_task_align = {}
        if not isinstance(raw_task_align, dict):
            raise ValueError("tts_config.task_decode_alignment must be a JSON object")
        task_align: dict[str, str] = {}
        for k, v in raw_task_align.items():
            norm_k = str(k).strip().lower().replace("-", "_")
            norm_v = str(v).strip()
            if not norm_k or norm_v not in valid_alignments:
                raise ValueError(
                    f"unsupported task_decode_alignment entry {k!r}: {v!r}"
                )
            task_align[norm_k] = norm_v

        return cls(
            protocol_version=proto,
            prompt_format=pfmt,
            tokenizer_contract=tcontract,
            sampling_contract=scontract,
            enable_tts_target_language=_require_bool("enable_tts_target_language", False),
            infer_tts_language_from_text=_require_bool("infer_tts_language_from_text", False),
            conditioning_mode=str(data.get("conditioning_mode", "prompt_latent")),
            prompt_eos_token_id=int(data.get("prompt_eos_token_id", 156895)),
            sample_rate=int(data.get("sample_rate", 44100)),
            speaker_embedding_dim=int(data.get("speaker_embedding_dim", 192)),
            latent_dim=int(data.get("latent_dim", 64)),
            patch_size=int(data.get("patch_size", 1)),
            history_size=int(data.get("history_size", 1)),
            audio_patch_token_id=int(data.get("audio_patch_token_id", 157164)),
            audio_start_token_id=int(data.get("audio_start_token_id", 157165)),
            audio_end_token_id=int(data.get("audio_end_token_id", 157166)),
            speaker_start_token_id=int(data.get("speaker_start_token_id", 157175)),
            speaker_end_token_id=int(data.get("speaker_end_token_id", 157176)),
            stop_threshold=float(data.get("stop_threshold", 0.5)),
            minimum_decode_steps=int(data.get("minimum_decode_steps", 13)),
            maximum_decode_steps=int(data.get("maximum_decode_steps", 250)),
            decode_alignment=dalign,
            task_contract=data.get("task_contract"),
            task_decode_alignment=task_align,
            with_rml=_require_bool("with_rml", True),
        )


@dataclass(frozen=True, kw_only=True)
class MingTTSConfig:
    llm: MingLLMConfig
    audio: MingAudioVAEConfig
    flow: MingDiTConfig
    aggregator: MingDiTConfig
    tts: MingTTSProtocolConfig

    def __post_init__(self) -> None:
        if self.tts.sample_rate != self.audio.sample_rate:
            raise ValueError(
                f"TTS sample_rate {self.tts.sample_rate} != "
                f"AudioVAE sample_rate {self.audio.sample_rate}"
            )
        latent_dims = {
            self.tts.latent_dim,
            self.audio.enc_latent_dim,
            self.audio.dec_latent_dim,
            self.flow.in_channels,
            self.aggregator.in_channels,
        }
        if len(latent_dims) != 1:
            raise ValueError(f"latent dimensions disagree across components: {latent_dims}")
        if self.tts.history_size < self.tts.patch_size:
            raise ValueError("history_size must be >= patch_size")

    @property
    def pad_align_samples(self) -> int:
        return self.audio.samples_per_latent * self.tts.patch_size

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MingTTSConfig:
        if data.get("model_type") != MODEL_TYPE:
            raise ValueError(
                f"model_type={data.get('model_type')!r}; expected {MODEL_TYPE!r}"
            )
        tts_cfg = MingTTSProtocolConfig.from_dict(data.get("tts_config") or {})
        return cls(
            llm=MingLLMConfig.from_dict(data["llm_config"]),
            audio=MingAudioVAEConfig.from_dict(data["audio_config"]),
            flow=MingDiTConfig.from_flow_dict(
                data.get("flow_config") or {}, tts_cfg.latent_dim
            ),
            aggregator=MingDiTConfig.from_aggregator_dict(
                data.get("aggregator_config") or {}, tts_cfg.latent_dim
            ),
            tts=tts_cfg,
        )

    @classmethod
    def from_path(cls, model_dir: str | Path) -> MingTTSConfig:
        with (Path(model_dir) / "config.json").open(encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


__all__ = [
    "BASE_PROTOCOL",
    "LLM_MODEL_TYPE",
    "MODEL_TYPE",
    "MingAudioBackboneConfig",
    "MingAudioVAEConfig",
    "MingDiTConfig",
    "MingLLMConfig",
    "MingTTSConfig",
    "MingTTSProtocolConfig",
    "THINKING_V1_PROTOCOL",
    "canonical_protocol",
]
