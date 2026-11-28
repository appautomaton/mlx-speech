"""Direct upstream safetensors loader for Ming-3.0-tts-tiny.

Loads the unmodified 16-bit (BF16 + 59 FP32 state tensors) Hugging Face
snapshot directly into RAM without writing any converted files to disk:
- Drops the 6 unused checkpoint tensors (``model.lm_head.weight``, dummy AudioVAE
  ``embed_tokens``, and unused ``audio.encoder.norm.{weight,bias}``).
- Stacks each MoE layer's 128 BF16 experts per projection as ``[E, out, in]``
  and evaluates immediately so shard tensors are freed incrementally.
- Transposes KDA depthwise conv1d kernels from ``[C, 1, K]`` to ``[C, K, 1]``.
- Enforces FP32 preservation on KDA ``A_log`` / ``dt_bias``, MoE ``expert_bias``,
  Flow/Aggregator ``rotary_inv_freq``, and AudioVAE ISTFT ``window``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import mlx.core as mx

from ...checkpoints.sharded import ShardedCheckpointIndex
from .config import MingTTSConfig

EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")

UPSTREAM_EXPERT_KEY = re.compile(
    r"model\.model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\."
    r"(?P<proj>gate_proj|up_proj|down_proj)\.weight"
)

SKIPPED_CHECKPOINT_KEYS: frozenset[str] = frozenset(
    {
        "model.lm_head.weight",
        "audio.encoder.encoder.embed_tokens.weight",
        "audio.encoder.aggregator.embed_tokens.weight",
        "audio.decoder.decoder.embed_tokens.weight",
        "audio.encoder.norm.weight",
        "audio.encoder.norm.bias",
    }
)

_KDA_CONV_SUFFIXES = (
    ".attention.q_conv1d.weight",
    ".attention.k_conv1d.weight",
    ".attention.v_conv1d.weight",
)

_FP32_REQUIRED_SUFFIXES = (
    ".attention.A_log",
    ".attention.dt_bias",
    ".mlp.gate.expert_bias",
)

_FP32_CAST_BUFFERS = frozenset(
    {
        "aggregator.rotary_inv_freq",
        "flow.dit.rotary_inv_freq",
        "audio.decoder.head.istft.window",
    }
)


def _remap_dit_subkey(sub: str) -> str:
    if sub == "rotary_embed.inv_freq":
        return "rotary_inv_freq"
    if sub.startswith("c_embedder.cond_embedder."):
        return "c_embedder." + sub[len("c_embedder.cond_embedder.") :]
    if sub.startswith("t_embedder.time_mlp.0."):
        return "t_embedder.fc1." + sub[len("t_embedder.time_mlp.0.") :]
    if sub.startswith("t_embedder.time_mlp.2."):
        return "t_embedder.fc2." + sub[len("t_embedder.time_mlp.2.") :]
    sub = sub.replace(".attn.to_out.0.", ".attn.to_out.")
    sub = sub.replace(".mlp.ff.0.0.", ".mlp.proj_in.")
    sub = sub.replace(".mlp.ff.2.", ".mlp.proj_out.")
    return sub


def remap_non_expert_key(key: str) -> str:
    """Map one non-expert upstream checkpoint tensor name to its MLX parameter path."""
    if UPSTREAM_EXPERT_KEY.fullmatch(key):
        raise ValueError(f"{key!r} is a routed expert tensor and must be stacked by layer")
    if key in SKIPPED_CHECKPOINT_KEYS:
        raise ValueError(f"{key!r} is in SKIPPED_CHECKPOINT_KEYS")

    if key.startswith("model.model."):
        return "backbone." + key[len("model.model.") :]
    if key.startswith("audio."):
        return key
    if key.startswith("linear_proj_audio."):
        return "aggregator." + _remap_dit_subkey(key[len("linear_proj_audio.") :])
    if key.startswith("flowloss.cfm.model."):
        return "flow.dit." + _remap_dit_subkey(key[len("flowloss.cfm.model.") :])
    if key.startswith("stop_head.") or key.startswith("spk_head."):
        return key
    raise ValueError(f"unknown Ming-3.0-tts-tiny checkpoint key {key!r}")


def transform_non_expert_tensor(key: str, value: mx.array) -> tuple[str, mx.array]:
    """Remap key name, layout, and required FP32 buffer dtypes for one non-expert tensor."""
    mlx_key = remap_non_expert_key(key)
    if mlx_key.endswith(_KDA_CONV_SUFFIXES):
        if value.ndim != 3 or value.shape[1] != 1:
            raise ValueError(
                f"{key}: expected KDA depthwise conv [C, 1, K], got {tuple(value.shape)}"
            )
        value = value.transpose(0, 2, 1)
    elif mlx_key.endswith(_FP32_REQUIRED_SUFFIXES):
        if value.dtype != mx.float32:
            raise TypeError(
                f"{key}: expected float32 state tensor, got {value.dtype}"
            )
    elif mlx_key in _FP32_CAST_BUFFERS:
        # Promote BF16 checkpoint buffers (RoPE inv_freq and ISTFT Hann window) to FP32.
        value = value.astype(mx.float32)
    return mlx_key, value


def _open_weight_map(model_dir: Path) -> tuple[dict[str, str], dict[str, dict[str, mx.array]]]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = ShardedCheckpointIndex.from_directory(model_dir)
        shards = {name: mx.load(str(model_dir / name)) for name in index.shard_names}
        return dict(index.weight_map), shards

    single = model_dir / "model.safetensors"
    if single.is_file():
        loaded = mx.load(str(single))
        return {k: "model.safetensors" for k in loaded}, {"model.safetensors": loaded}

    raise FileNotFoundError(
        f"no model.safetensors.index.json or model.safetensors found in {model_dir}"
    )


def iter_upstream_weights(
    model_dir: Path, config: MingTTSConfig
) -> Iterator[tuple[str, mx.array]]:
    """Stream MLX-named weights directly from the upstream snapshot directory.

    Each tensor is popped from its lazy shard dictionary as soon as it is read.
    Routed experts are stacked and materialized one projection at a time to keep
    peak memory close to the model footprint.
    """
    weight_map, shards = _open_weight_map(model_dir)

    def pop_tensor(key: str) -> mx.array:
        shard_name = weight_map[key]
        shard = shards[shard_name]
        value = shard.pop(key)
        if not shard:
            del shards[shard_name]
        return value

    expert_keys = {k for k in weight_map if UPSTREAM_EXPERT_KEY.fullmatch(k)}
    moe_layers = [
        layer_idx
        for layer_idx in range(config.llm.num_hidden_layers)
        if config.llm.is_moe_layer(layer_idx)
    ]
    expected_expert_keys = {
        f"model.model.layers.{layer}.mlp.experts.{expert}.{proj}.weight"
        for layer in moe_layers
        for expert in range(config.llm.num_experts)
        for proj in EXPERT_PROJECTIONS
    }
    if expert_keys != expected_expert_keys:
        raise ValueError(
            f"routed expert key mismatch: {len(expected_expert_keys - expert_keys)} missing, "
            f"{len(expert_keys - expected_expert_keys)} unexpected"
        )

    non_expert_keys = sorted(weight_map.keys() - expert_keys)
    for key in non_expert_keys:
        if key in SKIPPED_CHECKPOINT_KEYS:
            pop_tensor(key)
            continue
        yield transform_non_expert_tensor(key, pop_tensor(key))

    num_experts = config.llm.num_experts
    for layer in moe_layers:
        base = f"model.model.layers.{layer}.mlp.experts"
        for proj in EXPERT_PROJECTIONS:
            stacked = mx.stack(
                [pop_tensor(f"{base}.{e}.{proj}.weight") for e in range(num_experts)],
                axis=0,
            )
            mx.eval(stacked)
            yield f"backbone.layers.{layer}.mlp.experts.{proj}.weight", stacked


__all__ = [
    "EXPERT_PROJECTIONS",
    "SKIPPED_CHECKPOINT_KEYS",
    "UPSTREAM_EXPERT_KEY",
    "iter_upstream_weights",
    "remap_non_expert_key",
    "transform_non_expert_tensor",
]
