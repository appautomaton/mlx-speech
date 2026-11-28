"""Float64 NumPy oracle tests for Ming-3.0-tts-tiny BailingMoE-V3 backbone (KDA, MLA, MoE).

Oracle checks run on CPU so M5 GPU float32 matmul (~1e-3) rounding cannot hide real
numerical errors; an explicit GPU parity test verifies Metal kernels against CPU.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from mlx_speech.models.ming_tts.backbone import (
    BailingMoeV3KimiDeltaAttention,
    BailingMoeV3Model,
    BailingMoeV3MultiLatentAttention,
    BailingMoeV3SparseMoeBlock,
    KDAState,
    MLAKVCache,
)
from mlx_speech.models.ming_tts.config import MingLLMConfig


@pytest.fixture(autouse=True)
def _on_cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _tiny_llm_config(
    *,
    num_layers: int = 4,
    hidden_size: int = 32,
    num_heads: int = 4,
    head_dim: int = 8,
    no_kda_lora: bool = True,
    kda_lower_bound: float | None = -5.0,
    gate_type: str | None = "head_wise",
    rope_interleave: bool = True,
) -> MingLLMConfig:
    return MingLLMConfig(
        vocab_size=64,
        hidden_size=hidden_size,
        intermediate_size=48,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        head_dim=head_dim,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        max_position_embeddings=256,
        rope_theta=10000.0,
        use_qkv_bias=False,
        use_bias=False,
        eos_token_id=(1, 2),
        pad_token_id=0,
        num_experts=8,
        num_shared_experts=1,
        num_experts_per_tok=3,
        n_group=4,
        topk_group=2,
        moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=16,
        first_k_dense_replace=1,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        moe_layer_freq=tuple(0 if i == 0 else 1 for i in range(num_layers)),
        layer_group_size=4,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        rope_interleave=rope_interleave,
        gated_attention_proj_granularity_type=gate_type,
        no_kda_lora=no_kda_lora,
        kda_safe_gate=kda_lower_bound is not None,
        kda_lower_bound=kda_lower_bound,
        short_conv_kernel_size=4,
    )


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _silu_f64(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid_f64(x)


def _softplus_f64(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _rms_norm_f64(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * w


def _depthwise_causal_conv_silu_f64(
    x: np.ndarray, weight_ck1: np.ndarray
) -> np.ndarray:
    # x: [B, T, C], weight_ck1: [C, K, 1]
    b, t, c = x.shape
    k = weight_ck1.shape[1]
    padded = np.pad(x, ((0, 0), (k - 1, 0), (0, 0)))
    taps = weight_ck1[:, :, 0]  # [C, K]
    out = np.zeros((b, t, c), dtype=np.float64)
    for tap in range(k):
        out += padded[:, tap : tap + t, :] * taps[None, None, :, tap]
    return _silu_f64(out)


def _kda_oracle_f64(
    layer: BailingMoeV3KimiDeltaAttention, x_np: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x = x_np.astype(np.float64)
    b, t, _ = x.shape
    h, d = layer.num_heads, layer.head_dim

    q_pre = x @ np.asarray(layer.q_proj.weight, dtype=np.float64).T
    k_pre = x @ np.asarray(layer.k_proj.weight, dtype=np.float64).T
    v_pre = x @ np.asarray(layer.v_proj.weight, dtype=np.float64).T

    q = _depthwise_causal_conv_silu_f64(q_pre, np.asarray(layer.q_conv1d.weight, dtype=np.float64))
    k = _depthwise_causal_conv_silu_f64(k_pre, np.asarray(layer.k_conv1d.weight, dtype=np.float64))
    v = _depthwise_causal_conv_silu_f64(v_pre, np.asarray(layer.v_conv1d.weight, dtype=np.float64))

    if layer.no_kda_lora:
        raw_f = x @ np.asarray(layer.f_proj.weight, dtype=np.float64).T
        raw_g = x @ np.asarray(layer.g_proj.weight, dtype=np.float64).T
    else:
        raw_f = (x @ np.asarray(layer.f_a_proj.weight, dtype=np.float64).T) @ np.asarray(
            layer.f_b_proj.weight, dtype=np.float64
        ).T
        raw_g = (x @ np.asarray(layer.g_a_proj.weight, dtype=np.float64).T) @ np.asarray(
            layer.g_b_proj.weight, dtype=np.float64
        ).T

    beta = _sigmoid_f64(x @ np.asarray(layer.b_proj.weight, dtype=np.float64).T)  # [B, T, H]
    q = q.reshape(b, t, h, d)
    k = k.reshape(b, t, h, d)
    v = v.reshape(b, t, h, d)
    raw_f = raw_f.reshape(b, t, h, d)
    raw_g = raw_g.reshape(b, t, h, d)

    q = (q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6)) * (d**-0.5)
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)

    a_log = np.asarray(layer.A_log, dtype=np.float64).reshape(1, 1, h, 1)
    dt_bias = np.asarray(layer.dt_bias, dtype=np.float64).reshape(1, 1, h, d)
    if layer.lower_bound is not None:
        g = float(layer.lower_bound) * _sigmoid_f64(np.exp(a_log) * (raw_f + dt_bias))
    else:
        g = -np.exp(a_log) * _softplus_f64(raw_f + dt_bias)

    state = np.zeros((b, h, d, d), dtype=np.float64)
    out = np.zeros((b, t, h, d), dtype=np.float64)
    for step in range(t):
        state = state * np.exp(g[:, step])[:, :, :, None]
        kv_mem = np.sum(k[:, step, :, :, None] * state, axis=-2)
        delta = beta[:, step, :, None] * (v[:, step] - kv_mem)
        state = state + k[:, step, :, :, None] * delta[:, :, None, :]
        out[:, step] = np.sum(q[:, step, :, :, None] * state, axis=-2)

    o_norm_w = np.asarray(layer.o_norm.weight, dtype=np.float64)
    out = _rms_norm_f64(out, o_norm_w, layer.rms_norm_eps) * _sigmoid_f64(raw_g)
    out = out.reshape(b, t, h * d) @ np.asarray(layer.o_proj.weight, dtype=np.float64).T
    return out, state


@pytest.mark.parametrize("seq_len", [1, 7, 16, 23, 37])
@pytest.mark.parametrize("lower_bound", [-5.0, None])
def test_kda_chunked_and_stepwise_match_float64_oracle(
    seq_len: int, lower_bound: float | None
) -> None:
    rng = np.random.default_rng(100 + seq_len)
    cfg = _tiny_llm_config(kda_lower_bound=lower_bound)
    layer = BailingMoeV3KimiDeltaAttention(cfg, layer_idx=0)
    # Push A_log / dt_bias into strong decay regime (g near -5) to verify overflow safety.
    layer.A_log = mx.array(rng.uniform(0.5, 2.0, size=(cfg.num_attention_heads,)), dtype=mx.float32)
    layer.dt_bias = mx.array(
        rng.uniform(0.5, 3.0, size=(cfg.num_attention_heads * cfg.head_dim,)),
        dtype=mx.float32,
    )
    mx.eval(layer.parameters())

    x_np = rng.standard_normal((2, seq_len, cfg.hidden_size)).astype(np.float32)
    oracle_out, oracle_state = _kda_oracle_f64(layer, x_np)

    # Full chunked prefill path
    cache_chunk = KDAState.allocate(cfg, batch_size=2, dtype=mx.float32)
    out_chunk = layer(mx.array(x_np), cache_chunk)
    mx.eval(out_chunk, cache_chunk.recurrent)

    # Step-by-step T=1 decode path
    cache_step = KDAState.allocate(cfg, batch_size=2, dtype=mx.float32)
    step_outs = []
    for t in range(seq_len):
        step_outs.append(layer(mx.array(x_np[:, t : t + 1, :]), cache_step))
    out_step = mx.concatenate(step_outs, axis=1)
    mx.eval(out_step, cache_step.recurrent)

    np.testing.assert_allclose(np.asarray(out_chunk), oracle_out, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(np.asarray(cache_chunk.recurrent), oracle_state, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(np.asarray(out_step), oracle_out, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(np.asarray(cache_step.recurrent), oracle_state, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(np.asarray(out_chunk), np.asarray(out_step), atol=1e-4, rtol=1e-4)


def test_kda_lora_branch_matches_oracle() -> None:
    rng = np.random.default_rng(77)
    cfg = _tiny_llm_config(no_kda_lora=False, kda_lower_bound=-5.0)
    layer = BailingMoeV3KimiDeltaAttention(cfg, layer_idx=0)
    mx.eval(layer.parameters())
    x_np = rng.standard_normal((1, 19, cfg.hidden_size)).astype(np.float32)
    oracle_out, oracle_state = _kda_oracle_f64(layer, x_np)

    cache = KDAState.allocate(cfg, batch_size=1, dtype=mx.float32)
    out = layer(mx.array(x_np), cache)
    mx.eval(out, cache.recurrent)
    np.testing.assert_allclose(np.asarray(out), oracle_out, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(np.asarray(cache.recurrent), oracle_state, atol=2e-4, rtol=2e-4)


def _mla_oracle_f64(
    layer: BailingMoeV3MultiLatentAttention, x_np: np.ndarray
) -> np.ndarray:
    """Upstream apply_rotary_pos_emb_interleave + eager attention + gate oracle in float64."""
    x = x_np.astype(np.float64)
    b, s, _ = x.shape
    h = layer.num_heads
    nope, rope_d, v_d = layer.qk_nope_head_dim, layer.qk_rope_head_dim, layer.v_head_dim

    q_a = x @ np.asarray(layer.q_a_proj.weight, dtype=np.float64).T
    q_a = _rms_norm_f64(q_a, np.asarray(layer.q_a_layernorm.weight, dtype=np.float64))
    q_all = (q_a @ np.asarray(layer.q_b_proj.weight, dtype=np.float64).T).reshape(
        b, s, h, nope + rope_d
    ).transpose(0, 2, 1, 3)
    q_pass, q_rot = q_all[..., :nope], q_all[..., nope:]

    comp = x @ np.asarray(layer.kv_a_proj_with_mqa.weight, dtype=np.float64).T
    k_lat, k_rot = comp[..., : layer.kv_lora_rank], comp[..., layer.kv_lora_rank :]
    k_lat = _rms_norm_f64(k_lat, np.asarray(layer.kv_a_layernorm.weight, dtype=np.float64))
    kv = (k_lat @ np.asarray(layer.kv_b_proj.weight, dtype=np.float64).T).reshape(
        b, s, h, nope + v_d
    ).transpose(0, 2, 1, 3)
    k_pass, v_states = kv[..., :nope], kv[..., nope:]
    k_rot = k_rot.reshape(b, 1, s, rope_d)

    # Upstream BailingMoeV3RotaryEmbedding + apply_rotary_pos_emb_interleave
    inv_freq = 1.0 / (layer.rope_theta ** (np.arange(0, rope_d, 2, dtype=np.float64) / rope_d))
    pos = np.arange(s, dtype=np.float64)
    freqs = np.outer(pos, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = np.cos(emb)[None, None, :, :]
    sin = np.sin(emb)[None, None, :, :]

    def _rot_half(a: np.ndarray) -> np.ndarray:
        half = a.shape[-1] // 2
        return np.concatenate([-a[..., half:], a[..., :half]], axis=-1)

    if layer.rope_interleave:
        q_rot = q_rot.reshape(b, h, s, rope_d // 2, 2).transpose(0, 1, 2, 4, 3).reshape(b, h, s, rope_d)
        k_rot = k_rot.reshape(b, 1, s, rope_d // 2, 2).transpose(0, 1, 2, 4, 3).reshape(b, 1, s, rope_d)
    q_rot = q_rot * cos + _rot_half(q_rot) * sin
    k_rot = k_rot * cos + _rot_half(k_rot) * sin
    k_rot = np.broadcast_to(k_rot, (b, h, s, rope_d))

    q_full = np.concatenate([q_pass, q_rot], axis=-1)
    k_full = np.concatenate([k_pass, k_rot], axis=-1)
    scores = np.einsum("bhid,bhjd->bhij", q_full, k_full) * ((nope + rope_d) ** -0.5)
    causal = np.triu(np.full((s, s), -np.inf, dtype=np.float64), k=1)
    scores = scores + causal[None, None, :, :]
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
    attn = np.einsum("bhij,bhjd->bhid", probs, v_states).transpose(0, 2, 1, 3)

    if layer.g_proj is not None:
        gate = _sigmoid_f64(x @ np.asarray(layer.g_proj.weight, dtype=np.float64).T)
        if layer.gate_granularity == "head_wise":
            attn = attn * gate[:, :, :, None]
        else:
            attn = attn * gate.reshape(b, s, h, v_d)
    return attn.reshape(b, s, h * v_d) @ np.asarray(layer.dense.weight, dtype=np.float64).T


@pytest.mark.parametrize("gate_type", ["head_wise", "element_wise", None])
@pytest.mark.parametrize("rope_interleave", [True, False])
def test_mla_matches_interleaved_rope_float64_oracle_and_cache(
    gate_type: str | None, rope_interleave: bool
) -> None:
    rng = np.random.default_rng(42)
    # Use asymmetric qk_head_dim (16+8=24) != v_head_dim (16) like real Ming-3.0-tts-tiny (192 vs 128).
    base = _tiny_llm_config(gate_type=gate_type, rope_interleave=rope_interleave)
    cfg = MingLLMConfig(
        **{
            **base.__dict__,
            "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 8,
            "v_head_dim": 16,
        }
    )
    layer = BailingMoeV3MultiLatentAttention(cfg, layer_idx=3)
    mx.eval(layer.parameters())

    x_np = rng.standard_normal((1, 12, cfg.hidden_size)).astype(np.float32)
    oracle = _mla_oracle_f64(layer, x_np)

    # Prefill all 12 tokens
    cache_full = MLAKVCache.allocate(
        batch_size=1,
        capacity=8,  # intentionally smaller than 12 to exercise cache growth
        num_heads=cfg.num_attention_heads,
        key_dim=cfg.qk_head_dim,
        value_dim=cfg.v_head_dim,
        dtype=mx.float32,
        max_capacity=cfg.max_position_embeddings,
        growth_step=8,
    )
    out_full = layer(mx.array(x_np), cache_full)
    mx.eval(out_full)
    np.testing.assert_allclose(np.asarray(out_full), oracle, atol=2e-5, rtol=2e-5)

    # Prefill 7 + decode 5 tokens one-by-one
    cache_inc = MLAKVCache.allocate(
        batch_size=1,
        capacity=16,
        num_heads=cfg.num_attention_heads,
        key_dim=cfg.qk_head_dim,
        value_dim=cfg.v_head_dim,
        dtype=mx.float32,
        max_capacity=cfg.max_position_embeddings,
    )
    parts = [layer(mx.array(x_np[:, :7, :]), cache_inc)]
    for t in range(7, 12):
        parts.append(layer(mx.array(x_np[:, t : t + 1, :]), cache_inc))
    out_inc = mx.concatenate(parts, axis=1)
    mx.eval(out_inc)
    np.testing.assert_allclose(np.asarray(out_inc), oracle, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("seq_len", [3, 30])  # covers unsorted (<64 pairs) and sorted (>=64 pairs)
def test_moe_group_limited_topk_matches_float64_oracle(seq_len: int) -> None:
    rng = np.random.default_rng(7 + seq_len)
    cfg = _tiny_llm_config()
    moe = BailingMoeV3SparseMoeBlock(cfg)
    moe.gate.weight = mx.array(
        rng.standard_normal((cfg.num_experts, cfg.hidden_size)).astype(np.float32) * 0.2
    )
    moe.gate.expert_bias = mx.array(
        rng.standard_normal((cfg.num_experts,)).astype(np.float32) * 0.3
    )
    moe.experts.gate_proj.weight = mx.array(
        rng.standard_normal((cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size)).astype(
            np.float32
        )
        * 0.1
    )
    moe.experts.up_proj.weight = mx.array(
        rng.standard_normal((cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size)).astype(
            np.float32
        )
        * 0.1
    )
    moe.experts.down_proj.weight = mx.array(
        rng.standard_normal((cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size)).astype(
            np.float32
        )
        * 0.1
    )
    mx.eval(moe.parameters())

    x_np = rng.standard_normal((1, seq_len, cfg.hidden_size)).astype(np.float32)
    out = moe(mx.array(x_np))
    mx.eval(out)

    # Float64 oracle matching BailingMoeV3Gate + BailingMoeV3SparseMoeBlock
    flat = x_np.reshape(-1, cfg.hidden_size).astype(np.float64)
    logits = flat @ np.asarray(moe.gate.weight, dtype=np.float64).T
    scores = _sigmoid_f64(logits)
    biased = scores + np.asarray(moe.gate.expert_bias, dtype=np.float64)[None, :]
    g_size = cfg.num_experts // cfg.n_group
    grouped = biased.reshape(-1, cfg.n_group, g_size)
    group_scores = np.sort(grouped, axis=-1)[..., -2:].sum(axis=-1)
    w_gate = np.asarray(moe.experts.gate_proj.weight, dtype=np.float64)
    w_up = np.asarray(moe.experts.up_proj.weight, dtype=np.float64)
    w_down = np.asarray(moe.experts.down_proj.weight, dtype=np.float64)

    oracle_rows = []
    for n in range(flat.shape[0]):
        top_groups = np.argsort(-group_scores[n])[: cfg.topk_group]
        mask = np.zeros(cfg.num_experts, dtype=bool)
        for g in top_groups:
            mask[g * g_size : (g + 1) * g_size] = True
        masked = np.where(mask, biased[n], -math.inf)
        chosen = np.argsort(-masked)[: cfg.num_experts_per_tok]
        raw_w = scores[n, chosen]
        norm_w = (raw_w / (raw_w.sum() + 1e-20)) * cfg.routed_scaling_factor
        acc = np.zeros(cfg.hidden_size, dtype=np.float64)
        for idx, wt in zip(chosen, norm_w, strict=True):
            h = _silu_f64(flat[n] @ w_gate[idx].T) * (flat[n] @ w_up[idx].T)
            acc += wt * (h @ w_down[idx].T)
        oracle_rows.append(acc)
    routed_oracle = np.stack(oracle_rows, axis=0).reshape(1, seq_len, cfg.hidden_size)
    assert moe.shared_experts is not None
    sh_g = _silu_f64(x_np.astype(np.float64) @ np.asarray(moe.shared_experts.gate_proj.weight, dtype=np.float64).T)
    sh_u = x_np.astype(np.float64) @ np.asarray(moe.shared_experts.up_proj.weight, dtype=np.float64).T
    shared_oracle = (sh_g * sh_u) @ np.asarray(moe.shared_experts.down_proj.weight, dtype=np.float64).T
    np.testing.assert_allclose(np.asarray(out), routed_oracle + shared_oracle, atol=1e-4, rtol=1e-4)


def test_backbone_full_prefill_matches_incremental_decode() -> None:
    rng = np.random.default_rng(19)
    cfg = _tiny_llm_config(num_layers=4)
    model = BailingMoeV3Model(cfg)
    mx.eval(model.parameters())

    embeds = mx.array(rng.standard_normal((1, 10, cfg.hidden_size)).astype(np.float32))
    out_full, _ = model(inputs_embeds=embeds)

    cache = model.make_cache(batch_size=1, initial_capacity=16, dtype=mx.float32)
    h1, cache = model(inputs_embeds=embeds[:, :6, :], cache=cache)
    parts = [h1]
    for t in range(6, 10):
        ht, cache = model(inputs_embeds=embeds[:, t : t + 1, :], cache=cache)
        parts.append(ht)
    out_inc = mx.concatenate(parts, axis=1)
    mx.eval(out_full, out_inc)
    np.testing.assert_allclose(np.asarray(out_inc), np.asarray(out_full), atol=2e-4, rtol=2e-4)


def test_backbone_metal_gpu_matches_cpu() -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")
    mx.random.seed(0)
    rng = np.random.default_rng(123)
    cfg = _tiny_llm_config(num_layers=4)
    model = BailingMoeV3Model(cfg)
    # Give MoE routers clear distinct weights/biases so zero-init ties cannot flip top-k.
    for layer in model.layers:
        if isinstance(layer.mlp, BailingMoeV3SparseMoeBlock):
            layer.mlp.gate.weight = mx.array(
                rng.standard_normal((cfg.num_experts, cfg.hidden_size)).astype(np.float32) * 0.5
            )
            layer.mlp.gate.expert_bias = mx.array(
                np.linspace(-0.4, 0.4, cfg.num_experts, dtype=np.float32)
            )
            layer.mlp.experts.gate_proj.weight = mx.array(
                rng.standard_normal(
                    (cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size)
                ).astype(np.float32)
                * 0.1
            )
            layer.mlp.experts.up_proj.weight = mx.array(
                rng.standard_normal(
                    (cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size)
                ).astype(np.float32)
                * 0.1
            )
            layer.mlp.experts.down_proj.weight = mx.array(
                rng.standard_normal(
                    (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size)
                ).astype(np.float32)
                * 0.1
            )
    mx.eval(model.parameters())
    embeds = mx.array(rng.standard_normal((1, 18, cfg.hidden_size)).astype(np.float32))

    out_cpu, _ = model(inputs_embeds=embeds)
    mx.eval(out_cpu)
    cpu_np = np.asarray(out_cpu)

    mx.set_default_device(mx.gpu)
    try:
        out_gpu, _ = model(inputs_embeds=embeds)
        mx.eval(out_gpu)
        gpu_np = np.asarray(out_gpu)
    finally:
        mx.set_default_device(mx.cpu)

    np.testing.assert_allclose(gpu_np, cpu_np, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("chunked_prefill", [False, True])
def test_batched_left_padded_backbone_matches_single_row(chunked_prefill: bool) -> None:
    """Left-padded batched KDA+MLA prefill, decode, and active-row compaction match B=1."""
    rng = np.random.default_rng(77 + int(chunked_prefill))
    cfg = _tiny_llm_config(num_layers=4)
    model = BailingMoeV3Model(cfg)
    for layer in model.layers:
        if isinstance(layer.mlp, BailingMoeV3SparseMoeBlock):
            layer.mlp.gate.weight = mx.array(
                rng.standard_normal((cfg.num_experts, cfg.hidden_size)).astype(np.float32) * 0.4
            )
            layer.mlp.gate.expert_bias = mx.array(
                np.linspace(-0.3, 0.3, cfg.num_experts, dtype=np.float32)
            )
            for proj in (
                layer.mlp.experts.gate_proj,
                layer.mlp.experts.up_proj,
                layer.mlp.experts.down_proj,
            ):
                proj.weight = mx.array(
                    rng.standard_normal(proj.weight.shape).astype(np.float32) * 0.1
                )
    mx.eval(model.parameters())

    # Three prompts spanning <16, >16, and >32 tokens so KDA chunking is exercised across rows.
    lengths = [5, 19, 37]
    decode_steps = 4
    prompts = [
        mx.array(rng.standard_normal((1, length, cfg.hidden_size)).astype(np.float32))
        for length in lengths
    ]
    decode_inputs = [
        mx.array(rng.standard_normal((1, decode_steps, cfg.hidden_size)).astype(np.float32))
        for _ in lengths
    ]

    # Single-row B=1 reference outputs.
    ref_prefill: list[np.ndarray] = []
    ref_decode: list[list[np.ndarray]] = []
    ref_kda_states: list[np.ndarray] = []
    for p, dec in zip(prompts, decode_inputs, strict=True):
        c_single = model.make_cache(batch_size=1, initial_capacity=64, dtype=mx.float32)
        h_p, c_single = model(inputs_embeds=p, cache=c_single)
        mx.eval(h_p)
        ref_prefill.append(np.asarray(h_p))
        dec_outs: list[np.ndarray] = []
        for t in range(decode_steps):
            h_t, c_single = model(inputs_embeds=dec[:, t : t + 1, :], cache=c_single)
            mx.eval(h_t)
            dec_outs.append(np.asarray(h_t))
        ref_decode.append(dec_outs)
        kda0 = c_single[0]
        assert isinstance(kda0, KDAState)
        ref_kda_states.append(np.asarray(kda0.recurrent))

    # Left-padded batched prefill + decode + mid-decode row compaction (drop row 1 after step 1).
    longest = max(lengths)
    pads = [longest - length for length in lengths]
    pad_arr = mx.array(pads, dtype=mx.int32)
    padded_prompts = mx.concatenate(
        [
            mx.pad(p, [(0, 0), (pad, 0), (0, 0)]) if pad > 0 else p
            for p, pad in zip(prompts, pads, strict=True)
        ],
        axis=0,
    )
    cache = model.make_cache(batch_size=len(lengths), initial_capacity=64, dtype=mx.float32)

    if chunked_prefill:
        parts = []
        for start in range(0, longest, 16):
            end = min(start + 16, longest)
            h_chunk, cache = model(
                inputs_embeds=padded_prompts[:, start:end, :], cache=cache, pads=pad_arr
            )
            parts.append(h_chunk)
        h_batch = mx.concatenate(parts, axis=1)
    else:
        h_batch, cache = model(inputs_embeds=padded_prompts, cache=cache, pads=pad_arr)
    mx.eval(h_batch)

    for i, pad in enumerate(pads):
        valid_out = np.asarray(h_batch[i : i + 1, pad:, :])
        assert np.isfinite(np.asarray(h_batch[i])).all()
        np.testing.assert_allclose(valid_out, ref_prefill[i], atol=1e-4, rtol=1e-4)

    active = [0, 1, 2]
    active_pads = list(pads)
    for t in range(decode_steps):
        step_in = mx.concatenate([decode_inputs[req][:, t : t + 1, :] for req in active], axis=0)
        cur_pad_arr = mx.array(active_pads, dtype=mx.int32) if any(active_pads) else None
        h_step, cache = model(inputs_embeds=step_in, cache=cache, pads=cur_pad_arr)
        mx.eval(h_step)
        for row, req in enumerate(active):
            np.testing.assert_allclose(
                np.asarray(h_step[row : row + 1]), ref_decode[req][t], atol=1e-4, rtol=1e-4
            )
        if t == 1:
            # Compact out row 1 (req 1), keeping reqs [0, 2].
            keep = mx.array([0, 2], dtype=mx.int32)
            for layer_cache in cache:
                layer_cache.select_rows(keep)
            active = [0, 2]
            active_pads = [active_pads[0], active_pads[2]]

    kda0_batch = cache[0]
    assert isinstance(kda0_batch, KDAState)
    mx.eval(kda0_batch.recurrent)
    for row, req in enumerate(active):
        np.testing.assert_allclose(
            np.asarray(kda0_batch.recurrent[row : row + 1]),
            ref_kda_states[req],
            atol=1e-4,
            rtol=1e-4,
        )
