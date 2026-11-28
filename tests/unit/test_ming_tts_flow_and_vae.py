"""Float64 NumPy oracle tests for Ming-3.0-tts-tiny Flow/DiT, Aggregator, and AudioVAE.

Oracle checks run on CPU so M5 GPU float32 matmul rounding cannot hide real errors;
an explicit GPU parity test verifies Metal execution against CPU.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from mlx_speech.models.ming_tts.audio_vae import (
    AudioVAEQwen2,
    MingAudioVAE,
    MingISTFTHead,
    linear_upsample_1d,
)
from mlx_speech.models.ming_tts.config import (
    MingAudioBackboneConfig,
    MingAudioVAEConfig,
    MingDiTConfig,
)
from mlx_speech.models.ming_tts.flow import (
    MingAggregator,
    MingFlowHead,
    TimestepEmbedder,
    apply_xtransformers_rope,
    get_epss_timesteps,
)


@pytest.fixture(autouse=True)
def _on_cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def test_epss_sway_timesteps_match_formula() -> None:
    t = np.asarray(get_epss_timesteps(10, sway_sampling_coef=-1.0), dtype=np.float64)
    base = np.array([0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32], dtype=np.float64) / 32.0
    expected = base - (np.cos(math.pi * 0.5 * base) - 1.0 + base)  # = 1 - cos(pi*base/2)
    np.testing.assert_allclose(t, expected, atol=1e-6)
    assert t[0] == pytest.approx(0.0, abs=1e-7)
    assert t[-1] == pytest.approx(1.0, abs=1e-6)

    # Non-predefined step count falls back to linspace.
    t_custom = np.asarray(get_epss_timesteps(4, sway_sampling_coef=None), dtype=np.float64)
    np.testing.assert_allclose(t_custom, np.linspace(0.0, 1.0, 5), atol=1e-6)
    with pytest.raises(ValueError, match="positive"):
        get_epss_timesteps(0)


def test_xtransformers_traditional_rope_matches_float64_oracle() -> None:
    rng = np.random.default_rng(11)
    dim = 16
    x_np = rng.standard_normal((2, 3, 5, dim)).astype(np.float32)
    inv_freq_np = (1.0 / (10000.0 ** (np.arange(0, dim, 2, dtype=np.float64) / dim))).astype(
        np.float32
    )
    out = np.asarray(apply_xtransformers_rope(mx.array(x_np), mx.array(inv_freq_np)))

    # Independent float64 oracle: pairwise (x0, x1) -> (x0*cos - x1*sin, x1*cos + x0*sin)
    pos = np.arange(5, dtype=np.float64)
    angles = np.outer(pos, inv_freq_np.astype(np.float64))  # [5, dim/2]
    cos = np.cos(angles)[None, None, :, :]
    sin = np.sin(angles)[None, None, :, :]
    x64 = x_np.astype(np.float64)
    even, odd = x64[..., 0::2], x64[..., 1::2]
    oracle = np.empty_like(x64)
    oracle[..., 0::2] = even * cos - odd * sin
    oracle[..., 1::2] = odd * cos + even * sin
    np.testing.assert_allclose(out, oracle, atol=1e-5, rtol=1e-5)


def test_timestep_embedder_matches_float64_oracle() -> None:
    embedder = TimestepEmbedder(hidden_size=32, freq_embed_dim=16)
    mx.eval(embedder.parameters())
    t_np = np.array([0.0, 0.25, 0.75, 1.0], dtype=np.float32)
    out = np.asarray(embedder(mx.array(t_np)))

    half = 8
    step = math.log(10000.0) / (half - 1)
    freqs = np.exp(np.arange(half, dtype=np.float64) * -step)
    angles = 1000.0 * t_np.astype(np.float64)[:, None] * freqs[None, :]
    emb = np.concatenate([np.sin(angles), np.cos(angles)], axis=-1)
    h = emb @ np.asarray(embedder.fc1.weight, dtype=np.float64).T + np.asarray(
        embedder.fc1.bias, dtype=np.float64
    )
    h = h / (1.0 + np.exp(-h))
    oracle = h @ np.asarray(embedder.fc2.weight, dtype=np.float64).T + np.asarray(
        embedder.fc2.bias, dtype=np.float64
    )
    np.testing.assert_allclose(out, oracle, atol=1e-5, rtol=1e-5)


def test_dit_cfg_and_final_step_has_no_post_noise() -> None:
    rng = np.random.default_rng(23)
    dit_cfg = MingDiTConfig(in_channels=8, hidden_size=32, depth=2, num_heads=4, mlp_ratio=2.0)
    flow = MingFlowHead(dit_cfg, llm_cond_dim=16)
    agg = MingAggregator(dit_cfg, llm_hidden_size=16)
    mx.eval(flow.parameters(), agg.parameters())

    cond = mx.array(rng.standard_normal((1, 1, 16)).astype(np.float32))
    hist = mx.array(rng.standard_normal((1, 1, 8)).astype(np.float32))
    x0 = mx.array(rng.standard_normal((1, 1, 8)).astype(np.float32))

    # Verify CFG formula: v(cfg=2.0) == v(cfg=0.0) + 2.0 * (v(cfg=1.0) - v(cfg=0.0))
    t0 = mx.array(0.25, dtype=mx.float32)
    v_uncond = flow.dit.forward_with_cfg(x0, t0, cond, hist, cfg_scale=0.0, patch_size=1)
    v_cond = flow.dit.forward_with_cfg(x0, t0, cond, hist, cfg_scale=1.0, patch_size=1)
    v_cfg = flow.dit.forward_with_cfg(x0, t0, cond, hist, cfg_scale=2.0, patch_size=1)
    mx.eval(v_uncond, v_cond, v_cfg)
    np.testing.assert_allclose(
        np.asarray(v_cfg),
        np.asarray(v_uncond) + 2.0 * (np.asarray(v_cond) - np.asarray(v_uncond)),
        atol=1e-5,
    )

    # Single Euler step (steps=1): even with temperature > 0, no post-step noise is added to
    # the final returned sample (matches ming_tiny/CFM.py Solver.integrate trajectory[-1]).
    y_det = flow.sample(
        cond, hist, steps=1, cfg_scale=2.0, temperature=0.0, sigma=0.25, initial_noise=x0
    )
    y_stoch = flow.sample(
        cond,
        hist,
        steps=1,
        cfg_scale=2.0,
        temperature=1.5,
        sigma=0.25,
        initial_noise=x0,
        rng_key=mx.random.key(9),
    )
    mx.eval(y_det, y_stoch)
    np.testing.assert_allclose(np.asarray(y_stoch), np.asarray(y_det), atol=1e-6)

    # Multi-step stochastic differs from temperature=0 when steps > 1.
    y_det2 = flow.sample(
        cond, hist, steps=3, cfg_scale=2.0, temperature=0.0, sigma=0.25, initial_noise=x0
    )
    y_stoch2 = flow.sample(
        cond,
        hist,
        steps=3,
        cfg_scale=2.0,
        temperature=1.5,
        sigma=0.25,
        initial_noise=x0,
        rng_key=mx.random.key(9),
    )
    mx.eval(y_det2, y_stoch2)
    assert not np.allclose(np.asarray(y_det2), np.asarray(y_stoch2))

    # Aggregator projects per-frame [T, 1, 8] -> [T, 1, 16] independently per frame.
    batch_lat = mx.array(rng.standard_normal((4, 1, 8)).astype(np.float32))
    out_batch = agg(batch_lat)
    out_single = mx.concatenate([agg(batch_lat[i : i + 1]) for i in range(4)], axis=0)
    mx.eval(out_batch, out_single)
    assert out_batch.shape == (4, 1, 16)
    np.testing.assert_allclose(np.asarray(out_batch), np.asarray(out_single), atol=1e-5)


@pytest.mark.parametrize("length", [1, 3, 7])
def test_linear_upsample_1d_matches_align_corners_false_oracle(length: int) -> None:
    rng = np.random.default_rng(length + 5)
    x_np = rng.standard_normal((2, length, 5)).astype(np.float32)
    out = np.asarray(linear_upsample_1d(mx.array(x_np), scale_factor=4))

    out_len = length * 4
    oracle = np.zeros((2, out_len, 5), dtype=np.float64)
    for i in range(out_len):
        src = min(max((i + 0.5) / 4.0 - 0.5, 0.0), float(length - 1))
        lo = int(math.floor(src))
        hi = min(lo + 1, length - 1)
        alpha = src - lo
        oracle[:, i, :] = (1.0 - alpha) * x_np[:, lo, :] + alpha * x_np[:, hi, :]
    np.testing.assert_allclose(out, oracle, atol=1e-6)


def test_istft_head_matches_float64_numpy_overlap_add_oracle() -> None:
    rng = np.random.default_rng(31)
    hop = 16
    n_fft = hop * 4  # 64
    head = MingISTFTHead(hidden_size=12, n_fft=n_fft, hop_length=hop)
    mx.eval(head.parameters())

    x_np = rng.standard_normal((2, 9, 12)).astype(np.float32)
    audio = np.asarray(head(mx.array(x_np)))
    assert audio.shape == (2, 9 * hop)

    # Independent float64 oracle matching ming_tiny/istft.py
    pred = x_np.astype(np.float64) @ np.asarray(head.out.weight, dtype=np.float64).T + np.asarray(
        head.out.bias, dtype=np.float64
    )
    half = pred.shape[-1] // 2
    mag = np.minimum(np.exp(pred[..., :half]), 100.0)
    phase = pred[..., half:]
    spec = mag * (np.cos(phase) + 1j * np.sin(phase))
    win = np.asarray(head.istft.window, dtype=np.float64)
    frames = np.fft.irfft(spec, n=n_fft, axis=-1) * win[None, None, :]

    t_frames = x_np.shape[1]
    out_size = (t_frames - 1) * hop + n_fft
    pad = (n_fft - hop) // 2
    y = np.zeros((2, out_size), dtype=np.float64)
    env = np.zeros(out_size, dtype=np.float64)
    for t in range(t_frames):
        y[:, t * hop : t * hop + n_fft] += frames[:, t, :]
        env[t * hop : t * hop + n_fft] += win * win
    oracle = y[:, pad : out_size - pad] / env[None, pad : out_size - pad]
    np.testing.assert_allclose(audio, oracle, atol=1e-5, rtol=1e-5)


def test_audio_vae_sliding_window_qwen2_matches_full_masked_attention_oracle() -> None:
    rng = np.random.default_rng(55)
    window = 8
    seq_len = 25  # spans 4 query blocks (> 3 * window)
    cfg = MingAudioBackboneConfig(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        sliding_window=window,
        max_window_layers=0,
        use_sliding_window=True,
    )
    stack = AudioVAEQwen2(cfg)
    mx.eval(stack.parameters())

    x_np = rng.standard_normal((1, seq_len, 32)).astype(np.float32)
    out = np.asarray(stack(mx.array(x_np)))

    # Float64 full-matrix sliding-window causal oracle: j in [i - window + 1, i].
    layer = stack.layers[0]
    x = x_np.astype(np.float64)

    def _rms(a: np.ndarray, w: np.ndarray) -> np.ndarray:
        return (a / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + 1e-6)) * w

    h = _rms(x, np.asarray(layer.input_layernorm.weight, dtype=np.float64))
    attn = layer.self_attn
    q = (
        h @ np.asarray(attn.q_proj.weight, dtype=np.float64).T
        + np.asarray(attn.q_proj.bias, dtype=np.float64)
    ).reshape(1, seq_len, 4, 8).transpose(0, 2, 1, 3)
    k = (
        h @ np.asarray(attn.k_proj.weight, dtype=np.float64).T
        + np.asarray(attn.k_proj.bias, dtype=np.float64)
    ).reshape(1, seq_len, 2, 8).transpose(0, 2, 1, 3)
    v = (
        h @ np.asarray(attn.v_proj.weight, dtype=np.float64).T
        + np.asarray(attn.v_proj.bias, dtype=np.float64)
    ).reshape(1, seq_len, 2, 8).transpose(0, 2, 1, 3)

    inv_freq = 1.0 / (1_000_000.0 ** (np.arange(0, 8, 2, dtype=np.float64) / 8))
    freqs = np.outer(np.arange(seq_len, dtype=np.float64), inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos, sin = np.cos(emb)[None, None], np.sin(emb)[None, None]

    def _neox(a: np.ndarray) -> np.ndarray:
        return a * cos + np.concatenate([-a[..., 4:], a[..., :4]], axis=-1) * sin

    q, k = _neox(q), _neox(k)
    k = np.repeat(k, 2, axis=1)
    v = np.repeat(v, 2, axis=1)

    scores = np.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(8.0)
    q_idx = np.arange(seq_len)[:, None]
    k_idx = np.arange(seq_len)[None, :]
    allowed = (k_idx <= q_idx) & ((q_idx - k_idx) < window)
    scores = np.where(allowed[None, None], scores, -np.inf)
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
    ctx = np.einsum("bhij,bhjd->bhid", probs, v).transpose(0, 2, 1, 3).reshape(1, seq_len, 32)
    x = x + ctx @ np.asarray(attn.o_proj.weight, dtype=np.float64).T

    m_in = _rms(x, np.asarray(layer.post_attention_layernorm.weight, dtype=np.float64))
    gate = m_in @ np.asarray(layer.mlp.gate_proj.weight, dtype=np.float64).T
    up = m_in @ np.asarray(layer.mlp.up_proj.weight, dtype=np.float64).T
    x = x + ((gate / (1.0 + np.exp(-gate))) * up) @ np.asarray(
        layer.mlp.down_proj.weight, dtype=np.float64
    ).T
    oracle = _rms(x, np.asarray(stack.norm.weight, dtype=np.float64))
    np.testing.assert_allclose(out, oracle, atol=2e-5, rtol=2e-5)


def test_audio_vae_roundtrip_shapes_and_full_sequence_cls_aggregator() -> None:
    backbone_cfg = MingAudioBackboneConfig(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        sliding_window=16,
        max_window_layers=0,
        use_sliding_window=True,
    )
    vae_cfg = MingAudioVAEConfig(
        sample_rate=44100,
        patch_size=4,
        enc_input_dim=16,
        enc_hop_size=16,
        enc_latent_dim=8,
        enc_backbone=backbone_cfg,
        enc_aggregator_layers=2,
        dec_output_dim=16,
        dec_latent_dim=8,
        dec_backbone=backbone_cfg,
    )
    vae = MingAudioVAE(vae_cfg)
    mx.eval(vae.parameters())

    # 3 latent frames = 3 * 4 * 16 = 192 samples.
    rng = np.random.default_rng(99)
    wav = mx.array(rng.standard_normal((1, 192)).astype(np.float32))
    latent_a = vae.encode_latent(wav, sample_posterior=False)
    # Perturbing patch 0 MUST influence patch 1 because aggregator runs full-sequence causal attention!
    wav_perturbed = mx.concatenate([wav[:, :64] + 2.0, wav[:, 64:]], axis=1)
    latent_b = vae.encode_latent(wav_perturbed, sample_posterior=False)
    decoded = vae.decode_latent(latent_a)
    mx.eval(latent_a, latent_b, decoded)

    assert latent_a.shape == (1, 3, 8)
    assert decoded.shape == (1, 192)
    assert not np.allclose(np.asarray(latent_a[:, 1, :]), np.asarray(latent_b[:, 1, :]))

    # Sampled posterior differs from deterministic mean.
    sampled = vae.encode_latent(wav, sample_posterior=True, rng_key=mx.random.key(1))
    mx.eval(sampled)
    assert sampled.shape == (1, 3, 8)
    assert not np.allclose(np.asarray(sampled), np.asarray(latent_a))

    if mx.metal.is_available():
        cpu_dec = np.asarray(decoded)
        mx.set_default_device(mx.gpu)
        try:
            gpu_dec = vae.decode_latent(latent_a)
            mx.eval(gpu_dec)
            gpu_dec_np = np.asarray(gpu_dec)
        finally:
            mx.set_default_device(mx.cpu)
        np.testing.assert_allclose(gpu_dec_np, cpu_dec, atol=5e-3, rtol=5e-3)
