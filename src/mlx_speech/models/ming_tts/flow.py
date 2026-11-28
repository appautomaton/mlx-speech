"""Pure-MLX Flow-Matching DiT head and Aggregator for Ming-3.0-tts-tiny."""

from __future__ import annotations

import math
from functools import partial

import mlx.core as mx
import mlx.nn as nn

from .config import MingDiTConfig

_EPSS_TIMESTEPS: dict[int, tuple[int, ...]] = {
    5: (0, 2, 4, 8, 16, 32),
    6: (0, 2, 4, 6, 8, 16, 32),
    7: (0, 2, 4, 6, 8, 16, 24, 32),
    10: (0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32),
    12: (0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32),
    16: (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32),
}


def get_epss_timesteps(steps: int, *, sway_sampling_coef: float | None = -1.0) -> mx.array:
    """Compute the Empirically Pruned Step Sampling schedule with sway warp (FP32)."""
    if steps < 1:
        raise ValueError(f"flow steps must be positive, got {steps}")
    grid = _EPSS_TIMESTEPS.get(steps)
    if grid is not None:
        t = mx.array(grid, dtype=mx.float32) * (1.0 / 32.0)
    else:
        t = mx.linspace(0.0, 1.0, steps + 1, dtype=mx.float32)
    if sway_sampling_coef is not None:
        t = t + float(sway_sampling_coef) * (mx.cos((math.pi * 0.5) * t) - 1.0 + t)
    return t


def _xtransformers_rotate_half(x: mx.array) -> mx.array:
    """Pairwise interleaved rotation ``(x0, x1) -> (-x1, x0)`` matching x-transformers."""
    *lead, dim = x.shape
    pairs = x.reshape(*lead, dim // 2, 2)
    x1 = pairs[..., 0]
    x2 = pairs[..., 1]
    return mx.stack([-x2, x1], axis=-1).reshape(*lead, dim)


def compute_xtransformers_rope_cos_sin(
    length: int, inv_freq: mx.array
) -> tuple[mx.array, mx.array]:
    """Precompute ``(cos, sin)`` tables ``[1, 1, length, rot_dim]`` in FP32 once per forward."""
    positions = mx.arange(length, dtype=mx.float32)
    freqs = mx.outer(positions, inv_freq.astype(mx.float32))  # [T, D/2]
    freqs = mx.repeat(freqs, 2, axis=-1)  # [T, D] interleaved [f0, f0, f1, f1, ...]
    return mx.cos(freqs)[None, None, :, :], mx.sin(freqs)[None, None, :, :]


def apply_xtransformers_rope_cos_sin(
    t: mx.array, cos: mx.array, sin: mx.array
) -> mx.array:
    """Apply precomputed FP32 interleaved RoPE tables to ``t [..., T, D]``."""
    orig_dtype = t.dtype
    rot_dim = int(cos.shape[-1])
    t_f32 = t.astype(mx.float32)
    t_rot = t_f32[..., :rot_dim]
    t_pass = t_f32[..., rot_dim:]
    rotated = (t_rot * cos) + (_xtransformers_rotate_half(t_rot) * sin)
    if t_pass.shape[-1] > 0:
        rotated = mx.concatenate([rotated, t_pass], axis=-1)
    return rotated.astype(orig_dtype)


def apply_xtransformers_rope(
    t: mx.array, inv_freq: mx.array, *, seq_len: int | None = None
) -> mx.array:
    """Apply x-transformers RotaryEmbedding (traditional interleaved pairing) in FP32."""
    length = int(t.shape[-2]) if seq_len is None else seq_len
    cos, sin = compute_xtransformers_rope_cos_sin(length, inv_freq)
    return apply_xtransformers_rope_cos_sin(t, cos, sin)


class DiTRMSNorm(nn.Module):
    """RMSNorm casting activations to weight dtype before normalization (matches modules.py)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x.astype(self.weight.dtype), self.weight, self.eps)


@partial(mx.compile, shapeless=True)
def _gelu_tanh(x: mx.array) -> mx.array:
    return nn.gelu_approx(x)


class DiTAttention(nn.Module):
    def __init__(self, config: MingDiTConfig):
        super().__init__()
        dim = config.hidden_size
        self.heads = config.num_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.pe_attn_head = config.pe_attn_head

        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_k = nn.Linear(dim, dim, bias=True)
        self.to_v = nn.Linear(dim, dim, bias=True)
        self.q_norm = DiTRMSNorm(self.head_dim, eps=1e-6) if config.qk_norm == "rms_norm" else None
        self.k_norm = DiTRMSNorm(self.head_dim, eps=1e-6) if config.qk_norm == "rms_norm" else None
        self.to_out = nn.Linear(dim, dim, bias=True)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        batch, length, _ = x.shape
        q = self.to_q(x).reshape(batch, length, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.to_k(x).reshape(batch, length, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.to_v(x).reshape(batch, length, self.heads, self.head_dim).transpose(0, 2, 1, 3)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        if self.pe_attn_head is not None:
            pn = self.pe_attn_head
            q = mx.concatenate(
                [apply_xtransformers_rope_cos_sin(q[:, :pn], cos, sin), q[:, pn:]], axis=1
            )
            k = mx.concatenate(
                [apply_xtransformers_rope_cos_sin(k[:, :pn], cos, sin), k[:, pn:]], axis=1
            )
        else:
            q = apply_xtransformers_rope_cos_sin(q, cos, sin)
            k = apply_xtransformers_rope_cos_sin(k, cos, sin)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=None)
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, self.heads * self.head_dim)
        return self.to_out(out.astype(q.dtype))


class DiTFeedForward(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float):
        super().__init__()
        inner = int(dim * mlp_ratio)
        self.proj_in = nn.Linear(dim, inner, bias=True)
        self.proj_out = nn.Linear(inner, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.proj_out(_gelu_tanh(self.proj_in(x)))


class DiTBlock(nn.Module):
    def __init__(self, config: MingDiTConfig):
        super().__init__()
        self.norm1 = DiTRMSNorm(config.hidden_size, eps=1e-6)
        self.attn = DiTAttention(config)
        self.norm2 = DiTRMSNorm(config.hidden_size, eps=1e-6)
        self.mlp = DiTFeedForward(config.hidden_size, config.mlp_ratio)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class DiTFinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int):
        super().__init__()
        self.norm_final = DiTRMSNorm(hidden_size, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear(self.norm_final(x))


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding (scale=1000, dim=256) + 2-layer SiLU MLP."""

    def __init__(self, hidden_size: int, freq_embed_dim: int = 256):
        super().__init__()
        self.freq_embed_dim = freq_embed_dim
        self.fc1 = nn.Linear(freq_embed_dim, hidden_size, bias=True)
        self.fc2 = nn.Linear(hidden_size, hidden_size, bias=True)

    def __call__(self, timestep: mx.array) -> mx.array:
        half = self.freq_embed_dim // 2
        step = math.log(10000.0) / (half - 1)
        freqs = mx.exp(mx.arange(half, dtype=mx.float32) * -step)
        angles = 1000.0 * timestep.astype(mx.float32)[:, None] * freqs[None, :]
        emb = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)
        emb = emb.astype(self.fc1.weight.dtype)
        return self.fc2(nn.silu(self.fc1(emb)))


def _default_inv_freq(head_dim: int, base: float = 10000.0) -> mx.array:
    return 1.0 / (base ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim))


class MingAggregator(nn.Module):
    """8-layer bidirectional transformer projecting latent patches to LLM hidden space."""

    def __init__(self, config: MingDiTConfig, llm_hidden_size: int):
        super().__init__()
        self.config = config
        self.word_embedder = nn.Embedding(1, config.hidden_size)
        self.x_embedder = nn.Linear(config.in_channels, config.hidden_size, bias=True)
        self.rotary_inv_freq = _default_inv_freq(config.head_dim)
        self.blocks = [DiTBlock(config) for _ in range(config.depth)]
        self.final_layer = DiTFinalLayer(config.hidden_size, llm_hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        """x: ``[batch, patch_size, latent_dim]`` -> ``[batch, 1, llm_hidden_size]``."""
        weight_dtype = self.x_embedder.weight.dtype
        h = self.x_embedder(x.astype(weight_dtype))
        cls = mx.broadcast_to(
            self.word_embedder.weight[0:1][None, :, :], (h.shape[0], 1, h.shape[-1])
        )
        h = mx.concatenate([cls, h], axis=1)
        cos, sin = compute_xtransformers_rope_cos_sin(int(h.shape[1]), self.rotary_inv_freq)
        for block in self.blocks:
            h = block(h, cos, sin)
        return self.final_layer(h)[:, :1, :]


class MingDiT(nn.Module):
    """16-layer Diffusion Transformer head predicting continuous audio latent velocity."""

    def __init__(self, config: MingDiTConfig, llm_cond_dim: int):
        super().__init__()
        self.config = config
        self.t_embedder = TimestepEmbedder(config.hidden_size)
        self.x_embedder = nn.Linear(config.in_channels, config.hidden_size, bias=True)
        self.c_embedder = nn.Linear(llm_cond_dim, config.hidden_size, bias=True)
        self.rotary_inv_freq = _default_inv_freq(config.head_dim)
        self.blocks = [DiTBlock(config) for _ in range(config.depth)]
        self.final_layer = DiTFinalLayer(config.hidden_size, config.in_channels)

    def __call__(
        self,
        x: mx.array,
        t: mx.array,
        c: mx.array,
        latent_history: mx.array,
    ) -> mx.array:
        weight_dtype = self.x_embedder.weight.dtype
        t_emb = self.t_embedder(t)[:, None, :]
        x_now = self.x_embedder(x.astype(weight_dtype))
        x_hist = self.x_embedder(latent_history.astype(weight_dtype))
        c_emb = self.c_embedder(c.astype(weight_dtype))
        y = t_emb + c_emb
        h = mx.concatenate([y, x_hist, x_now], axis=1)
        cos, sin = compute_xtransformers_rope_cos_sin(int(h.shape[1]), self.rotary_inv_freq)
        for block in self.blocks:
            h = block(h, cos, sin)
        return self.final_layer(h)

    def forward_with_cfg(
        self,
        x: mx.array,
        t: mx.array,
        c: mx.array,
        latent_history: mx.array,
        *,
        cfg_scale: float,
        patch_size: int,
    ) -> mx.array:
        if cfg_scale < 1e-5:
            t_vec = mx.broadcast_to(t.reshape(1), (x.shape[0],))
            out = self(x, t_vec, mx.zeros_like(c), latent_history)
            return out[:, -patch_size:, :]
        if cfg_scale == 1.0:
            t_vec = mx.broadcast_to(t.reshape(1), (x.shape[0],))
            out = self(x, t_vec, c, latent_history)
            return out[:, -patch_size:, :]
        x_both = mx.concatenate([x, x], axis=0)
        hist_both = mx.concatenate([latent_history, latent_history], axis=0)
        c_both = mx.concatenate([c, mx.zeros_like(c)], axis=0)
        t_vec = mx.broadcast_to(t.reshape(1), (x_both.shape[0],))
        out = self(x_both, t_vec, c_both, hist_both)[:, -patch_size:, :]
        pred_cond, pred_uncond = mx.split(out, 2, axis=0)
        pred_cond_f = pred_cond.astype(mx.float32)
        pred_uncond_f = pred_uncond.astype(mx.float32)
        return pred_uncond_f + float(cfg_scale) * (pred_cond_f - pred_uncond_f)


class MingFlowHead(nn.Module):
    """Conditional Flow Matching wrapper around MingDiT (EPSS + sway Euler solver)."""

    def __init__(self, config: MingDiTConfig, llm_cond_dim: int):
        super().__init__()
        self.z_channels = config.in_channels
        self.dit = MingDiT(config, llm_cond_dim)

    def sample(
        self,
        cond: mx.array,
        latent_history: mx.array,
        *,
        patch_size: int = 1,
        cfg_scale: float = 2.0,
        steps: int = 10,
        sigma: float = 0.25,
        temperature: float = 0.0,
        sway_sampling_coef: float | None = -1.0,
        initial_noise: mx.array | None = None,
        rng_key: mx.array | None = None,
        rng_keys: mx.array | None = None,
    ) -> mx.array:
        """Integrate flow from t=0 to t=1 in FP32 and return ``[batch, patch_size, z_channels]``.

        Pass either a single ``rng_key`` (shape ``[2]``) or per-row ``rng_keys``
        (shape ``[batch, 2]``). With ``rng_keys``, each batch row draws identical
        noise to running that row alone at ``batch == 1``.
        """
        if rng_key is not None and rng_keys is not None:
            raise ValueError("specify at most one of rng_key or rng_keys")
        batch = int(cond.shape[0])
        per_row_keys = rng_keys is not None
        if per_row_keys:
            assert rng_keys is not None
            if rng_keys.ndim != 2 or int(rng_keys.shape[0]) != batch:
                raise ValueError(
                    f"rng_keys must have shape ({batch}, 2), got {tuple(rng_keys.shape)}"
                )
            split_keys = mx.vmap(mx.random.split)(rng_keys)
            init_keys = split_keys[:, 0]
            loop_keys: mx.array | None = split_keys[:, 1]
            init_key = None
            loop_key = None
        elif rng_key is not None:
            init_key, loop_key = mx.random.split(rng_key)
            init_keys = None
            loop_keys = None
        else:
            init_key = None
            loop_key = None
            init_keys = None
            loop_keys = None

        if initial_noise is not None:
            y = initial_noise.astype(mx.float32)
            if y.shape != (batch, patch_size, self.z_channels):
                raise ValueError(
                    f"initial_noise must have shape {(batch, patch_size, self.z_channels)}, "
                    f"got {tuple(y.shape)}"
                )
        elif per_row_keys:
            assert init_keys is not None
            raw = mx.vmap(
                lambda k: mx.random.normal((self.z_channels, patch_size), dtype=mx.float32, key=k)
            )(init_keys)
            y = raw.transpose(0, 2, 1)
        else:
            # Match upstream shape (B, z_channels, patch_size).transpose(1, 2).
            raw = mx.random.normal(
                (batch, self.z_channels, patch_size), dtype=mx.float32, key=init_key
            )
            y = raw.transpose(0, 2, 1)

        timesteps = get_epss_timesteps(steps, sway_sampling_coef=sway_sampling_coef)
        stochastic = temperature > 0.0 and sigma > 0.0
        for step_idx in range(steps):
            t0 = timesteps[step_idx]
            t1 = timesteps[step_idx + 1]
            dt = t1 - t0
            velocity = self.dit.forward_with_cfg(
                y,
                t0,
                cond,
                latent_history,
                cfg_scale=cfg_scale,
                patch_size=patch_size,
            ).astype(mx.float32)
            y = y + dt * velocity
            if stochastic and step_idx < steps - 1:
                # Upstream Solver stores Euler y1 before applying post-step noise,
                # so the returned final step has no post-step perturbation.
                if per_row_keys:
                    assert loop_keys is not None
                    step_split = mx.vmap(mx.random.split)(loop_keys)
                    loop_keys = step_split[:, 0]
                    step_keys = step_split[:, 1]
                    step_noise = mx.vmap(
                        lambda k: mx.random.normal(
                            (patch_size, self.z_channels), dtype=mx.float32, key=k
                        )
                    )(step_keys)
                else:
                    if loop_key is not None:
                        loop_key, step_key = mx.random.split(loop_key)
                    else:
                        step_key = None
                    step_noise = mx.random.normal(y.shape, dtype=mx.float32, key=step_key)
                y = y + (float(sigma) * math.sqrt(float(temperature))) * mx.sqrt(
                    mx.abs(dt)
                ) * step_noise
        return y


__all__ = [
    "DiTAttention",
    "DiTBlock",
    "DiTFeedForward",
    "DiTFinalLayer",
    "DiTRMSNorm",
    "MingAggregator",
    "MingDiT",
    "MingFlowHead",
    "TimestepEmbedder",
    "apply_xtransformers_rope",
    "get_epss_timesteps",
]
