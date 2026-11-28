"""Pure-MLX AudioVAE (44.1 kHz, 12.5 Hz latents) for Ming-3.0-tts-tiny.

Matches the upstream ``AudioVAE`` contract:
- Encoder: 882-sample frames -> ``fc1`` (no bias) -> ``fc2`` -> 24-layer causal
  sliding-window (64) Qwen2 -> pad to ``patch_size=4`` and append learnable CLS
  per patch, flattened back to full sequence -> 4-layer causal sliding-window (64)
  Qwen2 aggregator -> extract CLS slots -> ``fc3`` -> DiagonalGaussian posterior.
- Decoder: ``fc1`` -> 4x linear upsampling (``align_corners=False``) -> 24-layer
  causal sliding-window (64) Qwen2 -> same-padded ``ISTFTHead`` (``n_fft=3528``,
  ``hop_length=882``).
"""

from __future__ import annotations

import math
from functools import partial

import mlx.core as mx
import mlx.nn as nn

from .config import MingAudioBackboneConfig, MingAudioVAEConfig


@partial(mx.compile, shapeless=True)
def _swiglu(gate: mx.array, up: mx.array) -> mx.array:
    return nn.silu(gate) * up


class _AudioRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((hidden_size,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class _SlidingQwen2Attention(nn.Module):
    """Causal GQA with optional sliding window, processed in bounded query blocks."""

    def __init__(self, config: MingAudioBackboneConfig, layer_idx: int):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rope_theta = config.rope_theta
        use_window = (
            config.use_sliding_window
            and config.sliding_window is not None
            and layer_idx >= config.max_window_layers
        )
        self.sliding_window = config.sliding_window if use_window else None

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        batch, length, _ = x.shape
        q = self.q_proj(x).reshape(batch, length, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(batch, length, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(batch, length, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)

        window = self.sliding_window
        if window is None or length <= window:
            mask: str | None = "causal" if length > 1 else None
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        else:
            # Query-block sliding attention keeps peak mask memory O(window^2).
            chunks: list[mx.array] = []
            for start in range(0, length, window):
                end = min(start + window, length)
                k_start = max(0, start - (window - 1))
                q_pos = mx.arange(start, end, dtype=mx.int32)[:, None]
                k_pos = mx.arange(k_start, end, dtype=mx.int32)[None, :]
                allowed = (k_pos <= q_pos) & ((q_pos - k_pos) < window)
                chunk_out = mx.fast.scaled_dot_product_attention(
                    q[:, :, start:end, :],
                    k[:, :, k_start:end, :],
                    v[:, :, k_start:end, :],
                    scale=self.scale,
                    mask=allowed[None, None, :, :],
                )
                chunks.append(chunk_out)
            out = mx.concatenate(chunks, axis=2)

        out = out.transpose(0, 2, 1, 3).reshape(batch, length, self.num_heads * self.head_dim)
        return self.o_proj(out)


class _SlidingQwen2MLP(nn.Module):
    def __init__(self, config: MingAudioBackboneConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(_swiglu(self.gate_proj(x), self.up_proj(x)))


class _SlidingQwen2Layer(nn.Module):
    def __init__(self, config: MingAudioBackboneConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = _AudioRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _SlidingQwen2Attention(config, layer_idx)
        self.post_attention_layernorm = _AudioRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = _SlidingQwen2MLP(config)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class AudioVAEQwen2(nn.Module):
    """Causal sliding-window Qwen2 stack operating directly on continuous embeddings."""

    def __init__(self, config: MingAudioBackboneConfig, *, num_layers: int | None = None):
        super().__init__()
        layer_count = config.num_hidden_layers if num_layers is None else num_layers
        self.layers = [_SlidingQwen2Layer(config, idx) for idx in range(layer_count)]
        self.norm = _AudioRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


def linear_upsample_1d(x: mx.array, scale_factor: int) -> mx.array:
    """1D linear upsampling matching ``torch.nn.Upsample(mode='linear', align_corners=False)``.

    Args:
        x: Tensor of shape ``[batch, length, channels]``.
        scale_factor: Positive integer upsampling factor.
    """
    if scale_factor < 1:
        raise ValueError(f"scale_factor must be positive, got {scale_factor}")
    if scale_factor == 1:
        return x
    length = int(x.shape[1])
    if length < 1:
        raise ValueError("cannot upsample an empty sequence")
    out_length = length * scale_factor
    coords = (mx.arange(out_length, dtype=mx.float32) + 0.5) / float(scale_factor) - 0.5
    coords = mx.clip(coords, 0.0, float(length - 1))
    idx0 = mx.floor(coords).astype(mx.int32)
    idx1 = mx.minimum(idx0 + 1, length - 1)
    w1 = (coords - idx0.astype(mx.float32))[None, :, None]
    w0 = 1.0 - w1
    x_f32 = x.astype(mx.float32)
    out = w0 * x_f32[:, idx0, :] + w1 * x_f32[:, idx1, :]
    return out.astype(x.dtype)


def _overlap_add_blocks(frames: mx.array, hop_length: int) -> mx.array:
    """Vectorized overlap-add for ``frames`` of shape ``[batch, num_frames, n_fft]``."""
    batch, num_frames, n_fft = frames.shape
    if n_fft % hop_length != 0:
        raise ValueError(f"n_fft={n_fft} must be a multiple of hop_length={hop_length}")
    blocks_per_frame = n_fft // hop_length
    split = frames.reshape(batch, num_frames, blocks_per_frame, hop_length)
    total: mx.array | None = None
    for idx in range(blocks_per_frame):
        padded = mx.pad(
            split[:, :, idx, :],
            [(0, 0), (idx, blocks_per_frame - 1 - idx), (0, 0)],
        )
        total = padded if total is None else total + padded
    assert total is not None
    return total.reshape(batch, (num_frames + blocks_per_frame - 1) * hop_length)


class MingISTFT(nn.Module):
    """Same-padded Inverse STFT matching upstream ``ming_tiny/istft.py``."""

    def __init__(self, n_fft: int, hop_length: int):
        super().__init__()
        if n_fft % hop_length != 0:
            raise ValueError(f"n_fft={n_fft} must be divisible by hop_length={hop_length}")
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.pad = (n_fft - hop_length) // 2
        # Periodic Hann window matching torch.hann_window(n_fft, periodic=True).
        n = mx.arange(n_fft, dtype=mx.float32)
        self.window = 0.5 - 0.5 * mx.cos((2.0 * math.pi / n_fft) * n)

    def __call__(self, real: mx.array, imag: mx.array) -> mx.array:
        """Reconstruct ``[batch, num_frames * hop_length]`` FP32 waveform from real/imag specs."""
        if real.ndim != 3 or imag.shape != real.shape:
            raise ValueError(f"expected matching 3D real/imag specs, got {real.shape} and {imag.shape}")
        num_frames = int(real.shape[1])
        if num_frames < 1:
            raise ValueError("ISTFT requires at least one frame")
        spec = real.astype(mx.float32) + 1j * imag.astype(mx.float32)
        window = self.window.astype(mx.float32)
        ifft = mx.fft.irfft(spec, n=self.n_fft, axis=-1) * window[None, None, :]
        y = _overlap_add_blocks(ifft, self.hop_length)
        pad = self.pad
        y = y[:, pad : y.shape[1] - pad]

        win_sq = mx.broadcast_to((window * window)[None, None, :], (1, num_frames, self.n_fft))
        envelope = _overlap_add_blocks(win_sq, self.hop_length)[0, pad : -pad if pad else None]
        return y / mx.maximum(envelope[None, :], 1e-11)


class MingISTFTHead(nn.Module):
    def __init__(self, hidden_size: int, n_fft: int, hop_length: int):
        super().__init__()
        self.out = nn.Linear(hidden_size, n_fft + 2, bias=True)
        self.istft = MingISTFT(n_fft=n_fft, hop_length=hop_length)

    def __call__(self, x: mx.array) -> mx.array:
        pred = self.out(x).astype(mx.float32)
        mag, phase = mx.split(pred, 2, axis=-1)
        mag = mx.minimum(mx.exp(mag), 100.0)
        real = mag * mx.cos(phase)
        imag = mag * mx.sin(phase)
        return self.istft(real, imag)


class MingAudioEncoder(nn.Module):
    def __init__(self, config: MingAudioVAEConfig):
        super().__init__()
        self.input_dim = config.enc_input_dim
        self.hop_size = config.enc_hop_size
        self.latent_dim = config.enc_latent_dim
        self.patch_size = config.patch_size
        hidden = config.enc_backbone.hidden_size

        self.fc1 = nn.Linear(self.input_dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, hidden, bias=True)
        self.encoder = AudioVAEQwen2(config.enc_backbone)
        self.aggregator = AudioVAEQwen2(
            config.enc_backbone, num_layers=config.enc_aggregator_layers
        )
        self.cls_embed = mx.zeros((1, 1, hidden))
        self.fc3 = nn.Linear(hidden, self.latent_dim * 2, bias=True)

    def _frame_waveform(self, waveform: mx.array) -> mx.array:
        batch, length = waveform.shape
        if length < 1:
            raise ValueError("AudioVAE encoder waveform must not be empty")
        num_frames = (length + self.hop_size - 1) // self.hop_size
        expected_len = (num_frames - 1) * self.hop_size + self.input_dim
        pad = expected_len - length
        if pad > 0:
            waveform = mx.pad(waveform, [(0, 0), (0, pad)])
        return waveform.reshape(batch, num_frames, self.input_dim)

    def _pad_patch_insert_cls(self, x: mx.array) -> tuple[mx.array, int]:
        batch, num_frames, hidden = x.shape
        rem = num_frames % self.patch_size
        if rem:
            x = mx.pad(x, [(0, 0), (0, self.patch_size - rem), (0, 0)])
        num_patches = int(x.shape[1]) // self.patch_size
        patched = x.reshape(batch, num_patches, self.patch_size, hidden)
        cls = mx.broadcast_to(
            self.cls_embed.astype(x.dtype).reshape(1, 1, 1, hidden),
            (batch, num_patches, 1, hidden),
        )
        interleaved = mx.concatenate([patched, cls], axis=2)
        return interleaved.reshape(batch, num_patches * (self.patch_size + 1), hidden), num_patches

    def __call__(self, waveform: mx.array) -> mx.array:
        """Encode ``[batch, samples]`` waveform to ``[batch, frames, 2 * latent_dim]`` parameters."""
        weight_dtype = self.fc1.weight.dtype
        frames = self._frame_waveform(waveform).astype(weight_dtype)
        x = self.fc2(self.fc1(frames))
        x = self.encoder(x)
        interleaved, num_patches = self._pad_patch_insert_cls(x)
        x = self.aggregator(interleaved)
        x = x.reshape(waveform.shape[0], num_patches, self.patch_size + 1, -1)[:, :, -1, :]
        return self.fc3(x)


class MingAudioDecoder(nn.Module):
    def __init__(self, config: MingAudioVAEConfig):
        super().__init__()
        self.patch_size = config.patch_size
        self.hop_length = config.dec_output_dim
        hidden = config.dec_backbone.hidden_size

        self.fc1 = nn.Linear(config.dec_latent_dim, hidden, bias=True)
        self.decoder = AudioVAEQwen2(config.dec_backbone)
        self.head = MingISTFTHead(
            hidden_size=hidden,
            n_fft=self.hop_length * 4,
            hop_length=self.hop_length,
        )

    def __call__(self, latent: mx.array) -> mx.array:
        """Decode ``[batch, frames, latent_dim]`` to ``[batch, samples]`` FP32 waveform."""
        weight_dtype = self.fc1.weight.dtype
        x = self.fc1(latent.astype(weight_dtype))
        x = linear_upsample_1d(x, self.patch_size)
        x = self.decoder(x)
        return self.head(x)


class MingAudioVAE(nn.Module):
    """44.1 kHz AudioVAE encoding prompt waveforms and decoding generated 12.5 Hz latents."""

    def __init__(self, config: MingAudioVAEConfig):
        super().__init__()
        self.config = config
        self.encoder = MingAudioEncoder(config)
        self.decoder = MingAudioDecoder(config)

    def encode_latent(
        self,
        waveform: mx.array,
        *,
        sample_posterior: bool = True,
        noise: mx.array | None = None,
        rng_key: mx.array | None = None,
    ) -> mx.array:
        """Encode ``[samples]`` or ``[batch, samples]`` waveform to ``[batch, frames, 64]``."""
        if waveform.ndim == 1:
            waveform = waveform[None, :]
        if waveform.ndim != 2:
            raise ValueError(f"AudioVAE expects 1D or 2D waveform, got {waveform.shape}")
        params = self.encoder(waveform)
        mean, scale = mx.split(params, 2, axis=-1)
        if not sample_posterior:
            return mean
        std = nn.softplus(scale.astype(mx.float32)) + 1e-4
        if noise is None:
            noise = mx.random.normal(mean.shape, dtype=mx.float32, key=rng_key)
        else:
            noise = noise.astype(mx.float32)
        return (mean.astype(mx.float32) + std * noise).astype(mean.dtype)

    def decode_latent(self, latent: mx.array) -> mx.array:
        """Decode ``[batch, frames, 64]`` latents to ``[batch, samples]`` FP32 audio."""
        if latent.ndim != 3:
            raise ValueError(f"AudioVAE expects 3D latents, got {latent.shape}")
        return self.decoder(latent)


__all__ = [
    "AudioVAEQwen2",
    "MingAudioDecoder",
    "MingAudioEncoder",
    "MingAudioVAE",
    "MingISTFT",
    "MingISTFTHead",
    "linear_upsample_1d",
]
