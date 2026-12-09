"""FastConformer v2 acoustic encoder for Cohere Transcribe 2 in pure MLX."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .config import CohereAsrV2EncoderConfig


@mx.compile
def _swiglu(gate: mx.array, up: mx.array) -> mx.array:
    return nn.silu(gate) * up


@mx.compile
def _glu_last_dim(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return x[..., :half] * mx.sigmoid(x[..., half:])


class CohereAsrV2RMSNorm(nn.Module):
    """RMSNorm using fused Metal kernel with float32 internal variance accumulation."""

    def __init__(self, hidden_size: int, eps: float = 2.44140625e-10) -> None:
        super().__init__()
        self.weight = mx.ones((hidden_size,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class CohereAsrV2BatchNorm(nn.Module):
    """Inference-only BatchNorm1d computing normalization in FP32 from running stats."""

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((num_features,))
        self.bias = mx.zeros((num_features,))
        self.running_mean = mx.zeros((num_features,))
        self.running_var = mx.ones((num_features,))

    def __call__(self, x: mx.array) -> mx.array:
        x_f32 = x.astype(mx.float32)
        rm = self.running_mean.astype(mx.float32)
        rv = self.running_var.astype(mx.float32)
        w = self.weight.astype(mx.float32)
        b = self.bias.astype(mx.float32)
        out = (x_f32 - rm) * mx.rsqrt(rv + self.eps) * w + b
        return out.astype(x.dtype)


class CohereAsrV2Subsampling(nn.Module):
    """8x depthwise-separable Conv2d subsampling with SiLU activations."""

    def __init__(self, config: CohereAsrV2EncoderConfig) -> None:
        super().__init__()
        k = config.subsampling_conv_kernel_size
        s = config.subsampling_conv_stride
        ch = config.subsampling_conv_channels
        n_layers = config.num_subsampling_layers
        if n_layers != 3:
            raise ValueError(f"Expected 3 subsampling layers (factor=8), got {n_layers}")

        self._k = k
        self._s = s
        self._pad = (k - 1) // 2
        self._ch = ch
        self._n_layers = n_layers

        self.conv0 = nn.Conv2d(1, ch, kernel_size=k, stride=s, padding=self._pad)
        # Depthwise Conv2d weights in MLX layout (C_out, H, W, 1)
        self.dw_weight_0 = mx.zeros((ch, k, k, 1))
        self.dw_bias_0 = mx.zeros((ch,))
        self.pw_conv_0 = nn.Conv2d(ch, ch, kernel_size=1)

        self.dw_weight_1 = mx.zeros((ch, k, k, 1))
        self.dw_bias_1 = mx.zeros((ch,))
        self.pw_conv_1 = nn.Conv2d(ch, ch, kernel_size=1)

        freq_out = config.num_mel_bins // (s**n_layers)
        self.linear = nn.Linear(ch * freq_out, config.hidden_size, bias=True)

    def _conv_out_lengths(self, lengths: mx.array) -> mx.array:
        add_pad = 2 * self._pad - self._k
        return mx.floor((lengths.astype(mx.float32) + add_pad) / self._s).astype(mx.int32) + 1

    def output_lengths(self, input_lengths: mx.array) -> mx.array:
        lengths = input_lengths.astype(mx.int32)
        for _ in range(self._n_layers):
            lengths = self._conv_out_lengths(lengths)
        return lengths

    @staticmethod
    def _mask_time(x: mx.array, lengths: mx.array | None) -> mx.array:
        if lengths is None:
            return x
        t_cur = x.shape[1]
        valid = mx.arange(t_cur)[None, :] < lengths[:, None]
        return x * valid[:, :, None, None].astype(x.dtype)

    def __call__(
        self,
        input_features: mx.array,
        attention_mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        """Subsample log-Mel features `(B, T_mel, 128)` -> `(B, T_enc, hidden_size)`."""
        current_lengths: mx.array | None = None
        if attention_mask is not None:
            input_features = input_features * attention_mask[:, :, None].astype(
                input_features.dtype
            )
            current_lengths = attention_mask.sum(axis=-1).astype(mx.int32)

        x = input_features[:, :, :, None]  # (B, T, F, 1)

        # Stage 0: Conv2d -> mask -> SiLU
        x = self.conv0(x)
        if current_lengths is not None:
            current_lengths = self._conv_out_lengths(current_lengths)
            x = self._mask_time(x, current_lengths)
        x = nn.silu(x)

        # Stages 1 & 2: Depthwise Conv2d -> mask -> Pointwise Conv2d -> mask -> SiLU
        for dw_w, dw_b, pw in (
            (self.dw_weight_0, self.dw_bias_0, self.pw_conv_0),
            (self.dw_weight_1, self.dw_bias_1, self.pw_conv_1),
        ):
            x = mx.conv2d(
                x,
                dw_w,
                stride=(self._s, self._s),
                padding=(self._pad, self._pad),
                groups=self._ch,
            )
            x = x + dw_b
            if current_lengths is not None:
                current_lengths = self._conv_out_lengths(current_lengths)
                x = self._mask_time(x, current_lengths)
            x = pw(x)
            if current_lengths is not None:
                x = self._mask_time(x, current_lengths)
            x = nn.silu(x)

        # Match PyTorch NCHW -> transpose(1, 2) -> flatten(C, F_out)
        batch, t_out, freq_out, ch = x.shape
        x = x.transpose(0, 1, 3, 2).reshape(batch, t_out, ch * freq_out)
        x = self.linear(x)

        output_mask: mx.array | None = None
        if current_lengths is not None:
            output_mask = mx.arange(t_out)[None, :] < current_lengths[:, None]
        return x, output_mask


class CohereAsrV2EncoderFeedForward(nn.Module):
    """SwiGLU feed-forward block with bias."""

    def __init__(self, config: CohereAsrV2EncoderConfig) -> None:
        super().__init__()
        bias = config.mlp_bias
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(_swiglu(self.gate_proj(x), self.up_proj(x)))


class CohereAsrV2EncoderAttention(nn.Module):
    """Bidirectional self-attention with per-head QK RMSNorm and RoPE."""

    def __init__(self, config: CohereAsrV2EncoderConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.rope_theta = config.rope_theta

        qkv_dim = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, qkv_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, qkv_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, qkv_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(qkv_dim, config.hidden_size, bias=config.attention_output_bias)

        self.use_qk_norm = config.qk_norm
        if self.use_qk_norm:
            self.q_norm = CohereAsrV2RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = CohereAsrV2RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
    ) -> mx.array:
        batch, seq_len, _ = x.shape
        h, d = self.num_heads, self.head_dim

        q = self.q_proj(x).reshape(batch, seq_len, h, d)
        k = self.k_proj(x).reshape(batch, seq_len, h, d)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(batch, seq_len, h, d).transpose(0, 2, 1, 3)

        q = mx.fast.rope(q, d, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, d, traditional=False, base=self.rope_theta, scale=1.0, offset=0)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, h * d)
        return self.o_proj(out)


class CohereAsrV2EncoderConvModule(nn.Module):
    """Conformer convolution module (PW1 -> GLU -> mask -> DWConv1d -> BN -> SiLU -> PW2)."""

    def __init__(self, config: CohereAsrV2EncoderConfig) -> None:
        super().__init__()
        ch = config.hidden_size
        k = config.conv_kernel_size
        bias = config.convolution_bias

        # 1x1 pointwise convolutions represented as nn.Linear for fast GEMM and quantization
        self.pointwise_conv1 = nn.Linear(ch, 2 * ch, bias=bias)
        self.dw_weight = mx.zeros((ch, k, 1))
        self.dw_bias = mx.zeros((ch,)) if bias else None
        self._dw_pad = (k - 1) // 2
        self.norm = CohereAsrV2BatchNorm(ch, eps=1e-5)
        self.pointwise_conv2 = nn.Linear(ch, ch, bias=bias)

    def __call__(
        self,
        x: mx.array,
        conv_mask: mx.array | None = None,
    ) -> mx.array:
        x = _glu_last_dim(self.pointwise_conv1(x))
        if conv_mask is not None:
            x = x * conv_mask[:, :, None].astype(x.dtype)
        x = mx.conv1d(
            x,
            self.dw_weight,
            stride=1,
            padding=self._dw_pad,
            groups=x.shape[-1],
        )
        if self.dw_bias is not None:
            x = x + self.dw_bias
        x = self.norm(x)
        x = nn.silu(x)
        return self.pointwise_conv2(x)


class CohereAsrV2EncoderBlock(nn.Module):
    """Pre-RMSNorm Macaron Conformer block (no per-block final norm)."""

    def __init__(self, config: CohereAsrV2EncoderConfig) -> None:
        super().__init__()
        self.ff_scale = config.feed_forward_residual_scale
        self.norm_feed_forward1 = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.feed_forward1 = CohereAsrV2EncoderFeedForward(config)
        self.norm_self_att = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = CohereAsrV2EncoderAttention(config)
        self.norm_conv = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.conv = CohereAsrV2EncoderConvModule(config)
        self.norm_feed_forward2 = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.feed_forward2 = CohereAsrV2EncoderFeedForward(config)

    def __call__(
        self,
        x: mx.array,
        *,
        attn_mask: mx.array | None = None,
        conv_mask: mx.array | None = None,
    ) -> mx.array:
        x = x + self.ff_scale * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), mask=attn_mask)
        x = x + self.conv(self.norm_conv(x), conv_mask=conv_mask)
        x = x + self.ff_scale * self.feed_forward2(self.norm_feed_forward2(x))
        return x


class CohereAsrV2Encoder(nn.Module):
    """FastConformer v2 encoder with optional intermediate-layer taps and early exit."""

    def __init__(self, config: CohereAsrV2EncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.subsampling = CohereAsrV2Subsampling(config)
        self.layers = [CohereAsrV2EncoderBlock(config) for _ in range(config.num_hidden_layers)]
        self.out_norm = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self,
        input_features: mx.array,
        attention_mask: mx.array | None = None,
        *,
        capture_layers: set[int] | frozenset[int] | None = None,
        stop_after_layer: int | None = None,
        has_padding: bool = True,
    ) -> tuple[mx.array, mx.array | None, dict[int, mx.array]]:
        """Encode log-Mel features `(B, T_mel, 128)`.

        Args:
            capture_layers: 0-indexed encoder block outputs to capture before `out_norm`.
            stop_after_layer: if set, stop running blocks right after this 0-indexed layer
                (skips upper layers and `out_norm`, useful for standalone forced alignment).
            has_padding: hint that `attention_mask` may contain False entries. When False
                and `attention_mask` is None or all valid, avoids building an attention mask.

        Returns:
            last_hidden_state: `(B, T_enc, hidden_size)` (unnormalized if early-exited).
            output_mask: `(B, T_enc)` bool or None.
            captured: dict mapping layer index -> `(B, T_enc, hidden_size)`.
        """
        x, output_mask = self.subsampling(input_features, attention_mask)

        attn_mask: mx.array | None = None
        conv_mask: mx.array | None = None
        if output_mask is not None and has_padding:
            conv_mask = output_mask
            # Boolean mask (B, 1, 1, T_enc): True where valid key positions exist
            attn_mask = output_mask[:, None, None, :]

        captured: dict[int, mx.array] = {}
        for idx, layer in enumerate(self.layers):
            x = layer(x, attn_mask=attn_mask, conv_mask=conv_mask)
            if capture_layers and idx in capture_layers:
                captured[idx] = x
            if stop_after_layer is not None and idx == stop_after_layer:
                return x, output_mask, captured

        x = self.out_norm(x)
        return x, output_mask, captured
