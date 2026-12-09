"""Transformer v2 decoder with preallocated self-KV and precomputed cross-KV caches."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from .config import CohereAsrV2DecoderConfig
from .encoder import CohereAsrV2RMSNorm, _swiglu


@dataclass
class CohereAsrV2DecoderCache:
    """Preallocated self-attention KV buffers and precomputed cross-attention KV pairs.

    Self-attention caches use `(B, H_kv, capacity, D)` layout so `mx.fast.rope` and
    `mx.fast.scaled_dot_product_attention` operate without per-step transposes.
    Cross-attention caches use `(B, H_q, T_enc, D)` with per-head `k_norm` already applied.
    """

    self_keys: list[mx.array]
    self_values: list[mx.array]
    cross_keys: list[mx.array]
    cross_values: list[mx.array]
    offset: int = 0
    capacity: int = 0

    @classmethod
    def allocate(
        cls,
        *,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        capacity: int,
        head_dim: int,
        dtype: mx.Dtype,
        cross_keys: list[mx.array],
        cross_values: list[mx.array],
    ) -> "CohereAsrV2DecoderCache":
        shape = (batch_size, num_kv_heads, capacity, head_dim)
        return cls(
            self_keys=[mx.zeros(shape, dtype=dtype) for _ in range(num_layers)],
            self_values=[mx.zeros(shape, dtype=dtype) for _ in range(num_layers)],
            cross_keys=cross_keys,
            cross_values=cross_values,
            offset=0,
            capacity=capacity,
        )

    def ensure_capacity(self, required: int, *, step: int = 256, max_capacity: int = 4096) -> None:
        if required <= self.capacity:
            return
        if required > max_capacity:
            raise ValueError(
                f"Decoder KV cache length {required} exceeds max_position_embeddings={max_capacity}"
            )
        new_cap = min(((required + step - 1) // step) * step, max_capacity)
        pad_len = new_cap - self.capacity
        for i in range(len(self.self_keys)):
            k = self.self_keys[i]
            v = self.self_values[i]
            pad_shape = (k.shape[0], k.shape[1], pad_len, k.shape[3])
            self.self_keys[i] = mx.concatenate([k, mx.zeros(pad_shape, dtype=k.dtype)], axis=2)
            self.self_values[i] = mx.concatenate([v, mx.zeros(pad_shape, dtype=v.dtype)], axis=2)
        self.capacity = new_cap


class CohereAsrV2DecoderMLP(nn.Module):
    def __init__(self, config: CohereAsrV2DecoderConfig) -> None:
        super().__init__()
        bias = config.mlp_bias
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(_swiglu(self.gate_proj(x), self.up_proj(x)))


class CohereAsrV2SelfAttention(nn.Module):
    """Causal GQA self-attention with per-head QK RMSNorm before RoPE."""

    def __init__(self, config: CohereAsrV2DecoderConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.rope_theta = config.rope_theta

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        bias = config.attention_bias

        self.q_proj = nn.Linear(config.hidden_size, q_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_dim, bias=bias)
        self.o_proj = nn.Linear(q_dim, config.hidden_size, bias=bias)

        self.q_norm = CohereAsrV2RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = CohereAsrV2RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def project_qkv(
        self, x: mx.array, offset: int | mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        batch, seq_len, _ = x.shape
        d = self.head_dim

        q = self.q_norm(self.q_proj(x).reshape(batch, seq_len, self.num_heads, d)).transpose(
            0, 2, 1, 3
        )
        k = self.k_norm(self.k_proj(x).reshape(batch, seq_len, self.num_kv_heads, d)).transpose(
            0, 2, 1, 3
        )
        v = self.v_proj(x).reshape(batch, seq_len, self.num_kv_heads, d).transpose(0, 2, 1, 3)

        q = mx.fast.rope(q, d, traditional=False, base=self.rope_theta, scale=1.0, offset=offset)
        k = mx.fast.rope(k, d, traditional=False, base=self.rope_theta, scale=1.0, offset=offset)
        return q, k, v

    def __call__(
        self,
        x: mx.array,
        *,
        offset: int = 0,
        k_buf: mx.array | None = None,
        v_buf: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Uncached or preallocated-cache forward (handles both T>1 prefill and T=1 step)."""
        batch, seq_len, _ = x.shape
        q, k, v = self.project_qkv(x, offset=offset)

        if k_buf is not None and v_buf is not None:
            end = offset + seq_len
            k_buf[:, :, offset:end, :] = k
            v_buf[:, :, offset:end, :] = v
            k_attn = k_buf[:, :, :end, :]
            v_attn = v_buf[:, :, :end, :]
            mask: str | None = "causal" if seq_len > 1 else None
            out = mx.fast.scaled_dot_product_attention(
                q, k_attn, v_attn, scale=self.scale, mask=mask
            )
            out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1)
            return self.o_proj(out), k_buf, v_buf

        mask = "causal" if seq_len > 1 else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1)
        return self.o_proj(out), k, v

    def step_static(
        self,
        x: mx.array,
        *,
        pos: int | mx.array,
        k_buf: mx.array,
        v_buf: mx.array,
        self_mask: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Static-shape single-token step for `@mx.compile` (uses `mx.slice_update`)."""
        batch = x.shape[0]
        pos_1d = mx.array(pos, dtype=mx.int32).reshape(1)
        pos_0d = pos_1d[0]
        q, k, v = self.project_qkv(x, offset=pos_0d)
        k_buf = mx.slice_update(k_buf, k, start_indices=pos_1d, axes=(2,))
        v_buf = mx.slice_update(v_buf, v, start_indices=pos_1d, axes=(2,))
        out = mx.fast.scaled_dot_product_attention(
            q, k_buf, v_buf, scale=self.scale, mask=self_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(batch, 1, -1)
        return self.o_proj(out), k_buf, v_buf


class CohereAsrV2CrossAttention(nn.Module):
    """Cross-attention over projected encoder states with per-head QK RMSNorm (no RoPE)."""

    def __init__(self, config: CohereAsrV2DecoderConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        proj_dim = self.num_heads * self.head_dim
        bias = config.attention_bias

        self.q_proj = nn.Linear(config.hidden_size, proj_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, proj_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, proj_dim, bias=bias)
        self.o_proj = nn.Linear(proj_dim, config.hidden_size, bias=bias)

        self.q_norm = CohereAsrV2RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = CohereAsrV2RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def compute_kv(self, encoder_hidden_states: mx.array) -> tuple[mx.array, mx.array]:
        """Precompute normalized encoder K and V once per utterance."""
        batch, src_len, _ = encoder_hidden_states.shape
        h, d = self.num_heads, self.head_dim
        k = self.k_norm(self.k_proj(encoder_hidden_states).reshape(batch, src_len, h, d)).transpose(
            0, 2, 1, 3
        )
        v = self.v_proj(encoder_hidden_states).reshape(batch, src_len, h, d).transpose(0, 2, 1, 3)
        return k, v

    def __call__(
        self,
        x: mx.array,
        *,
        cross_k: mx.array,
        cross_v: mx.array,
        encoder_mask: mx.array | None = None,
    ) -> mx.array:
        batch, tgt_len, _ = x.shape
        h, d = self.num_heads, self.head_dim
        q = self.q_norm(self.q_proj(x).reshape(batch, tgt_len, h, d)).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(
            q, cross_k, cross_v, scale=self.scale, mask=encoder_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(batch, tgt_len, h * d)
        return self.o_proj(out)


class CohereAsrV2DecoderLayer(nn.Module):
    def __init__(self, config: CohereAsrV2DecoderConfig) -> None:
        super().__init__()
        self.input_layernorm = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = CohereAsrV2SelfAttention(config)
        self.post_attention_layernorm = CohereAsrV2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.encoder_attn = CohereAsrV2CrossAttention(config)
        self.final_layernorm = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = CohereAsrV2DecoderMLP(config)

    def __call__(
        self,
        x: mx.array,
        *,
        cross_k: mx.array,
        cross_v: mx.array,
        encoder_mask: mx.array | None = None,
        offset: int = 0,
        k_buf: mx.array | None = None,
        v_buf: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        attn_out, k_out, v_out = self.self_attn(
            self.input_layernorm(x), offset=offset, k_buf=k_buf, v_buf=v_buf
        )
        x = x + attn_out
        x = x + self.encoder_attn(
            self.post_attention_layernorm(x),
            cross_k=cross_k,
            cross_v=cross_v,
            encoder_mask=encoder_mask,
        )
        x = x + self.mlp(self.final_layernorm(x))
        return x, k_out, v_out

    def step_static(
        self,
        x: mx.array,
        *,
        pos: mx.array,
        k_buf: mx.array,
        v_buf: mx.array,
        self_mask: mx.array,
        cross_k: mx.array,
        cross_v: mx.array,
        encoder_mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        attn_out, k_buf, v_buf = self.self_attn.step_static(
            self.input_layernorm(x),
            pos=pos,
            k_buf=k_buf,
            v_buf=v_buf,
            self_mask=self_mask,
        )
        x = x + attn_out
        x = x + self.encoder_attn(
            self.post_attention_layernorm(x),
            cross_k=cross_k,
            cross_v=cross_v,
            encoder_mask=encoder_mask,
        )
        x = x + self.mlp(self.final_layernorm(x))
        return x, k_buf, v_buf


class CohereAsrV2Decoder(nn.Module):
    """Transformer v2 decoder with tied output embeddings and precomputed cross-KV."""

    def __init__(self, config: CohereAsrV2DecoderConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.encoder_bridge = nn.Linear(
            config.encoder_hidden_size, config.hidden_size, bias=False
        )
        self.layers = [CohereAsrV2DecoderLayer(config) for _ in range(config.num_hidden_layers)]
        self.norm = CohereAsrV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def prepare_cache(
        self,
        encoder_states: mx.array,
        *,
        capacity: int = 512,
    ) -> CohereAsrV2DecoderCache:
        """Project encoder states and precompute cross-attention K/V for every layer."""
        projected = self.encoder_bridge(encoder_states)
        cross_keys: list[mx.array] = []
        cross_values: list[mx.array] = []
        for layer in self.layers:
            ck, cv = layer.encoder_attn.compute_kv(projected)
            cross_keys.append(ck)
            cross_values.append(cv)
        return CohereAsrV2DecoderCache.allocate(
            num_layers=len(self.layers),
            batch_size=int(encoder_states.shape[0]),
            num_kv_heads=self.config.num_key_value_heads,
            capacity=capacity,
            head_dim=self.config.head_dim,
            dtype=projected.dtype,
            cross_keys=cross_keys,
            cross_values=cross_values,
        )

    def project_logits(self, hidden_states: mx.array) -> mx.array:
        return self.embed_tokens.as_linear(hidden_states)

    def __call__(
        self,
        input_ids: mx.array,
        *,
        encoder_states: mx.array | None = None,
        encoder_mask: mx.array | None = None,
        cache: CohereAsrV2DecoderCache | None = None,
    ) -> mx.array:
        """Forward pass returning logits `(B, T, vocab_size)`.

        If `cache` is provided, writes K/V into `cache` in-place and advances `cache.offset`.
        If `cache` is None, runs an uncached full-sequence pass using `encoder_states`.
        """
        seq_len = int(input_ids.shape[1])
        x = self.embed_tokens(input_ids)

        enc_attn_mask = (
            encoder_mask[:, None, None, :] if encoder_mask is not None else None
        )

        if cache is None:
            if encoder_states is None:
                raise ValueError("encoder_states is required when cache is None")
            projected = self.encoder_bridge(encoder_states)
            for layer in self.layers:
                ck, cv = layer.encoder_attn.compute_kv(projected)
                x, _, _ = layer(x, cross_k=ck, cross_v=cv, encoder_mask=enc_attn_mask, offset=0)
            return self.project_logits(self.norm(x))

        cache.ensure_capacity(
            cache.offset + seq_len, max_capacity=self.config.max_position_embeddings
        )
        offset = cache.offset
        for i, layer in enumerate(self.layers):
            x, cache.self_keys[i], cache.self_values[i] = layer(
                x,
                cross_k=cache.cross_keys[i],
                cross_v=cache.cross_values[i],
                encoder_mask=enc_attn_mask,
                offset=offset,
                k_buf=cache.self_keys[i],
                v_buf=cache.self_values[i],
            )
        cache.offset = offset + seq_len
        return self.project_logits(self.norm(x))

    def step_static(
        self,
        token_ids: mx.array,
        pos: int | mx.array,
        self_keys: list[mx.array],
        self_values: list[mx.array],
        cross_keys: list[mx.array],
        cross_values: list[mx.array],
        encoder_mask: mx.array | None = None,
    ) -> tuple[mx.array, list[mx.array], list[mx.array]]:
        """Functional static-shape single-token decode step suitable for `mx.compile`.

        For `batch > 1`, assumes equal-length unpadded prompts sharing `pos`.
        """
        capacity = self_keys[0].shape[2]
        pos_0d = mx.array(pos, dtype=mx.int32).reshape(())
        self_mask = mx.arange(capacity, dtype=mx.int32)[None, None, None, :] <= pos_0d
        enc_attn_mask = (
            encoder_mask[:, None, None, :] if encoder_mask is not None else None
        )
        x = self.embed_tokens(token_ids)
        next_keys: list[mx.array] = []
        next_values: list[mx.array] = []
        for i, layer in enumerate(self.layers):
            x, k_i, v_i = layer.step_static(
                x,
                pos=pos_0d,
                k_buf=self_keys[i],
                v_buf=self_values[i],
                self_mask=self_mask,
                cross_k=cross_keys[i],
                cross_v=cross_values[i],
                encoder_mask=enc_attn_mask,
            )
            next_keys.append(k_i)
            next_values.append(v_i)
        logits = self.project_logits(self.norm(x))
        return logits, next_keys, next_values
