"""Pure-MLX BailingMoE-V3 hybrid backbone (KDA + MLA + routed MoE) for Ming-3.0-tts-tiny."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import mlx.core as mx
import mlx.nn as nn

from .config import MingLLMConfig

KDA_L2NORM_EPS = 1e-6
KDA_CHUNK_SIZE = 16
SORTED_EXPERT_MIN_PAIRS = 64
_MLA_CACHE_GROWTH = 256


@partial(mx.compile, shapeless=True)
def _swiglu(gate: mx.array, up: mx.array) -> mx.array:
    return nn.silu(gate) * up


@mx.compile
def _causal_conv_silu(padded: mx.array, weight: mx.array) -> mx.array:
    """Depthwise causal conv1d + SiLU over ``padded [B, K-1+T, C]``, ``weight [C, K, 1]``."""
    kernel = weight.shape[1]
    length = padded.shape[1] - kernel + 1
    taps = weight[:, :, 0].astype(mx.float32)
    out = padded[:, :length, :].astype(mx.float32) * taps[:, 0]
    for tap in range(1, kernel):
        out = out + padded[:, tap : tap + length, :].astype(mx.float32) * taps[:, tap]
    return nn.silu(out).astype(padded.dtype)


@partial(mx.compile, shapeless=True)
def _kda_gated_rms_norm(
    x: mx.array, gate: mx.array, weight: mx.array, eps: float
) -> mx.array:
    """FusedRMSNormGated(activation='sigmoid') matching fla-core in FP32."""
    normed = mx.fast.rms_norm(x.astype(mx.float32), weight.astype(mx.float32), eps)
    return (normed * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)


@partial(mx.compile, shapeless=True)
def _kda_l2norm(x: mx.array) -> mx.array:
    return x * mx.rsqrt(mx.sum(x * x, axis=-1, keepdims=True) + KDA_L2NORM_EPS)


@mx.compile
def _kda_single_step(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
) -> tuple[mx.array, mx.array]:
    """Single-token FP32 KDA recurrence: ``q,k,g [B,1,H,K]``, ``v [B,1,H,V]``, ``beta [B,1,H]``."""
    q_i = q[:, 0]  # [B, H, K] (already scaled by K**-0.5)
    k_i = k[:, 0]
    v_i = v[:, 0]
    g_i = g[:, 0]
    b_i = beta[:, 0]  # [B, H]

    state = state * mx.exp(g_i)[..., None]  # [B, H, K, V]
    kv_mem = mx.sum(k_i[..., None] * state, axis=-2)  # [B, H, V]
    delta = b_i[..., None] * (v_i - kv_mem)  # [B, H, V]
    state = state + k_i[..., :, None] * delta[..., None, :]
    out = mx.sum(q_i[..., None] * state, axis=-2)  # [B, H, V]
    return out[:, None, :, :], state


@mx.compile
def _kda_chunk_step(
    q_c: mx.array,
    k_c: mx.array,
    v_c: mx.array,
    g_c: mx.array,
    beta_c: mx.array,
    state: mx.array,
) -> tuple[mx.array, mx.array]:
    """Overflow-free BT=16 chunked WY KDA forward step in FP32.

    Inputs have shape ``[B, H, BT, D]`` (``beta_c`` is ``[B, H, BT]``) where
    ``BT == KDA_CHUNK_SIZE == 16``. Strict lower-triangular differences are
    masked to ``0.0`` prior to ``exp`` so upper-triangular entries never overflow.
    """
    bt = KDA_CHUNK_SIZE
    g_cum = mx.cumsum(g_c, axis=-2)  # [B, H, BT, K], all <= 0

    idx = mx.arange(bt, dtype=mx.int32)
    strict_lower = idx[:, None] > idx[None, :]  # [BT, BT]
    lower_incl = idx[:, None] >= idx[None, :]  # [BT, BT]

    # Pairwise decay diffs: g_cum[i] - g_cum[j] <= 0 for i >= j.
    diff = g_cum[:, :, :, None, :] - g_cum[:, :, None, :, :]  # [B, H, BT, BT, K]
    safe_strict_diff = mx.where(strict_lower[None, None, :, :, None], diff, 0.0)
    safe_incl_diff = mx.where(lower_incl[None, None, :, :, None], diff, 0.0)

    # Strictly lower-triangular A_kk[i, j] = beta[i] * <k[i] * exp(g[i]-g[j]), k[j]>
    k_decayed = k_c[:, :, :, None, :] * mx.exp(safe_strict_diff)
    a_kk = mx.sum(k_decayed * k_c[:, :, None, :, :], axis=-1) * beta_c[:, :, :, None]
    m_mat = mx.where(strict_lower[None, None, :, :], -a_kk, 0.0)

    # Exact (I - M)^{-1} = (I+M)(I+M^2)(I+M^4)(I+M^8) since M^16 == 0.
    eye = mx.eye(bt, dtype=mx.float32)[None, None, :, :]
    m2 = m_mat @ m_mat
    m4 = m2 @ m2
    m8 = m4 @ m4
    inv = ((eye + m_mat) @ (eye + m2)) @ ((eye + m4) @ (eye + m8))
    a_scaled = inv * beta_c[:, :, None, :]  # column-scale by beta[j]

    exp_g = mx.exp(g_cum)
    w_c = a_scaled @ (exp_g * k_c)  # [B, H, BT, K]
    u_c = a_scaled @ v_c  # [B, H, BT, V]

    # Intra-chunk attention A_qk[i, j] = <q[i] * exp(g[i]-g[j]), k[j]> for i >= j.
    q_decayed = q_c[:, :, :, None, :] * mx.exp(safe_incl_diff)
    a_qk = mx.where(
        lower_incl[None, None, :, :],
        mx.sum(q_decayed * k_c[:, :, None, :, :], axis=-1),
        0.0,
    )

    v_new = u_c - w_c @ state  # [B, H, BT, V]
    out_c = (q_c * exp_g) @ state + a_qk @ v_new  # [B, H, BT, V]

    g_last = g_cum[:, :, -1:, :]  # [B, H, 1, K]
    state = state * mx.exp(g_last.transpose(0, 1, 3, 2))
    k_to_end = (mx.exp(g_last - g_cum) * k_c).transpose(0, 1, 3, 2)  # [B, H, K, BT]
    state = state + k_to_end @ v_new
    return out_c, state


@partial(mx.compile, shapeless=True)
def _weighted_expert_sum(out: mx.array, weights: mx.array, like: mx.array) -> mx.array:
    """``out [rows, k, hidden]`` weighted by FP32 ``weights [rows, k]``."""
    acc = out.astype(mx.float32) * weights[..., None].astype(mx.float32)
    return mx.sum(acc, axis=1).astype(like.dtype)


class BailingMoeV3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((hidden_size,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class MLAKVCache:
    """Append-only KV cache stored head-first ``[B, H, capacity, D]`` for zero-copy SDPA."""

    def __init__(
        self,
        keys: mx.array,
        values: mx.array,
        *,
        max_capacity: int,
        growth_step: int = _MLA_CACHE_GROWTH,
    ):
        self._keys = keys
        self._values = values
        self.offset = 0
        self.max_capacity = max_capacity
        self.growth_step = growth_step

    @property
    def capacity(self) -> int:
        return int(self._keys.shape[2])

    @classmethod
    def allocate(
        cls,
        *,
        batch_size: int,
        capacity: int,
        num_heads: int,
        key_dim: int,
        value_dim: int,
        dtype: mx.Dtype,
        max_capacity: int,
        growth_step: int = _MLA_CACHE_GROWTH,
    ) -> MLAKVCache:
        return cls(
            mx.zeros((batch_size, num_heads, capacity, key_dim), dtype=dtype),
            mx.zeros((batch_size, num_heads, capacity, value_dim), dtype=dtype),
            max_capacity=max_capacity,
            growth_step=growth_step,
        )

    def _grow(self, needed: int) -> None:
        if needed > self.max_capacity:
            raise ValueError(
                f"MLA KV cache overflow: needed {needed} > max_capacity {self.max_capacity}"
            )
        new_cap = min(
            ((needed + self.growth_step - 1) // self.growth_step) * self.growth_step,
            self.max_capacity,
        )
        pad = new_cap - self.capacity
        if pad > 0:
            self._keys = mx.concatenate(
                [
                    self._keys,
                    mx.zeros(
                        (self._keys.shape[0], self._keys.shape[1], pad, self._keys.shape[3]),
                        dtype=self._keys.dtype,
                    ),
                ],
                axis=2,
            )
            self._values = mx.concatenate(
                [
                    self._values,
                    mx.zeros(
                        (
                            self._values.shape[0],
                            self._values.shape[1],
                            pad,
                            self._values.shape[3],
                        ),
                        dtype=self._values.dtype,
                    ),
                ],
                axis=2,
            )

    def append(self, keys: mx.array, values: mx.array) -> None:
        """Append ``keys [B, H, T, D_qk]`` and ``values [B, H, T, D_v]``."""
        seq_len = int(keys.shape[2])
        end = self.offset + seq_len
        if end > self.capacity:
            self._grow(end)
        self._keys[:, :, self.offset : end, :] = keys
        self._values[:, :, self.offset : end, :] = values
        self.offset = end

    def fetch(self) -> tuple[mx.array, mx.array]:
        return self._keys[:, :, : self.offset, :], self._values[:, :, : self.offset, :]

    def select_rows(self, rows: mx.array) -> None:
        """Compact cached keys and values to the surviving active batch rows."""
        self._keys = self._keys[rows]
        self._values = self._values[rows]

    def arrays(self) -> tuple[mx.array, mx.array]:
        return (self._keys, self._values)


@dataclass
class KDAState:
    """Recurrent and short-convolution state of one Kimi-Delta Attention layer."""

    conv_q: mx.array  # [B, K-1, H*D]
    conv_k: mx.array  # [B, K-1, H*D]
    conv_v: mx.array  # [B, K-1, H*D]
    recurrent: mx.array  # [B, H, D, D], FP32
    offset: int = 0

    @classmethod
    def allocate(
        cls, config: MingLLMConfig, *, batch_size: int, dtype: mx.Dtype
    ) -> KDAState:
        proj_dim = config.num_attention_heads * config.head_dim
        hist = config.short_conv_kernel_size - 1
        return cls(
            conv_q=mx.zeros((batch_size, hist, proj_dim), dtype=dtype),
            conv_k=mx.zeros((batch_size, hist, proj_dim), dtype=dtype),
            conv_v=mx.zeros((batch_size, hist, proj_dim), dtype=dtype),
            recurrent=mx.zeros(
                (batch_size, config.num_attention_heads, config.head_dim, config.head_dim),
                dtype=mx.float32,
            ),
            offset=0,
        )

    def select_rows(self, rows: mx.array) -> None:
        """Compact convolution and recurrent states to the surviving active batch rows."""
        self.conv_q = self.conv_q[rows]
        self.conv_k = self.conv_k[rows]
        self.conv_v = self.conv_v[rows]
        self.recurrent = self.recurrent[rows]

    def arrays(self) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        return (self.conv_q, self.conv_k, self.conv_v, self.recurrent)


LayerCache = MLAKVCache | KDAState


def _mla_padded_mask(pads: mx.array, length: int, total_k: int) -> mx.array:
    """Boolean SDPA mask ``[B, 1, length, total_k]`` for left-padded batched rows.

    Valid queries (``q >= pads[b]``) attend causally only to ``pads[b] <= k <= q``.
    Left-pad queries (``q < pads[b]``) attend to their own diagonal slot so softmax
    never sees an all-False row.
    """
    k_pos = mx.arange(total_k, dtype=mx.int32)[None, None, None, :]
    pad_col = pads[:, None, None, None]
    k_valid = k_pos >= pad_col
    if length == 1:
        return k_valid
    start_q = total_k - length
    q_pos = mx.arange(start_q, total_k, dtype=mx.int32)[None, None, :, None]
    causal = k_pos <= q_pos
    is_pad_q = q_pos < pad_col
    return (k_valid & causal) | (is_pad_q & (k_pos == q_pos))


class BailingMoeV3KimiDeltaAttention(nn.Module):
    """Kimi-Delta linear attention with depthwise causal convs and vector forget gate."""

    def __init__(self, config: MingLLMConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.conv_size = config.short_conv_kernel_size
        self.no_kda_lora = config.no_kda_lora
        self.lower_bound = config.kda_lower_bound
        self.scale = self.head_dim**-0.5
        self.rms_norm_eps = config.rms_norm_eps

        proj_dim = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(self.hidden_size, proj_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, proj_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, proj_dim, bias=False)

        self.q_conv1d = nn.Conv1d(
            proj_dim, proj_dim, kernel_size=self.conv_size, groups=proj_dim, bias=False
        )
        self.k_conv1d = nn.Conv1d(
            proj_dim, proj_dim, kernel_size=self.conv_size, groups=proj_dim, bias=False
        )
        self.v_conv1d = nn.Conv1d(
            proj_dim, proj_dim, kernel_size=self.conv_size, groups=proj_dim, bias=False
        )

        # Kept in FP32 matching stable_fp32 checkpoint contract.
        self.A_log = mx.zeros((self.num_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((proj_dim,), dtype=mx.float32)

        if self.no_kda_lora:
            self.f_proj = nn.Linear(self.hidden_size, proj_dim, bias=False)
            self.g_proj = nn.Linear(self.hidden_size, proj_dim, bias=False)
        else:
            self.f_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
            self.f_b_proj = nn.Linear(self.head_dim, proj_dim, bias=False)
            self.g_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
            self.g_b_proj = nn.Linear(self.head_dim, proj_dim, bias=False)

        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        self.o_norm = BailingMoeV3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.o_proj = nn.Linear(proj_dim, self.hidden_size, bias=False)

    def _run_conv(
        self, proj: mx.array, conv_weight: mx.array, prev: mx.array
    ) -> tuple[mx.array, mx.array]:
        padded = mx.concatenate([prev.astype(proj.dtype), proj], axis=1)
        next_state = padded[:, -(self.conv_size - 1) :, :] if self.conv_size > 1 else prev
        return _causal_conv_silu(padded, conv_weight), next_state

    def _compute_log_decay(self, raw_f: mx.array) -> mx.array:
        # raw_f: [B, T, H, K] -> FP32 log-decay g <= 0
        f_f32 = raw_f.astype(mx.float32) + self.dt_bias.astype(mx.float32).reshape(
            1, 1, self.num_heads, self.head_dim
        )
        a_exp = mx.exp(self.A_log.astype(mx.float32)).reshape(1, 1, self.num_heads, 1)
        if self.lower_bound is not None:
            return float(self.lower_bound) * mx.sigmoid(a_exp * f_f32)
        return -a_exp * nn.softplus(f_f32)

    def _kda_forward(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        g: mx.array,
        beta: mx.array,
        state: mx.array,
    ) -> tuple[mx.array, mx.array]:
        batch, length, heads, dim = q.shape
        if length == 1:
            return _kda_single_step(q, k, v, g, beta, state)

        bt = KDA_CHUNK_SIZE
        pad = (-length) % bt
        if pad:
            # Zero padding sets g=0 -> exp(0)=1 and beta=0, preserving state exactly.
            q = mx.pad(q, [(0, 0), (0, pad), (0, 0), (0, 0)])
            k = mx.pad(k, [(0, 0), (0, pad), (0, 0), (0, 0)])
            v = mx.pad(v, [(0, 0), (0, pad), (0, 0), (0, 0)])
            g = mx.pad(g, [(0, 0), (0, pad), (0, 0), (0, 0)])
            beta = mx.pad(beta, [(0, 0), (0, pad), (0, 0)])

        num_chunks = (length + pad) // bt
        q_h = q.transpose(0, 2, 1, 3).reshape(batch, heads, num_chunks, bt, dim)
        k_h = k.transpose(0, 2, 1, 3).reshape(batch, heads, num_chunks, bt, dim)
        v_h = v.transpose(0, 2, 1, 3).reshape(batch, heads, num_chunks, bt, dim)
        g_h = g.transpose(0, 2, 1, 3).reshape(batch, heads, num_chunks, bt, dim)
        beta_h = beta.transpose(0, 2, 1).reshape(batch, heads, num_chunks, bt)

        outputs: list[mx.array] = []
        for idx in range(num_chunks):
            out_c, state = _kda_chunk_step(
                q_h[:, :, idx],
                k_h[:, :, idx],
                v_h[:, :, idx],
                g_h[:, :, idx],
                beta_h[:, :, idx],
                state,
            )
            outputs.append(out_c)
        out = mx.concatenate(outputs, axis=2).transpose(0, 2, 1, 3)  # [B, T+pad, H, V]
        return out[:, :length, :, :], state

    def __call__(
        self,
        x: mx.array,
        cache: KDAState,
        *,
        valid_mask: mx.array | None = None,
    ) -> mx.array:
        batch, length, _ = x.shape
        q_in = self.q_proj(x)
        k_in = self.k_proj(x)
        v_in = self.v_proj(x)
        if valid_mask is not None:
            # Left-pad tokens stay exact zeros so the first valid token sees the
            # same zero convolution history as an unpadded B=1 sequence.
            vm3 = valid_mask[:, :, None]
            zero_x = mx.array(0, dtype=q_in.dtype)
            q_in = mx.where(vm3, q_in, zero_x)
            k_in = mx.where(vm3, k_in, zero_x)
            v_in = mx.where(vm3, v_in, zero_x)
        q, cache.conv_q = self._run_conv(q_in, self.q_conv1d.weight, cache.conv_q)
        k, cache.conv_k = self._run_conv(k_in, self.k_conv1d.weight, cache.conv_k)
        v, cache.conv_v = self._run_conv(v_in, self.v_conv1d.weight, cache.conv_v)

        raw_f = self.f_proj(x) if self.no_kda_lora else self.f_b_proj(self.f_a_proj(x))
        beta = mx.sigmoid(self.b_proj(x).astype(mx.float32))

        q = _kda_l2norm(q.reshape(batch, length, self.num_heads, self.head_dim).astype(mx.float32)) * self.scale
        k = _kda_l2norm(k.reshape(batch, length, self.num_heads, self.head_dim).astype(mx.float32))
        v = v.reshape(batch, length, self.num_heads, self.head_dim).astype(mx.float32)
        g = self._compute_log_decay(raw_f.reshape(batch, length, self.num_heads, self.head_dim))
        if valid_mask is not None:
            # Zero beta and g on left-pad slots (exp(0)=1, delta=0) keeps state exact.
            beta = mx.where(valid_mask[:, :, None], beta, mx.array(0.0, dtype=mx.float32))
            g = mx.where(valid_mask[:, :, None, None], g, mx.array(0.0, dtype=mx.float32))

        out, cache.recurrent = self._kda_forward(q, k, v, g, beta, cache.recurrent)
        cache.offset += length

        out_gate = self.g_proj(x) if self.no_kda_lora else self.g_b_proj(self.g_a_proj(x))
        out_gate = out_gate.reshape(batch, length, self.num_heads, self.head_dim)
        out = _kda_gated_rms_norm(out.astype(x.dtype), out_gate, self.o_norm.weight, self.rms_norm_eps)
        return self.o_proj(out.reshape(batch, length, self.num_heads * self.head_dim))


class BailingMoeV3MultiLatentAttention(nn.Module):
    """Multi-head Latent Attention with interleaved RoPE and gated output projection."""

    def __init__(self, config: MingLLMConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.v_head_dim = config.v_head_dim
        self.rope_theta = config.rope_theta
        self.rope_interleave = config.rope_interleave
        self.gate_granularity = config.gated_attention_proj_granularity_type
        self.scale = self.qk_head_dim**-0.5

        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(
                config.hidden_size, self.num_heads * self.qk_head_dim, bias=False
            )
        else:
            self.q_a_proj = nn.Linear(
                config.hidden_size, self.q_lora_rank, bias=config.use_qkv_bias
            )
            self.q_a_layernorm = BailingMoeV3RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = nn.Linear(
                self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False
            )

        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=config.use_qkv_bias,
        )
        self.kv_a_layernorm = BailingMoeV3RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )

        if self.gate_granularity is None:
            self.g_proj = None
        elif self.gate_granularity == "head_wise":
            self.g_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        elif self.gate_granularity == "element_wise":
            self.g_proj = nn.Linear(
                config.hidden_size, self.num_heads * self.v_head_dim, bias=False
            )
        else:
            raise ValueError(f"unsupported MLA gate granularity {self.gate_granularity!r}")

        self.dense = nn.Linear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=config.use_qkv_bias,
        )

    def __call__(
        self,
        x: mx.array,
        cache: MLAKVCache,
        *,
        pads: mx.array | None = None,
    ) -> mx.array:
        batch, length, _ = x.shape
        offset: int | mx.array = cache.offset if pads is None else cache.offset - pads

        if self.q_lora_rank is None:
            q_states = self.q_proj(x)
        else:
            q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        q_states = q_states.reshape(batch, length, self.num_heads, self.qk_head_dim).transpose(
            0, 2, 1, 3
        )
        q_pass, q_rot = mx.split(q_states, [self.qk_nope_head_dim], axis=-1)

        compressed = self.kv_a_proj_with_mqa(x)
        k_latent, k_rot = mx.split(compressed, [self.kv_lora_rank], axis=-1)
        kv_expanded = self.kv_b_proj(self.kv_a_layernorm(k_latent)).reshape(
            batch, length, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        ).transpose(0, 2, 1, 3)
        k_pass, value_states = mx.split(kv_expanded, [self.qk_nope_head_dim], axis=-1)

        k_rot = k_rot.reshape(batch, 1, length, self.qk_rope_head_dim)
        # Traditional RoPE pairs (2m, 2m+1); identical dot product to upstream
        # apply_rotary_pos_emb_interleave which applies the same permutation to Q and K.
        q_rot = mx.fast.rope(
            q_rot,
            self.qk_rope_head_dim,
            traditional=self.rope_interleave,
            base=self.rope_theta,
            scale=1.0,
            offset=offset,
        )
        k_rot = mx.fast.rope(
            k_rot,
            self.qk_rope_head_dim,
            traditional=self.rope_interleave,
            base=self.rope_theta,
            scale=1.0,
            offset=offset,
        )
        k_rot = mx.broadcast_to(k_rot, (*k_pass.shape[:-1], self.qk_rope_head_dim))

        query_states = mx.concatenate([q_pass, q_rot], axis=-1)
        key_states = mx.concatenate([k_pass, k_rot], axis=-1)

        cache.append(key_states, value_states)
        all_keys, all_values = cache.fetch()

        mask: str | mx.array | None
        if pads is not None:
            mask = _mla_padded_mask(pads, length, cache.offset)
        else:
            mask = "causal" if length > 1 else None

        attended = mx.fast.scaled_dot_product_attention(
            query_states,
            all_keys,
            all_values,
            scale=self.scale,
            mask=mask,
        )
        attended = attended.transpose(0, 2, 1, 3)  # [B, T, H, D_v]

        if self.g_proj is not None:
            gate = mx.sigmoid(self.g_proj(x).astype(mx.float32)).astype(x.dtype)
            if self.gate_granularity == "head_wise":
                attended = attended * gate[:, :, :, None]
            else:
                attended = attended * gate.reshape(batch, length, self.num_heads, self.v_head_dim)

        return self.dense(attended.reshape(batch, length, self.num_heads * self.v_head_dim))


class BailingMoeV3MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(_swiglu(self.gate_proj(x), self.up_proj(x)))


class BailingMoeV3Gate(nn.Module):
    """FP32 sigmoid group-limited top-k router with FP32 expert_bias."""

    def __init__(self, config: MingLLMConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.group_size = self.num_experts // self.n_group
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        self.weight = mx.zeros((self.num_experts, config.hidden_size))
        self.expert_bias = mx.zeros((self.num_experts,), dtype=mx.float32)

    def __call__(self, flat_hidden: mx.array) -> tuple[mx.array, mx.array]:
        """Return ``(topk_indices [N, K], topk_weights [N, K] FP32)``."""
        num_tokens = int(flat_hidden.shape[0])
        logits = flat_hidden.astype(mx.float32) @ self.weight.astype(mx.float32).T
        scores = mx.sigmoid(logits)
        biased = scores + self.expert_bias.astype(mx.float32)

        # Group score = sum of top-2 biased scores inside each group (matches upstream).
        grouped = biased.reshape(num_tokens, self.n_group, self.group_size)
        if self.group_size <= 2:
            group_scores = mx.sum(grouped, axis=-1)
        else:
            top2_neg = mx.partition(-grouped, kth=1, axis=-1)[..., :2]
            group_scores = -mx.sum(top2_neg, axis=-1)

        if self.topk_group < self.n_group:
            group_ids = mx.argpartition(-group_scores, kth=self.topk_group - 1, axis=-1)[
                :, : self.topk_group
            ]
            group_range = mx.arange(self.n_group, dtype=group_ids.dtype)[None, None, :]
            group_mask = mx.any(group_range == group_ids[:, :, None], axis=1)
            score_mask = mx.repeat(group_mask, self.group_size, axis=-1)
            masked = mx.where(score_mask, biased, mx.array(float("-inf"), dtype=mx.float32))
        else:
            masked = biased

        topk_idx = mx.argpartition(-masked, kth=self.top_k - 1, axis=-1)[:, : self.top_k]
        selected = mx.take_along_axis(scores, topk_idx, axis=-1)
        if self.top_k > 1:
            weights = selected / (mx.sum(selected, axis=-1, keepdims=True) + 1e-20)
        else:
            weights = selected
        weights = weights * self.routed_scaling_factor
        return topk_idx.astype(mx.uint32), weights


class SwitchLinear(nn.Module):
    """Stacked BF16 routed expert projection: ``weight [num_experts, out_dim, in_dim]``."""

    def __init__(self, num_experts: int, input_dims: int, output_dims: int):
        super().__init__()
        self.weight = mx.zeros((num_experts, output_dims, input_dims), dtype=mx.bfloat16)

    def __call__(
        self, x: mx.array, indices: mx.array, *, sorted_indices: bool
    ) -> mx.array:
        return mx.gather_mm(
            x,
            self.weight.swapaxes(-1, -2),
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )


class RoutedExperts(nn.Module):
    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = SwitchLinear(num_experts, hidden_size, intermediate_size)
        self.up_proj = SwitchLinear(num_experts, hidden_size, intermediate_size)
        self.down_proj = SwitchLinear(num_experts, intermediate_size, hidden_size)

    def __call__(self, x: mx.array, ids: mx.array, weights: mx.array) -> mx.array:
        rows, top_k = ids.shape
        expanded = x[:, None, None, :]  # [rows, 1, 1, hidden]
        sort = ids.size >= SORTED_EXPERT_MIN_PAIRS
        if sort:
            flat_ids = ids.flatten()
            order = mx.argsort(flat_ids)
            expanded = expanded.flatten(0, -3)[order // top_k]
            ids = flat_ids[order]
        gate = self.gate_proj(expanded, ids, sorted_indices=sort)
        up = self.up_proj(expanded, ids, sorted_indices=sort)
        out = self.down_proj(_swiglu(gate, up), ids, sorted_indices=sort)
        if sort:
            out = out[mx.argsort(order)].reshape(rows, top_k, 1, -1)
        return _weighted_expert_sum(out.squeeze(-2), weights, x)


class BailingMoeV3SparseMoeBlock(nn.Module):
    def __init__(self, config: MingLLMConfig):
        super().__init__()
        self.gate = BailingMoeV3Gate(config)
        self.experts = RoutedExperts(
            config.num_experts, config.hidden_size, config.moe_intermediate_size
        )
        shared_dim = config.moe_shared_expert_intermediate_size * config.num_shared_experts
        self.shared_experts = (
            BailingMoeV3MLP(config.hidden_size, shared_dim)
            if config.num_shared_experts > 0
            else None
        )

    def __call__(self, x: mx.array) -> mx.array:
        flat = x.reshape(-1, x.shape[-1])
        ids, weights = self.gate(flat)
        out = self.experts(flat, ids, weights).reshape(x.shape)
        if self.shared_experts is not None:
            out = out + self.shared_experts(x)
        return out


class BailingMoeV3DecoderLayer(nn.Module):
    def __init__(self, config: MingLLMConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_linear = config.attention_layer_type(layer_idx) == "linear_attention"
        if self.is_linear:
            self.attention: BailingMoeV3KimiDeltaAttention | BailingMoeV3MultiLatentAttention = (
                BailingMoeV3KimiDeltaAttention(config, layer_idx)
            )
        else:
            self.attention = BailingMoeV3MultiLatentAttention(config, layer_idx)
        self.mlp: BailingMoeV3SparseMoeBlock | BailingMoeV3MLP = (
            BailingMoeV3SparseMoeBlock(config)
            if config.is_moe_layer(layer_idx)
            else BailingMoeV3MLP(config.hidden_size, config.intermediate_size)
        )
        self.input_layernorm = BailingMoeV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = BailingMoeV3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def __call__(
        self,
        x: mx.array,
        cache: LayerCache,
        *,
        pads: mx.array | None = None,
        valid_mask: mx.array | None = None,
    ) -> mx.array:
        normed = self.input_layernorm(x)
        if self.is_linear:
            attn_out = self.attention(normed, cache, valid_mask=valid_mask)  # type: ignore[call-arg,arg-type]
        else:
            attn_out = self.attention(normed, cache, pads=pads)  # type: ignore[call-arg,arg-type]
        x = x + attn_out
        return x + self.mlp(self.post_attention_layernorm(x))


class BailingMoeV3Model(nn.Module):
    """24-layer hybrid KDA + MLA + MoE backbone producing final-norm hidden states."""

    def __init__(self, config: MingLLMConfig):
        super().__init__()
        self.config = config
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            BailingMoeV3DecoderLayer(config, idx) for idx in range(config.num_hidden_layers)
        ]
        self.norm = BailingMoeV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def make_cache(
        self,
        *,
        batch_size: int = 1,
        initial_capacity: int = _MLA_CACHE_GROWTH,
        max_capacity: int | None = None,
        dtype: mx.Dtype | None = None,
    ) -> list[LayerCache]:
        if dtype is None:
            dtype = self.word_embeddings.weight.dtype
        max_cap = (
            self.config.max_position_embeddings
            if max_capacity is None
            else max(self.config.max_position_embeddings, int(max_capacity))
        )
        cap = min(max(1, initial_capacity), max_cap)
        caches: list[LayerCache] = []
        for layer in self.layers:
            if layer.is_linear:
                caches.append(KDAState.allocate(self.config, batch_size=batch_size, dtype=dtype))
            else:
                caches.append(
                    MLAKVCache.allocate(
                        batch_size=batch_size,
                        capacity=cap,
                        num_heads=self.config.num_attention_heads,
                        key_dim=self.config.qk_head_dim,
                        value_dim=self.config.v_head_dim,
                        dtype=dtype,
                        max_capacity=max_cap,
                    )
                )
        return caches

    def __call__(
        self,
        *,
        input_ids: mx.array | None = None,
        inputs_embeds: mx.array | None = None,
        cache: list[LayerCache] | None = None,
        pads: mx.array | None = None,
    ) -> tuple[mx.array, list[LayerCache]]:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids or inputs_embeds")
        hidden = self.word_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden.ndim != 3:
            raise ValueError(f"backbone expects [batch, seq, hidden], got {hidden.shape}")
        if cache is None:
            cache = self.make_cache(
                batch_size=int(hidden.shape[0]),
                initial_capacity=int(hidden.shape[1]) + _MLA_CACHE_GROWTH,
                dtype=hidden.dtype,
            )
        if len(cache) != len(self.layers):
            raise ValueError(f"cache length {len(cache)} != {len(self.layers)} layers")

        valid_mask: mx.array | None = None
        if pads is not None:
            if pads.ndim != 1 or int(pads.shape[0]) != int(hidden.shape[0]):
                raise ValueError(
                    f"pads must have shape ({int(hidden.shape[0])},), got {pads.shape}"
                )
            length = int(hidden.shape[1])
            if length > 1:
                start_pos = cache[0].offset
                pos = mx.arange(start_pos, start_pos + length, dtype=mx.int32)
                valid_mask = pos[None, :] >= pads[:, None]

        for layer, layer_cache in zip(self.layers, cache, strict=True):
            hidden = layer(hidden, layer_cache, pads=pads, valid_mask=valid_mask)
        return self.norm(hidden), cache


__all__ = [
    "BailingMoeV3DecoderLayer",
    "BailingMoeV3Gate",
    "BailingMoeV3KimiDeltaAttention",
    "BailingMoeV3MLP",
    "BailingMoeV3Model",
    "BailingMoeV3MultiLatentAttention",
    "BailingMoeV3RMSNorm",
    "BailingMoeV3SparseMoeBlock",
    "KDAState",
    "LayerCache",
    "MLAKVCache",
    "RoutedExperts",
    "SwitchLinear",
]
