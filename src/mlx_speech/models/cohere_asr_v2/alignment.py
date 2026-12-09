"""Alignment head (pure MLX) and CTC + boundary forced alignment (pure NumPy)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import CohereAsrV2Config
from .tokenizer import NO_SPACE_LANGS, CohereAsrV2Tokenizer, is_chinese_or_japanese_script


@dataclass(frozen=True)
class AlignedWord:
    text: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class AlignmentResult:
    text: str
    words: list[AlignedWord]
    unaligned_words: list[dict[str, object]]
    alignment_error: str | None = None


@dataclass(frozen=True)
class CohereAsrV2AlignmentLogits:
    word_timestamp_logits: mx.array | None = None  # (B, T_enc, 14965)
    word_boundary_logits: mx.array | None = None   # (B, T_mel, 2)


# ---------------------------------------------------------------------------
# Pure MLX alignment head modules (run in FP32 matching upstream)
# ---------------------------------------------------------------------------

class CohereAsrV2MaskedGroupNorm1(nn.Module):
    """GroupNorm(num_groups=1) over (T, C) respecting valid-frame padding mask."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.weight = mx.ones((num_channels,))
        self.bias = mx.zeros((num_channels,))

    def __call__(
        self, x: mx.array, padding_mask: mx.array | None = None
    ) -> mx.array:
        """Normalize channels-last `x` of shape `(B, T, C)`."""
        x_f32 = x.astype(mx.float32)
        if padding_mask is None:
            mean = x_f32.mean(axis=(1, 2), keepdims=True)
            diff = x_f32 - mean
            var = (diff * diff).mean(axis=(1, 2), keepdims=True)
            normed = diff * mx.rsqrt(var + self.eps)
            out = normed * self.weight.astype(mx.float32) + self.bias.astype(mx.float32)
            return out.astype(x.dtype)

        mask_f = padding_mask[:, :, None].astype(mx.float32)  # (B, T, 1)
        denom = mx.maximum(mask_f.sum(axis=(1, 2), keepdims=True) * self.num_channels, 1.0)
        mean = (x_f32 * mask_f).sum(axis=(1, 2), keepdims=True) / denom
        diff = (x_f32 - mean) * mask_f
        var = (diff * diff).sum(axis=(1, 2), keepdims=True) / denom
        normed = diff * mx.rsqrt(var + self.eps)
        out = (normed * self.weight.astype(mx.float32) + self.bias.astype(mx.float32)) * mask_f
        return out.astype(x.dtype)


class CohereAsrV2WordBoundaryBlock(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.norm = CohereAsrV2MaskedGroupNorm1(hidden_size, eps=1e-5)
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            padding=dilation * (kernel_size // 2),
            dilation=dilation,
            bias=True,
        )
        self.pw = nn.Linear(hidden_size, hidden_size, bias=True)

    def __call__(
        self, x: mx.array, padding_mask: mx.array | None = None
    ) -> mx.array:
        residual = x
        h = self.norm(x, padding_mask=padding_mask)
        h = self.conv(h)
        h = nn.gelu(h)
        h = self.pw(h)
        return residual + h


class CohereAsrV2AlignmentHead(nn.Module):
    """Dual alignment heads on the encoder: 80 ms CTC head + 10 ms boundary head."""

    def __init__(self, config: CohereAsrV2Config) -> None:
        super().__init__()
        ah = config.alignment_head
        enc = config.encoder
        self.word_timestamp_layer = ah.word_timestamp_layer
        self.word_boundary_layer = ah.word_boundary_layer
        self.subsampling_factor = enc.subsampling_factor

        # 80 ms CTC head (1x1 Conv1d represented as Linear)
        self.ctc_head = nn.Linear(enc.hidden_size, ah.vocab_size, bias=True)

        # 10 ms boundary projector
        self.enc_proj = nn.Linear(enc.hidden_size, ah.hidden_size, bias=True)
        self.subframe_embeddings = mx.zeros((enc.subsampling_factor, ah.hidden_size))
        self.mel_proj = nn.Conv1d(
            enc.num_mel_bins, ah.hidden_size, kernel_size=5, padding=2, bias=True
        )

        # 4 dilated residual blocks + 2-class (start, end) classifier
        self.blocks = [
            CohereAsrV2WordBoundaryBlock(ah.hidden_size, ah.kernel_size, dilation)
            for dilation in ah.word_boundary_dilations
        ]
        self.classifier = nn.Linear(ah.hidden_size, 2, bias=True)

    def get_word_timestamp_logits(self, timestamp_hidden: mx.array) -> mx.array:
        dtype = self.ctc_head.weight.dtype
        return self.ctc_head(timestamp_hidden.astype(dtype))

    def get_word_boundary_logits(
        self,
        boundary_hidden: mx.array,
        input_features: mx.array,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        dtype = self.classifier.weight.dtype
        num_mel_frames = input_features.shape[1]

        proj = self.enc_proj(boundary_hidden.astype(dtype))
        # Broadcast (B, T_enc, 1, C) + (8, C) -> (B, T_enc * 8, C)
        proj = proj[:, :, None, :] + self.subframe_embeddings.astype(dtype)[None, None, :, :]
        proj = proj.reshape(proj.shape[0], -1, proj.shape[-1])
        if proj.shape[1] < num_mel_frames:
            pad_len = num_mel_frames - proj.shape[1]
            proj = mx.pad(proj, [(0, 0), (0, pad_len), (0, 0)])
        proj = proj[:, :num_mel_frames, :]

        h = proj + self.mel_proj(input_features.astype(dtype))
        for block in self.blocks:
            h = block(h, padding_mask=attention_mask)
        logits = self.classifier(h)
        if attention_mask is not None:
            logits = logits * attention_mask[:, :, None].astype(logits.dtype)
        return logits

    def __call__(
        self,
        captured_hidden: dict[int, mx.array],
        input_features: mx.array,
        attention_mask: mx.array | None = None,
        *,
        include_boundary: bool = True,
    ) -> CohereAsrV2AlignmentLogits:
        ts_logits = self.get_word_timestamp_logits(captured_hidden[self.word_timestamp_layer])
        if not include_boundary:
            return CohereAsrV2AlignmentLogits(
                word_timestamp_logits=ts_logits, word_boundary_logits=None
            )
        wb_logits = self.get_word_boundary_logits(
            captured_hidden[self.word_boundary_layer],
            input_features,
            attention_mask,
        )
        return CohereAsrV2AlignmentLogits(
            word_timestamp_logits=ts_logits, word_boundary_logits=wb_logits
        )


# ---------------------------------------------------------------------------
# Pure-NumPy Viterbi CTC forced alignment (replaces torchaudio.functional.forced_align)
# ---------------------------------------------------------------------------

def _to_numpy(arr: np.ndarray | mx.array, *, dtype: np.dtype | type) -> np.ndarray:
    """Convert NumPy or MLX array (including bfloat16) safely to NumPy."""
    if isinstance(arr, mx.array):
        if arr.dtype == mx.bfloat16:
            arr = arr.astype(mx.float32)
        mx.eval(arr)
    return np.asarray(arr, dtype=dtype)


def _log_softmax_np(logits: np.ndarray | mx.array) -> np.ndarray:
    x = _to_numpy(logits, dtype=np.float64)
    x_max = np.max(x, axis=-1, keepdims=True)
    shifted = x - x_max
    log_sum = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return (shifted - log_sum).astype(np.float32)


def _log_sigmoid_np(logits: np.ndarray | mx.array) -> np.ndarray:
    x = _to_numpy(logits, dtype=np.float64)
    # Numerically stable log(sigmoid(x)) = -logaddexp(0, -x)
    return -np.logaddexp(0.0, -x)


def ctc_forced_align(
    log_probs: np.ndarray,
    targets: list[int],
    blank: int,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Viterbi CTC forced alignment in pure NumPy.

    Args:
        log_probs: `(T, V)` float32/float64 log-probabilities per frame.
        targets: sequence of `L` non-blank target label IDs.
        blank: blank label ID.

    Returns:
        frame_labels: `(T,)` int64 label assigned to each frame (target or blank).
        spans: list of `L` `(start_frame, end_frame)` half-open intervals, one per target.
    """
    num_frames = int(log_probs.shape[0])
    num_targets = len(targets)
    if num_targets == 0:
        return np.full((num_frames,), blank, dtype=np.int64), []

    targets_arr = np.asarray(targets, dtype=np.int64)
    repeats = int(np.sum(targets_arr[:-1] == targets_arr[1:])) if num_targets > 1 else 0
    if num_frames < num_targets + repeats:
        raise ValueError(
            f"Too few frames ({num_frames}) for {num_targets} targets with {repeats} repeats."
        )

    num_states = 2 * num_targets + 1
    state_tokens = np.full((num_states,), blank, dtype=np.int64)
    state_tokens[1::2] = targets_arr

    # can_skip[s] is True when s is odd, s >= 3, and targets[(s-1)//2] != targets[(s-3)//2]
    can_skip = np.zeros((num_states,), dtype=bool)
    if num_targets > 1:
        can_skip[3::2] = targets_arr[1:] != targets_arr[:-1]

    # Pre-slice emission matrix to (T, S) once for fast contiguous inner loop
    emissions = log_probs[:, state_tokens].astype(np.float64, copy=False)

    prev = np.full((num_states,), -np.inf, dtype=np.float64)
    prev[0] = emissions[0, 0]
    prev[1] = emissions[0, 1]

    # backpointers[t, s] stores predecessor delta in {0, 1, 2} (meaning s - delta)
    backpointers = np.zeros((num_frames, num_states), dtype=np.uint8)

    for t in range(1, num_frames):
        # Stay at s (delta=0)
        best = prev.copy()
        bp = np.zeros((num_states,), dtype=np.uint8)

        # Advance from s - 1 (delta=1)
        from_m1 = prev[:-1]
        better_m1 = from_m1 > best[1:]
        best[1:] = np.where(better_m1, from_m1, best[1:])
        bp[1:] = np.where(better_m1, 1, bp[1:])

        # Skip blank from s - 2 (delta=2) where allowed
        if num_states > 2:
            from_m2 = prev[:-2]
            better_m2 = can_skip[2:] & (from_m2 > best[2:])
            best[2:] = np.where(better_m2, from_m2, best[2:])
            bp[2:] = np.where(better_m2, 2, bp[2:])

        prev = best + emissions[t]
        backpointers[t] = bp

    # Terminate in either last target (2L - 1) or final blank (2L)
    best_terminal = max(prev[num_states - 1], prev[num_states - 2])
    if not np.isfinite(best_terminal):
        raise ValueError("No valid CTC alignment path: all terminal scores are non-finite.")
    state = num_states - 1 if prev[num_states - 1] >= prev[num_states - 2] else num_states - 2
    state_path = np.empty((num_frames,), dtype=np.int64)
    state_path[num_frames - 1] = state
    for t in range(num_frames - 1, 0, -1):
        state -= int(backpointers[t, state])
        state_path[t - 1] = state

    frame_labels = state_tokens[state_path]

    # Extract exact half-open [start, end) span for each odd state 2*i + 1
    starts = np.full((num_targets,), -1, dtype=np.int64)
    ends = np.full((num_targets,), -1, dtype=np.int64)
    for t in range(num_frames):
        s = int(state_path[t])
        if s & 1:
            idx = s >> 1
            if starts[idx] == -1:
                starts[idx] = t
            ends[idx] = t + 1

    spans = [(int(starts[i]), int(ends[i])) for i in range(num_targets)]
    return frame_labels, spans


def _merge_frame_labels_to_spans(
    frame_labels: np.ndarray, blank: int
) -> list[tuple[int, int]]:
    """Collapse consecutive identical non-blank frame labels into (start, end) spans."""
    spans: list[tuple[int, int]] = []
    n = len(frame_labels)
    i = 0
    while i < n:
        lbl = int(frame_labels[i])
        if lbl == blank:
            i += 1
            continue
        j = i + 1
        while j < n and int(frame_labels[j]) == lbl:
            j += 1
        spans.append((i, j))
        i = j
    return spans


def place_word_boundaries(
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    anchors: list[tuple[float, float]],
    *,
    window: float = 48.0,
    penalty: float = 0.05,
    min_duration: int = 6,
) -> list[tuple[int, int]] | None:
    """Dynamic program refining word start/end frames from 80 ms anchors to 10 ms frames."""
    if not anchors:
        return []
    num_positions = len(start_scores)
    unreachable = -1e18
    previous_start = 0
    previous_values: np.ndarray | None = None
    previous_best: np.ndarray | None = None
    previous_best_index: np.ndarray | None = None
    backpointers: list[tuple[int, np.ndarray] | None] = []

    for boundary in range(2 * len(anchors)):
        anchor = anchors[boundary // 2][boundary % 2]
        low = int(max(0, math.floor(anchor - window)))
        high = int(min(num_positions - 1, math.ceil(anchor + window)))
        if low > high:
            return None
        positions = np.arange(low, high + 1)
        base_scores = start_scores if boundary % 2 == 0 else end_scores
        scores = base_scores[low : high + 1] - penalty * np.abs(positions - anchor)

        if previous_values is None:
            values = scores
            backpointers.append(None)
        else:
            gap = min_duration if boundary % 2 == 1 else 0
            latest = (
                np.minimum(positions - gap, previous_start + len(previous_values) - 1)
                - previous_start
            )
            reachable = latest >= 0
            latest_clipped = np.clip(latest, 0, None)
            assert previous_best is not None and previous_best_index is not None
            best = np.where(reachable, previous_best[latest_clipped], unreachable)
            values = np.where(best > unreachable / 2, scores + best, unreachable)
            backpointers.append(
                (previous_start, np.where(reachable, previous_best_index[latest_clipped], 0))
            )

        if float(values.max()) < unreachable / 2:
            return None
        previous_start, previous_values = low, values
        previous_best = np.maximum.accumulate(values)
        indices = np.arange(len(values))
        previous_best_index = np.maximum.accumulate(np.where(values >= previous_best, indices, 0))

    assert previous_values is not None
    position = previous_start + int(np.argmax(previous_values))
    path = [position]
    window_start = previous_start
    for boundary in range(2 * len(anchors) - 1, 0, -1):
        bp = backpointers[boundary]
        assert bp is not None
        start, index_arr = bp
        position = start + int(index_arr[position - window_start])
        window_start = start
        path.append(position)
    path.reverse()
    return [(path[2 * w], path[2 * w + 1]) for w in range(len(anchors))]


def _unaligned_words(
    words: list[tuple[str, list[int]]], first: int = 0
) -> list[dict[str, object]]:
    timeable = [w for w, lbls in words if lbls]
    return [{"text": w, "index": idx} for idx, w in enumerate(timeable) if idx >= first]


def align_chunk_timestamps(
    text: str,
    word_timestamp_logits: np.ndarray | mx.array,
    word_boundary_logits: np.ndarray | mx.array | None,
    valid_mel_frames: int,
    *,
    tokenizer: CohereAsrV2Tokenizer,
    language: str | None = None,
    subsampling_factor: int = 8,
    hop_duration_s: float = 0.01,
    word_boundary_window_frames: int = 48,
    word_boundary_penalty: float = 0.05,
    word_boundary_min_duration_frames: int = 6,
) -> AlignmentResult:
    """Align a single chunk's text against its alignment logits.

    When `word_timestamp_logits` is an `mx.array`, computes `logsumexp` on GPU and
    transfers only the unique target classes + blank to CPU (cutting transfer and
    softmax cost ~6x vs full-vocab CPU softmax).
    """
    if tokenizer.alignment_blank_id is None:
        raise RuntimeError("alignment_tokenizer is required for timestamp alignment")
    blank_id = tokenizer.alignment_blank_id
    num_enc_frames = -(-valid_mel_frames // subsampling_factor)
    words, labels, repeats = tokenizer.map_to_ctc_labels(text, language=language)
    if not labels:
        return AlignmentResult(text=text.strip(), words=[], unaligned_words=[], alignment_error=None)

    split = next((p for p in (1, 2) if num_enc_frames * p >= len(labels) + repeats), None)
    if split is None:
        err = (
            f"{num_enc_frames} frames are too few for {len(labels)} CTC labels with "
            f"{repeats} adjacent repeats, even with each frame split in two."
        )
        return AlignmentResult(
            text=text.strip(),
            words=[],
            unaligned_words=_unaligned_words(words),
            alignment_error=err,
        )

    if isinstance(word_timestamp_logits, mx.array):
        # Compute logsumexp on GPU and pull only the active target classes + blank
        classes, inverse = np.unique(
            np.asarray(labels + [blank_id], dtype=np.int64), return_inverse=True
        )
        local_blank = int(np.where(classes == blank_id)[0][0])
        local_targets = inverse[:-1].tolist()

        ts_valid = word_timestamp_logits[:num_enc_frames].astype(mx.float32)
        lse = mx.logsumexp(ts_valid, axis=-1, keepdims=True)
        classes_mx = mx.array(classes, dtype=mx.int32)
        sub_lp_mx = ts_valid[:, classes_mx] - lse

        if isinstance(word_boundary_logits, mx.array):
            wb_scores_mx = -mx.logaddexp(
                0.0, -word_boundary_logits[:valid_mel_frames].astype(mx.float32)
            )
            mx.eval(sub_lp_mx, wb_scores_mx)
            wb_log_sigmoid: np.ndarray | None = np.asarray(wb_scores_mx, dtype=np.float64)
        else:
            mx.eval(sub_lp_mx)
            wb_log_sigmoid = (
                _log_sigmoid_np(word_boundary_logits[:valid_mel_frames])
                if word_boundary_logits is not None
                else None
            )

        log_probs = np.asarray(sub_lp_mx, dtype=np.float32)
        if split > 1:
            log_probs = np.repeat(log_probs, split, axis=0)
        _, raw_spans = ctc_forced_align(log_probs, local_targets, blank=local_blank)
        step = subsampling_factor // split
        label_spans = [(s * step, e * step) for s, e in raw_spans]
        return _time_words_from_label_spans(
            text=text.strip(),
            words=words,
            label_spans=label_spans,
            word_boundary_log_sigmoid=wb_log_sigmoid,
            total_mel_frames=valid_mel_frames,
            hop_duration_s=hop_duration_s,
            window_frames=word_boundary_window_frames,
            penalty=word_boundary_penalty,
            min_duration_frames=word_boundary_min_duration_frames,
        )

    log_probs = _log_softmax_np(word_timestamp_logits[:num_enc_frames])
    if split > 1:
        log_probs = np.repeat(log_probs, split, axis=0)

    _, raw_spans = ctc_forced_align(log_probs, labels, blank=blank_id)
    step = subsampling_factor // split
    label_spans = [(s * step, e * step) for s, e in raw_spans]

    wb_ls = (
        _log_sigmoid_np(word_boundary_logits[:valid_mel_frames])
        if word_boundary_logits is not None
        else None
    )
    return _time_words_from_label_spans(
        text=text.strip(),
        words=words,
        label_spans=label_spans,
        word_boundary_log_sigmoid=wb_ls,
        total_mel_frames=valid_mel_frames,
        hop_duration_s=hop_duration_s,
        window_frames=word_boundary_window_frames,
        penalty=word_boundary_penalty,
        min_duration_frames=word_boundary_min_duration_frames,
    )


def align_text_across_chunks(
    text: str,
    chunk_ts_logits: Sequence[np.ndarray | mx.array],
    chunk_wb_logits: Sequence[np.ndarray | mx.array] | None,
    chunk_mel_lengths: Sequence[int],
    *,
    tokenizer: CohereAsrV2Tokenizer,
    language: str | None = None,
    subsampling_factor: int = 8,
    hop_duration_s: float = 0.01,
    word_boundary_window_frames: int = 48,
    word_boundary_penalty: float = 0.05,
    word_boundary_min_duration_frames: int = 6,
) -> AlignmentResult:
    """Align one transcript over a multi-chunk audio recording (mirrors upstream)."""
    if len(chunk_ts_logits) == 1:
        return align_chunk_timestamps(
            text,
            chunk_ts_logits[0],
            chunk_wb_logits[0] if chunk_wb_logits is not None else None,
            chunk_mel_lengths[0],
            tokenizer=tokenizer,
            language=language,
            subsampling_factor=subsampling_factor,
            hop_duration_s=hop_duration_s,
            word_boundary_window_frames=word_boundary_window_frames,
            word_boundary_penalty=word_boundary_penalty,
            word_boundary_min_duration_frames=word_boundary_min_duration_frames,
        )

    if tokenizer.alignment_blank_id is None:
        raise RuntimeError("alignment_tokenizer is required for timestamp alignment")
    blank_id = tokenizer.alignment_blank_id
    num_chunks = len(chunk_ts_logits)
    num_frames = [-(-length // subsampling_factor) for length in chunk_mel_lengths]
    words, labels, _ = tokenizer.map_to_ctc_labels(text, language=language)
    if not labels:
        return AlignmentResult(text=text.strip(), words=[], unaligned_words=[], alignment_error=None)

    spans: list[tuple[int, int]] = []
    window_log_probs: list[np.ndarray] = []
    first_chunk = 0
    first_label = 0

    for cut in range(1, num_chunks + 1):
        if first_label == len(labels):
            break
        chunks_range = range(first_chunk, min(cut + 2, num_chunks))
        reaches_end = chunks_range.stop == num_chunks
        end_label = (
            len(labels)
            if reaches_end
            else first_label + sum(num_frames[c] for c in chunks_range)
        )
        for c in chunks_range[len(window_log_probs) :]:
            window_log_probs.append(_log_softmax_np(chunk_ts_logits[c][: num_frames[c]]))

        piece_labels = labels[first_label:end_label]
        if not piece_labels:
            break
        piece_repeats = sum(a == b for a, b in zip(piece_labels, piece_labels[1:]))

        classes, inverse = np.unique(
            np.asarray(piece_labels + [blank_id], dtype=np.int64), return_inverse=True
        )
        # Ensure blank is placed at the last index of classes
        blank_pos = int(np.where(classes == blank_id)[0][0])
        if blank_pos != len(classes) - 1:
            perm = [i for i in range(len(classes)) if i != blank_pos] + [blank_pos]
            inv_perm = np.empty(len(classes), dtype=np.int64)
            for new_i, old_i in enumerate(perm):
                inv_perm[old_i] = new_i
            classes = classes[perm]
            inverse = inv_perm[inverse]

        local_targets = inverse[:-1].tolist()
        local_blank = len(classes) - 1
        lp = np.concatenate([c_lp[:, classes] for c_lp in window_log_probs], axis=0)
        if not reaches_end or len(lp) < len(piece_labels) + piece_repeats:
            free = np.zeros((len(piece_labels) + piece_repeats, len(classes)), dtype=lp.dtype)
            lp = np.concatenate([lp, free], axis=0)

        local_frame_labels, _ = ctc_forced_align(lp, local_targets, blank=local_blank)
        frame_labels = classes[local_frame_labels]

        end_cut = sum(num_frames[first_chunk:cut])
        if cut < num_chunks and not (
            int(frame_labels[end_cut - 1]) == blank_id and int(frame_labels[end_cut]) == blank_id
        ):
            continue

        offset = sum(num_frames[:first_chunk])
        kept = _merge_frame_labels_to_spans(frame_labels[:end_cut], blank=blank_id)
        spans.extend((s + offset, e + offset) for s, e in kept)
        window_log_probs = window_log_probs[cut - first_chunk :]
        first_chunk = cut
        first_label += len(kept)

    kept_words: list[tuple[str, list[int]]] = []
    kept_labels = 0
    for w, w_labels in words:
        if kept_labels + len(w_labels) > len(spans):
            break
        kept_words.append((w, w_labels))
        kept_labels += len(w_labels)

    unaligned = _unaligned_words(words, first=sum(1 for _, wl in kept_words if wl))

    # Map concatenated encoder frame spans back to concatenated spectrogram frames
    chunk_starts = np.cumsum([0] + chunk_mel_lengths)
    frame_starts = np.concatenate(
        [
            start + subsampling_factor * np.arange(count)
            for start, count in zip(chunk_starts, num_frames)
        ]
    ).tolist()
    chunk_ends = np.repeat(chunk_starts[1:], num_frames).tolist()
    label_spans = [
        (
            int(frame_starts[s]),
            int(min(frame_starts[e - 1] + subsampling_factor, chunk_ends[e - 1])),
        )
        for s, e in spans[:kept_labels]
    ]

    concat_wb = (
        _log_sigmoid_np(
            np.concatenate(
                [
                    _to_numpy(wb[:length], dtype=np.float32)
                    for wb, length in zip(chunk_wb_logits, chunk_mel_lengths)
                ],
                axis=0,
            )
        )
        if chunk_wb_logits is not None
        else None
    )
    res = _time_words_from_label_spans(
        text=text.strip(),
        words=kept_words,
        label_spans=label_spans,
        word_boundary_log_sigmoid=concat_wb,
        total_mel_frames=sum(chunk_mel_lengths),
        hop_duration_s=hop_duration_s,
        window_frames=word_boundary_window_frames,
        penalty=word_boundary_penalty,
        min_duration_frames=word_boundary_min_duration_frames,
    )
    err = res.alignment_error
    if unaligned:
        leftover = (
            f"The last {len(unaligned)} words of the text could not be aligned; "
            "it may not match the audio."
        )
        err = leftover if err is None else f"{leftover} {err}"
    return AlignmentResult(
        text=res.text,
        words=res.words,
        unaligned_words=unaligned,
        alignment_error=err,
    )


def _time_words_from_label_spans(
    *,
    text: str,
    words: list[tuple[str, list[int]]],
    label_spans: list[tuple[int, int]],
    word_boundary_log_sigmoid: np.ndarray | None,
    total_mel_frames: int,
    hop_duration_s: float,
    window_frames: int,
    penalty: float,
    min_duration_frames: int,
) -> AlignmentResult:
    span_iter = iter(label_spans)
    word_spans: list[tuple[str, int, int]] = []
    for word, word_labels in words:
        spans = [next(span_iter) for _ in word_labels]
        if spans:
            word_spans.append((word, spans[0][0], spans[-1][1]))

    ctc_timed = [
        AlignedWord(
            text=w,
            start_s=round(s * hop_duration_s, 2),
            end_s=round(min(e, total_mel_frames) * hop_duration_s, 2),
        )
        for w, s, e in word_spans
    ]
    if word_boundary_log_sigmoid is None or not word_spans:
        return AlignmentResult(text=text, words=ctc_timed, unaligned_words=[], alignment_error=None)

    scores = np.concatenate([word_boundary_log_sigmoid, word_boundary_log_sigmoid[-1:]], axis=0)
    boundaries = place_word_boundaries(
        scores[:, 0],
        scores[:, 1],
        [(float(s), float(e)) for _, s, e in word_spans],
        window=float(window_frames),
        penalty=penalty,
        min_duration=min_duration_frames,
    )
    if boundaries is None:
        return AlignmentResult(
            text=text,
            words=ctc_timed,
            unaligned_words=[],
            alignment_error=(
                f"Infeasible word boundary placement for {len(word_spans)} words in "
                f"{total_mel_frames} frames; keeping CTC times."
            ),
        )
    timed = [
        AlignedWord(
            text=w,
            start_s=round(s * hop_duration_s, 2),
            end_s=round(e * hop_duration_s, 2),
        )
        for (w, _, _), (s, e) in zip(word_spans, boundaries, strict=True)
    ]
    return AlignmentResult(text=text, words=timed, unaligned_words=[], alignment_error=None)


def join_chunk_texts(texts: list[str], *, language: str | None) -> str:
    non_empty = [t.strip() for t in texts if t and t.strip()]
    if not non_empty:
        return ""
    no_space = language in NO_SPACE_LANGS or (
        language is None and is_chinese_or_japanese_script("".join(non_empty))
    )
    return ("" if no_space else " ").join(non_empty)
