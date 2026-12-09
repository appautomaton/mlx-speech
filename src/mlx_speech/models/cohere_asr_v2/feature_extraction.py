"""Vectorized log-Mel feature extraction for Cohere Transcribe 2 (pure NumPy)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_LOG_ZERO_GUARD = 2**-24
_EPSILON = 1e-5

_SLANEY_F_SP = 200.0 / 3.0
_SLANEY_MIN_LOG_HZ = 1000.0
_SLANEY_MIN_LOG_MEL = _SLANEY_MIN_LOG_HZ / _SLANEY_F_SP
_SLANEY_LOGSTEP = math.log(6.4) / 27.0

_MEL_FILTER_CACHE: dict[tuple[int, int, int, float, float], np.ndarray] = {}


def _hz_to_mel(freq: float) -> float:
    if freq < _SLANEY_MIN_LOG_HZ:
        return freq / _SLANEY_F_SP
    return _SLANEY_MIN_LOG_MEL + math.log(freq / _SLANEY_MIN_LOG_HZ) / _SLANEY_LOGSTEP


def _mel_to_hz(mel: float) -> float:
    if mel < _SLANEY_MIN_LOG_MEL:
        return mel * _SLANEY_F_SP
    return _SLANEY_MIN_LOG_HZ * math.exp(_SLANEY_LOGSTEP * (mel - _SLANEY_MIN_LOG_MEL))


def _mel_filters(
    sr: int = 16000,
    n_fft: int = 512,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Slaney-normalized mel filterbank matching upstream CohereAsrFeatureExtractor."""
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)

    mel_points = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2, dtype=np.float64)
    hz_points = np.array([_mel_to_hz(m) for m in mel_points], dtype=np.float64)

    filters = np.zeros((n_mels, n_freqs), dtype=np.float64)
    ramps = hz_points[:, None] - fftfreqs[None, :]
    for i in range(n_mels):
        lower = -ramps[i] / (hz_points[i + 1] - hz_points[i])
        upper = ramps[i + 2] / (hz_points[i + 2] - hz_points[i + 1])
        filters[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (hz_points[2 : n_mels + 2] - hz_points[:n_mels])
    filters *= enorm[:, None]
    return filters.astype(np.float32)


def _get_mel_filters(
    sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float
) -> np.ndarray:
    key = (sr, n_fft, n_mels, fmin, fmax)
    fb = _MEL_FILTER_CACHE.get(key)
    if fb is None:
        fb = _mel_filters(sr, n_fft, n_mels, fmin, fmax)
        _MEL_FILTER_CACHE[key] = fb
    return fb


def _stft_power(
    waveform: np.ndarray,
    n_fft: int = 512,
    hop_length: int = 160,
    win_length: int = 400,
) -> np.ndarray:
    """Vectorized center-padded STFT power spectrum, shape (n_fft // 2 + 1, frames)."""
    pad = n_fft // 2
    padded = np.pad(waveform, pad, mode="constant")

    window = np.hanning(win_length).astype(np.float32)
    if win_length < n_fft:
        pad_left = (n_fft - win_length) // 2
        window = np.pad(window, (pad_left, n_fft - win_length - pad_left))

    # sliding_window_view gives (len(padded) - n_fft + 1, n_fft); step by hop_length
    frames = sliding_window_view(padded, n_fft)[::hop_length]
    windowed = frames * window[None, :]
    spectrum = np.fft.rfft(windowed, n=n_fft, axis=-1)
    power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)
    return power.T


def _apply_preemphasis(waveform: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    if coeff == 0.0 or waveform.size == 0:
        return waveform
    out = np.empty_like(waveform)
    out[0] = waveform[0]
    out[1:] = waveform[1:] - coeff * waveform[:-1]
    return out


def _apply_dither(waveform: np.ndarray, amount: float = 0.0) -> np.ndarray:
    if amount <= 0.0 or waveform.size == 0:
        return waveform
    rng = np.random.default_rng(seed=len(waveform))
    noise = rng.standard_normal(len(waveform)).astype(np.float32)
    return waveform + amount * noise


def _find_split_energy(
    waveform: np.ndarray,
    start: int,
    end: int,
    window_samples: int = 1600,
) -> int:
    segment = waveform[start:end]
    if len(segment) <= window_samples:
        return (start + end) // 2
    n_win = (len(segment) - window_samples + window_samples - 1) // window_samples
    if n_win <= 0:
        return start
    offsets = np.arange(0, len(segment) - window_samples, window_samples)
    if offsets.size == 0:
        return start
    min_energy = float("inf")
    best = start
    for i in offsets:
        w = segment[i : i + window_samples]
        energy = float(np.sqrt(np.mean(w * w)))
        if energy < min_energy:
            min_energy = energy
            best = start + int(i)
    return best


def split_audio_chunks(
    waveform: np.ndarray,
    sr: int = 16000,
    max_clip_s: float = 35.0,
    overlap_s: float = 5.0,
    min_energy_window_samples: int = 1600,
) -> list[np.ndarray]:
    """Split long audio at low-energy boundaries, matching CohereAsrFeatureExtractor."""
    chunk_size = max(1, int(round(max_clip_s * sr)))
    boundary_ctx = max(1, int(round(overlap_s * sr)))
    total = len(waveform)
    if total <= chunk_size:
        return [waveform]

    chunks: list[np.ndarray] = []
    idx = 0
    while idx < total:
        if idx + chunk_size >= total:
            chunks.append(waveform[idx:])
            break
        search_start = max(idx, idx + chunk_size - boundary_ctx)
        search_end = min(idx + chunk_size, total)
        if search_end <= search_start:
            split = idx + chunk_size
        else:
            split = _find_split_energy(
                waveform,
                search_start,
                search_end,
                window_samples=min_energy_window_samples,
            )
        split = max(idx + 1, min(split, total))
        chunks.append(waveform[idx:split])
        idx = split
    return chunks


class CohereAsrV2FeatureExtractor:
    """Pure-NumPy log-Mel extractor for Cohere Transcribe 2."""

    def __init__(
        self,
        sampling_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 160,
        win_length: int = 400,
        feature_size: int = 128,
        fmax: float = 8000.0,
        preemphasis: float = 0.97,
        dither: float = 0.0,
        max_audio_clip_s: float = 35.0,
        overlap_chunk_second: float = 5.0,
        min_energy_window_samples: int = 1600,
    ) -> None:
        self.sampling_rate = sampling_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.feature_size = feature_size
        self.fmax = fmax
        self.preemphasis = preemphasis
        self.dither = dither
        self.max_audio_clip_s = max_audio_clip_s
        self.overlap_chunk_second = overlap_chunk_second
        self.min_energy_window_samples = min_energy_window_samples
        _ = _get_mel_filters(sampling_rate, n_fft, feature_size, 0.0, fmax)

    @classmethod
    def from_dir(
        cls,
        model_dir: str | Path,
        *,
        dither: float | None = 0.0,
    ) -> "CohereAsrV2FeatureExtractor":
        """Load feature extractor settings from processor_config.json.

        Defaults to ``dither=0.0`` (deterministic NeMo inference behavior) unless
        ``dither`` is passed explicitly or set to ``None`` to read from config.
        """
        model_dir = Path(model_dir)
        fe_cfg: dict[str, object] = {}
        proc_path = model_dir / "processor_config.json"
        if proc_path.exists():
            with proc_path.open(encoding="utf-8") as f:
                payload = json.load(f)
            if isinstance(payload.get("feature_extractor"), dict):
                fe_cfg = payload["feature_extractor"]
        else:
            pre_path = model_dir / "preprocessor_config.json"
            if pre_path.exists():
                with pre_path.open(encoding="utf-8") as f:
                    fe_cfg = json.load(f)

        sampling_rate = int(fe_cfg.get("sampling_rate", 16000))
        resolved_dither = (
            float(fe_cfg.get("dither", 0.0)) if dither is None else float(dither)
        )
        return cls(
            sampling_rate=sampling_rate,
            n_fft=int(fe_cfg.get("n_fft", 512)),
            hop_length=int(fe_cfg.get("hop_length", 160)),
            win_length=int(fe_cfg.get("win_length", 400)),
            feature_size=int(fe_cfg.get("feature_size", 128)),
            fmax=float(fe_cfg.get("fmax", fe_cfg.get("highfreq", sampling_rate / 2.0))),
            preemphasis=float(fe_cfg.get("preemphasis", 0.97)),
            dither=resolved_dither,
            max_audio_clip_s=float(fe_cfg.get("max_audio_clip_s", 35.0)),
            overlap_chunk_second=float(fe_cfg.get("overlap_chunk_second", 5.0)),
            min_energy_window_samples=int(fe_cfg.get("min_energy_window_samples", 1600)),
        )

    def __call__(self, waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Extract normalized log-Mel features for a single 1D mono waveform.

        Returns:
            features: ``(frames, feature_size)`` float32.
            attention_mask: ``(frames,)`` bool, True on valid frames.
        """
        wav = np.asarray(waveform, dtype=np.float32)
        if wav.ndim != 1:
            raise ValueError(
                f"Expected 1D mono waveform of shape (num_samples,), got shape {wav.shape}. "
                "Downmix multi-channel audio before passing an array."
            )
        if wav.size == 0:
            raise ValueError("Waveform must be non-empty")

        wav = _apply_dither(wav, self.dither)
        wav = _apply_preemphasis(wav, self.preemphasis)

        mel_fb = _get_mel_filters(
            self.sampling_rate, self.n_fft, self.feature_size, 0.0, self.fmax
        )
        power = _stft_power(wav, self.n_fft, self.hop_length, self.win_length)
        mel = mel_fb @ power
        features = np.log(mel + _LOG_ZERO_GUARD).T  # (frames, feature_size)

        valid_frames = min(len(wav) // self.hop_length, len(features))
        if valid_frames <= 0:
            valid_frames = len(features)

        attention_mask = np.zeros(len(features), dtype=bool)
        attention_mask[:valid_frames] = True

        valid_feat = features[:valid_frames]
        mean = valid_feat.mean(axis=0, keepdims=True)
        if valid_frames > 1:
            var = ((valid_feat - mean) ** 2).sum(axis=0, keepdims=True) / (valid_frames - 1)
            std = np.sqrt(var).astype(np.float32)
        else:
            std = np.zeros_like(mean, dtype=np.float32)

        features = (features - mean) / (std + _EPSILON)
        features[valid_frames:] = 0.0
        return features.astype(np.float32, copy=False), attention_mask

    def process_audio(self, waveform: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Chunk long audio at low-energy boundaries and extract features per chunk."""
        wav = np.asarray(waveform, dtype=np.float32)
        if wav.ndim != 1:
            raise ValueError(
                f"Expected 1D mono waveform of shape (num_samples,), got shape {wav.shape}. "
                "Downmix multi-channel audio before passing an array."
            )
        if wav.size == 0:
            raise ValueError("Waveform must be non-empty")
        fast_path_threshold_s = max(0.0, self.max_audio_clip_s - self.overlap_chunk_second)
        if len(wav) / self.sampling_rate <= fast_path_threshold_s:
            return [self(wav)]

        chunks = split_audio_chunks(
            wav,
            sr=self.sampling_rate,
            max_clip_s=self.max_audio_clip_s,
            overlap_s=self.overlap_chunk_second,
            min_energy_window_samples=self.min_energy_window_samples,
        )
        return [self(chunk) for chunk in chunks]
