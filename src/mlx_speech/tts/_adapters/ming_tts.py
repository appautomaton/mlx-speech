"""Ming-3.0-tts-tiny adapter for the unified ``mlx_speech.tts`` interface."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path

from ...generation.ming_tts import (
    DEFAULT_BATCH_SIZE,
    MingReference,
    MingTTSRuntime,
    ReferenceInput,
)
from ...models.ming_tts.prompt import (
    FORMAL_CFG,
    FORMAL_FLOW_STEPS,
    FORMAL_SEED,
    FORMAL_SIGMA,
    FORMAL_TEMPERATURE,
    normalize_target_language,
)
from .._adapter import TTSOutput

_MULTILINGUAL_ONLY = frozenset({"German", "Spanish", "French", "Korean", "Japanese"})


def _infer_task(
    *,
    reference_audio: ReferenceInput | None,
    language: str | None,
    instruction: str | None,
    dialect: str | None,
    emotion: str | None,
    style: str | None,
    speed: str | None,
    pitch: str | None,
    volume: str | None,
    ip: str | None,
) -> str:
    if isinstance(reference_audio, MingReference) and reference_audio.speaker_count >= 2:
        return "podcast"
    if isinstance(reference_audio, (list, tuple)):
        return "podcast"
    if dialect is not None:
        return "dialect"
    if emotion is not None:
        return "emotion"
    if any(v is not None for v in (speed, pitch, volume)):
        return "basic"
    if style is not None:
        return "voice_design"
    if ip is not None:
        return "ip"
    if instruction is not None:
        return "freeform"
    if reference_audio is not None:
        norm_lang = normalize_target_language(language) if language is not None else None
        if norm_lang in _MULTILINGUAL_ONLY:
            return "multilingual"
        return "seed"
    raise ValueError(
        "Ming-3.0-tts-tiny requires a voice or control task: pass "
        "(reference_audio + reference_text) for voice cloning, ip=... for a built-in voice, "
        "style=... for voice design, instruction=... for freeform, or an explicit task=..."
    )


class MingTTSAdapter:
    """Unified TTSModel adapter wrapping :class:`MingTTSRuntime`."""

    def __init__(self, runtime: MingTTSRuntime):
        self._runtime = runtime

    @classmethod
    def from_dir(cls, model_dir: Path) -> MingTTSAdapter:
        return cls(MingTTSRuntime.from_dir(model_dir))

    @property
    def sample_rate(self) -> int:
        return self._runtime.sample_rate

    def prepare_reference(
        self,
        reference_audio: ReferenceInput,
        *,
        reference_text: str | Sequence[str] | None = None,
        reference_sample_rate: int | None = None,
        seed: int = FORMAL_SEED,
    ) -> MingReference:
        """Encode a voice reference once and pass it back as ``reference_audio=``.

        Reuses the exact same CAM++ embedding, AudioVAE prompt latents, and
        Aggregator embeddings across every ``generate`` and ``generate_batch``
        call without re-encoding or per-seed posterior drift.
        """
        return self._runtime.prepare_reference(
            reference_audio,
            reference_text=reference_text,
            reference_sample_rate=reference_sample_rate,
            seed=seed,
        )

    def generate(
        self,
        text: str | None = None,
        *,
        reference_audio: ReferenceInput | None = None,
        reference_text: str | Sequence[str] | None = None,
        max_new_tokens: int | None = None,
        task: str | None = None,
        language: str | None = None,
        instruction: str | None = None,
        dialect: str | None = None,
        emotion: str | None = None,
        style: str | None = None,
        speed: str | None = None,
        pitch: str | None = None,
        volume: str | None = None,
        ip: str | None = None,
        reference_sample_rate: int | None = None,
        seed: int | None = None,
        cfg_scale: float = FORMAL_CFG,
        flow_steps: int = FORMAL_FLOW_STEPS,
        sigma: float = FORMAL_SIGMA,
        temperature: float = FORMAL_TEMPERATURE,
        min_decode_steps: int | None = None,
        stop_threshold: float | None = None,
        min_generation_frames: int | None = None,
        max_generation_frames: int | None = None,
        max_length: int = 24,
        raw_text: bool = False,
        trim_silence: bool = True,
        batch_size: int = DEFAULT_BATCH_SIZE,
        **kwargs,
    ) -> TTSOutput:
        """Generate 44.1 kHz speech for any Ming-3.0-tts-tiny task.

        Note:
            This pure-MLX runtime intentionally omits FST text normalization
            (``pynini``/``inflect``). Digits, dates, currency, units, and ``%``
            reach the model raw; pre-normalize numbers or pass ``raw_text=True``
            when exact spoken expansion is required.
        """
        del kwargs
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Ming-3.0-tts-tiny requires non-empty text")

        resolved_task = (
            task
            if task is not None
            else _infer_task(
                reference_audio=reference_audio,
                language=language,
                instruction=instruction,
                dialect=dialect,
                emotion=emotion,
                style=style,
                speed=speed,
                pitch=pitch,
                volume=volume,
                ip=ip,
            )
        )
        if resolved_task == "podcast" and max_new_tokens is not None:
            raise ValueError(
                "Podcast uses min_generation_frames and max_generation_frames "
                "instead of max_new_tokens"
            )

        output = self._runtime.synthesize(
            text,
            task=resolved_task,
            reference_audio=reference_audio,
            reference_text=reference_text,
            reference_sample_rate=reference_sample_rate,
            target_language=language,
            instruction=instruction,
            dialect=dialect,
            emotion=emotion,
            style=style,
            speed=speed,
            pitch=pitch,
            volume=volume,
            ip=ip,
            seed=seed,
            cfg_scale=cfg_scale,
            flow_steps=flow_steps,
            sigma=sigma,
            temperature=temperature,
            min_decode_steps=min_decode_steps,
            max_decode_steps=max_new_tokens,
            stop_threshold=stop_threshold,
            min_generation_frames=min_generation_frames,
            max_generation_frames=max_generation_frames,
            max_length=max_length,
            raw_text=raw_text,
            trim_silence=trim_silence,
            batch_size=batch_size,
        )
        return TTSOutput(waveform=output.waveform, sample_rate=output.sample_rate)

    def generate_batch(
        self,
        texts: Sequence[str],
        *,
        reference_audio: ReferenceInput | None = None,
        reference_text: str | Sequence[str] | None = None,
        max_new_tokens: int | Sequence[int | None] | None = None,
        task: str | None = None,
        language: str | None = None,
        instruction: str | None = None,
        dialect: str | None = None,
        emotion: str | None = None,
        style: str | None = None,
        speed: str | None = None,
        pitch: str | None = None,
        volume: str | None = None,
        ip: str | None = None,
        reference_sample_rate: int | None = None,
        seed: int | None = None,
        seeds: Sequence[int] | None = None,
        cfg_scale: float = FORMAL_CFG,
        flow_steps: int = FORMAL_FLOW_STEPS,
        sigma: float = FORMAL_SIGMA,
        temperature: float = FORMAL_TEMPERATURE,
        min_decode_steps: int | None = None,
        stop_threshold: float | None = None,
        min_generation_frames: int | Sequence[int | None] | None = None,
        max_generation_frames: int | Sequence[int | None] | None = None,
        raw_text: bool = False,
        trim_silence: bool = True,
        batch_size: int | None = None,
        anchor_first: bool | None = None,
    ) -> list[TTSOutput]:
        """Generate a batch of independent 44.1 kHz utterances in input order.

        Each text is synthesized in a single pass (no implicit splitting). A
        shared voice reference is encoded once (or pass a pre-built
        :class:`MingReference` from :meth:`prepare_reference`). When ``seeds``
        is omitted, every utterance uses its own RNG initialized with the same
        ``seed`` so any single line matches its standalone ``generate`` output.
        For ``voice_design`` and ``freeform`` without a reference, ``anchor_first``
        defaults to ``True`` so utterance 0 locks a consistent voice anchor for
        the rest of the batch.
        """
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of strings, not one string")
        resolved_task = (
            task
            if task is not None
            else _infer_task(
                reference_audio=reference_audio,
                language=language,
                instruction=instruction,
                dialect=dialect,
                emotion=emotion,
                style=style,
                speed=speed,
                pitch=pitch,
                volume=volume,
                ip=ip,
            )
        )
        if resolved_task == "podcast" and max_new_tokens is not None:
            raise ValueError(
                "Podcast uses min_generation_frames and max_generation_frames "
                "instead of max_new_tokens"
            )

        outputs = self._runtime.synthesize_batch(
            texts,
            task=resolved_task,
            reference_audio=reference_audio,
            reference_text=reference_text,
            reference_sample_rate=reference_sample_rate,
            target_language=language,
            instruction=instruction,
            dialect=dialect,
            emotion=emotion,
            style=style,
            speed=speed,
            pitch=pitch,
            volume=volume,
            ip=ip,
            seed=seed,
            seeds=seeds,
            cfg_scale=cfg_scale,
            flow_steps=flow_steps,
            sigma=sigma,
            temperature=temperature,
            min_decode_steps=min_decode_steps,
            max_decode_steps=max_new_tokens,
            stop_threshold=stop_threshold,
            min_generation_frames=min_generation_frames,
            max_generation_frames=max_generation_frames,
            raw_text=raw_text,
            trim_silence=trim_silence,
            batch_size=DEFAULT_BATCH_SIZE if batch_size is None else batch_size,
            anchor_first=anchor_first,
        )
        capped = [idx for idx, out in enumerate(outputs) if out.finish_reason == "length"]
        if capped:
            warnings.warn(
                f"Ming-3.0-tts-tiny batch items {capped} reached their frame budget "
                "before stopping; their speech may be cut off.",
                RuntimeWarning,
                stacklevel=2,
            )
        return [TTSOutput(waveform=out.waveform, sample_rate=out.sample_rate) for out in outputs]


__all__ = ["MingReference", "MingTTSAdapter"]
