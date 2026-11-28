"""End-to-end pure-MLX inference runtime for Ming-3.0-tts-tiny."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from numbers import Integral
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

from ..models.dots_tts.speaker import (
    SPEAKER_SAMPLE_RATE,
    SpeakerFrontend,
    _sinc_resample,
)
from ..models.ming_tts.model import (
    FinishReason,
    MingGenerationResult,
    MingReference,
    MingTTSModel,
)
from ..models.ming_tts.prompt import (
    FORMAL_CFG,
    FORMAL_FLOW_STEPS,
    FORMAL_SEED,
    FORMAL_SIGMA,
    FORMAL_TEMPERATURE,
    TASK_SPECS,
    ResolvedTaskRequest,
    build_podcast_prompt_transcript,
    normalize_task,
    podcast_frame_bounds_to_decode_steps,
    podcast_generation_frame_bounds,
    prepare_text,
    resolve_generation_seed,
    resolve_task_request,
    split_text,
    trim_trailing_silence,
)

AudioInput = str | Path | np.ndarray | mx.array
ReferenceInput = AudioInput | MingReference | Sequence[AudioInput]
DEFAULT_BATCH_SIZE = 32
_ANCHORABLE_TASKS = frozenset({"voice_design", "freeform", "ip"})


@dataclass
class MingTTSOutput:
    waveform: mx.array  # 1D float32 [samples]
    sample_rate: int
    latents: mx.array
    stop_probabilities: list[float]
    stopped: bool
    task: str
    prompt_token_count: int
    prompt_latent_steps: int
    segments: list[MingGenerationResult] = field(default_factory=list)
    finish_reason: FinishReason = "eos"

    def __post_init__(self) -> None:
        self.finish_reason = "eos" if self.stopped else "length"

    @property
    def num_frames(self) -> int:
        return int(self.latents.shape[1])


def _load_mono_waveform(
    audio: AudioInput,
    *,
    source_sample_rate: int | None,
    target_sample_rate: int,
) -> np.ndarray:
    if isinstance(audio, (str, Path)):
        path = Path(audio)
        if not path.is_file():
            raise FileNotFoundError(f"reference audio not found: {path}")
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1, dtype=np.float32)
        src_rate = int(sr)
    else:
        mono = SpeakerFrontend._mono(audio)
        if source_sample_rate is None:
            raise ValueError(
                "reference_sample_rate must be provided when passing an in-memory waveform"
            )
        src_rate = int(source_sample_rate)

    if mono.size == 0:
        raise ValueError("reference audio must not be empty")
    if not np.isfinite(mono).all():
        raise ValueError("reference audio contains non-finite values")
    if src_rate != target_sample_rate:
        mono = _sinc_resample(mono, src_rate, target_sample_rate)
    return mono.astype(np.float32, copy=False)


def _expand_per_item(
    value: int | Sequence[int | None] | None,
    count: int,
    name: str,
) -> list[int | None]:
    if value is None:
        return [None] * count
    if isinstance(value, Integral) and not isinstance(value, bool):
        return [int(value)] * count
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != count:
            raise ValueError(f"{name} length ({len(value)}) must match texts ({count})")
        out: list[int | None] = []
        for item in value:
            if item is None:
                out.append(None)
            elif isinstance(item, Integral) and not isinstance(item, bool):
                out.append(int(item))
            else:
                raise TypeError(f"{name} entries must be int or None, got {type(item).__name__}")
        return out
    raise TypeError(f"{name} must be an int, a sequence of ints, or None")


def _speaker_only_reference(ref: MingReference) -> MingReference:
    """Drop AudioVAE prompt latents when reusing a prepared voice on a speaker-only task."""
    if ref.prompt_hidden is None and ref.prompt_text is None:
        return ref
    return MingReference(
        speaker_embedding=ref.speaker_embedding,
        prompt_text=None,
        prompt_latent=None,
        prompt_hidden=None,
        latent_history=None,
        speaker_count=ref.speaker_count,
    )


class MingTTSRuntime:
    """High-level multi-task inference engine for Ming-3.0-tts-tiny."""

    def __init__(self, model: MingTTSModel):
        if model.tokenizer is None:
            raise ValueError("MingTTSModel must have a validated tokenizer attached")
        self.model = model

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> MingTTSRuntime:
        return cls(MingTTSModel.from_dir(model_dir))

    @property
    def sample_rate(self) -> int:
        return self.model.sample_rate

    def _align_prompt_waveform(self, waveform: np.ndarray) -> mx.array:
        pad_align = self.model.config.pad_align_samples
        length = int(waveform.shape[-1])
        padded_len = ((length + pad_align - 1) // pad_align) * pad_align
        if padded_len != length:
            padded = np.zeros(padded_len, dtype=np.float32)
            padded[:length] = waveform
            waveform = padded
        return mx.array(waveform[None, :], dtype=mx.float32)

    def _extract_speaker_embedding(
        self,
        audio: AudioInput,
        *,
        source_sample_rate: int | None,
    ) -> mx.array:
        if self.model.speaker_encoder is None:
            raise FileNotFoundError(
                "speaker conditioning requires campplus.onnx inside model_dir"
            )
        wav_16k = _load_mono_waveform(
            audio,
            source_sample_rate=source_sample_rate,
            target_sample_rate=SPEAKER_SAMPLE_RATE,
        )
        return self.model.speaker_encoder(wav_16k, sample_rate=SPEAKER_SAMPLE_RATE)

    def prepare_reference(
        self,
        reference_audio: ReferenceInput,
        *,
        reference_text: str | Sequence[str] | None = None,
        reference_sample_rate: int | None = None,
        seed: int = FORMAL_SEED,
    ) -> MingReference:
        """Pre-encode a voice reference once for zero-recompute reuse across calls and batches.

        Pass ``(audio, reference_text=...)`` for full acoustic continuation
        (``seed``, ``multilingual``, ``paralinguistic``), ``([wav1, wav2],
        reference_text=[t1, t2])`` for multi-speaker ``podcast``, or ``audio``
        alone for ``speaker_only`` tasks (``emotion``, ``basic``, ``dialect``).
        Baking the AudioVAE prompt latents once also eliminates per-seed
        posterior jitter across sentences.
        """
        if isinstance(reference_audio, MingReference):
            if reference_text is not None or reference_sample_rate is not None:
                raise ValueError(
                    "reference_audio is already a prepared MingReference; "
                    "omit reference_text and reference_sample_rate"
                )
            return reference_audio

        _, vae_key = mx.random.split(mx.random.key(int(seed) & 0xFFFFFFFF))
        if isinstance(reference_audio, (list, tuple)):
            if len(reference_audio) < 2:
                raise ValueError(
                    "multi-speaker prepare_reference requires at least two reference_audio clips"
                )
            if isinstance(reference_text, (str, bytes)) or not isinstance(
                reference_text, Sequence
            ):
                raise ValueError(
                    "multi-speaker prepare_reference requires one reference_text per clip"
                )
            if len(reference_text) != len(reference_audio):
                raise ValueError(
                    f"multi-speaker prepare_reference needs matching counts: "
                    f"got {len(reference_audio)} clips and {len(reference_text)} transcripts"
                )
            speaker_rows = [
                self._extract_speaker_embedding(a, source_sample_rate=reference_sample_rate)
                for a in reference_audio
            ]
            speaker_embedding = mx.concatenate(speaker_rows, axis=0)
            wavs_44k = [
                _load_mono_waveform(
                    a,
                    source_sample_rate=reference_sample_rate,
                    target_sample_rate=self.sample_rate,
                )
                for a in reference_audio
            ]
            prompt_waveform = self._align_prompt_waveform(np.concatenate(wavs_44k, axis=-1))
            prompt_latent, prompt_hidden, latent_history = self.model.encode_prompt_audio(
                prompt_waveform, rng_key=vae_key
            )
            mx.eval(speaker_embedding)
            return MingReference(
                speaker_embedding=speaker_embedding,
                prompt_text=build_podcast_prompt_transcript(reference_text),
                prompt_latent=prompt_latent,
                prompt_hidden=prompt_hidden,
                latent_history=latent_history,
                speaker_count=len(reference_audio),
            )

        speaker_embedding = self._extract_speaker_embedding(
            reference_audio, source_sample_rate=reference_sample_rate
        )
        if reference_text is None:
            mx.eval(speaker_embedding)
            return MingReference(
                speaker_embedding=speaker_embedding,
                prompt_text=None,
                prompt_latent=None,
                prompt_hidden=None,
                latent_history=None,
                speaker_count=1,
            )

        if not isinstance(reference_text, str) or not reference_text.strip():
            raise ValueError("reference_text must be a non-empty string for single-speaker reference")
        wav_44k = _load_mono_waveform(
            reference_audio,
            source_sample_rate=reference_sample_rate,
            target_sample_rate=self.sample_rate,
        )
        prompt_waveform = self._align_prompt_waveform(wav_44k)
        prompt_latent, prompt_hidden, latent_history = self.model.encode_prompt_audio(
            prompt_waveform, rng_key=vae_key
        )
        mx.eval(speaker_embedding)
        return MingReference(
            speaker_embedding=speaker_embedding,
            prompt_text=reference_text,
            prompt_latent=prompt_latent,
            prompt_hidden=prompt_hidden,
            latent_history=latent_history,
            speaker_count=1,
        )

    def _prepare_request_text(self, request: ResolvedTaskRequest) -> ResolvedTaskRequest:
        if request.task == "podcast":
            turns: list[str] = []
            for line in request.text.splitlines():
                if not line.strip():
                    continue
                speaker, speech = line.split(":", 1)
                turns.append(
                    f"{speaker}:{prepare_text(speech, task=request.task, language=request.target_language)}\n"
                )
            return replace(request, text="".join(turns))
        return replace(
            request,
            text=prepare_text(
                request.text, task=request.task, language=request.target_language
            ),
        )

    def _resolve_request_with_reference(
        self,
        *,
        task: str,
        text: str,
        reference_audio: ReferenceInput | None,
        reference_text: str | Sequence[str] | None,
        reference_sample_rate: int | None,
        target_language: str | None,
        instruction: str | None,
        dialect: str | None,
        emotion: str | None,
        style: str | None,
        speed: str | None,
        pitch: str | None,
        volume: str | None,
        ip: str | None,
    ) -> tuple[ResolvedTaskRequest, MingReference | None]:
        if not isinstance(reference_audio, MingReference):
            request = resolve_task_request(
                task,
                text=text,
                prompt_audio=reference_audio,
                prompt_text=reference_text,
                target_language=target_language,
                instruction=instruction,
                dialect=dialect,
                emotion=emotion,
                style=style,
                speed=speed,
                pitch=pitch,
                volume=volume,
                ip=ip,
            )
            return request, None

        if reference_text is not None:
            raise ValueError(
                "reference_audio is already a prepared MingReference; omit reference_text"
            )
        if reference_sample_rate is not None:
            raise ValueError(
                "reference_audio is already a prepared MingReference; omit reference_sample_rate"
            )

        canonical_task = normalize_task(task)
        spec = TASK_SPECS[canonical_task]
        ref = reference_audio
        if spec.reference_count == "none":
            raise ValueError(f"task {canonical_task!r} does not accept reference_audio")

        if spec.reference_count == "many":
            if ref.speaker_count < 2 or ref.prompt_hidden is None or ref.prompt_text is None:
                raise ValueError(
                    "Podcast requires a multi-speaker MingReference prepared with "
                    "at least two clips and transcripts"
                )
            placeholder_audio = tuple(f"<prepared:{i}>" for i in range(ref.speaker_count))
            placeholder_text = tuple("<prepared>" for _ in range(ref.speaker_count))
            request = resolve_task_request(
                canonical_task,
                text=text,
                prompt_audio=placeholder_audio,
                prompt_text=placeholder_text,
                target_language=target_language,
                instruction=instruction,
                dialect=dialect,
                emotion=emotion,
                style=style,
                speed=speed,
                pitch=pitch,
                volume=volume,
                ip=ip,
            )
            return replace(request, prompt_audio=None, prompt_text=ref.prompt_text), ref

        if ref.speaker_count != 1:
            raise ValueError(
                f"task {canonical_task!r} requires a single-speaker MingReference; "
                f"got {ref.speaker_count} speakers"
            )

        if spec.prompt_text_mode == "one":
            if ref.prompt_hidden is None or ref.prompt_text is None:
                raise ValueError(
                    f"task {canonical_task!r} requires a MingReference prepared with reference_text"
                )
            request = resolve_task_request(
                canonical_task,
                text=text,
                prompt_audio="<prepared>",
                prompt_text=ref.prompt_text,
                target_language=target_language,
                instruction=instruction,
                dialect=dialect,
                emotion=emotion,
                style=style,
                speed=speed,
                pitch=pitch,
                volume=volume,
                ip=ip,
            )
            return replace(request, prompt_audio=None), ref

        # speaker_only tasks (basic, emotion, dialect, or freeform with reference):
        # reuse only the CAM++ speaker embedding even if the reference also carries prompt latents.
        request = resolve_task_request(
            canonical_task,
            text=text,
            prompt_audio="<prepared>",
            prompt_text=None,
            target_language=target_language,
            instruction=instruction,
            dialect=dialect,
            emotion=emotion,
            style=style,
            speed=speed,
            pitch=pitch,
            volume=volume,
            ip=ip,
        )
        return replace(request, prompt_audio=None), _speaker_only_reference(ref)

    def _materialize_reference(
        self,
        request: ResolvedTaskRequest,
        *,
        prepared_reference: MingReference | None,
        reference_sample_rate: int | None,
        seed: int,
    ) -> MingReference | None:
        cond = request.conditioning
        if cond in {"masked_speaker", "zero_speaker", "no_rml"}:
            return None
        if prepared_reference is not None:
            return (
                _speaker_only_reference(prepared_reference)
                if cond == "speaker_only"
                else prepared_reference
            )
        if cond == "multi_speaker":
            assert isinstance(request.prompt_audio, tuple)
            # request.prompt_text is already canonicalized for multi_speaker; encode
            # using the raw prompt_audio clips and attach the canonical transcript.
            _, vae_key = mx.random.split(mx.random.key(int(seed) & 0xFFFFFFFF))
            speaker_rows = [
                self._extract_speaker_embedding(a, source_sample_rate=reference_sample_rate)
                for a in request.prompt_audio
            ]
            speaker_embedding = mx.concatenate(speaker_rows, axis=0)
            wavs_44k = [
                _load_mono_waveform(
                    a,
                    source_sample_rate=reference_sample_rate,
                    target_sample_rate=self.sample_rate,
                )
                for a in request.prompt_audio
            ]
            prompt_waveform = self._align_prompt_waveform(np.concatenate(wavs_44k, axis=-1))
            prompt_latent, prompt_hidden, latent_history = self.model.encode_prompt_audio(
                prompt_waveform, rng_key=vae_key
            )
            mx.eval(speaker_embedding)
            return MingReference(
                speaker_embedding=speaker_embedding,
                prompt_text=request.prompt_text,
                prompt_latent=prompt_latent,
                prompt_hidden=prompt_hidden,
                latent_history=latent_history,
                speaker_count=len(request.prompt_audio),
            )
        if cond == "prompt_latent":
            assert request.prompt_audio is not None and request.prompt_text is not None
            return self.prepare_reference(
                request.prompt_audio,
                reference_text=request.prompt_text,
                reference_sample_rate=reference_sample_rate,
                seed=seed,
            )
        if cond == "speaker_only":
            assert request.prompt_audio is not None
            return self.prepare_reference(
                request.prompt_audio,
                reference_text=None,
                reference_sample_rate=reference_sample_rate,
                seed=seed,
            )
        raise ValueError(f"unsupported conditioning mode {cond!r}")

    def _run_fragment(
        self,
        request: ResolvedTaskRequest,
        *,
        prepared_reference: MingReference | None,
        reference_sample_rate: int | None,
        decode_alignment_override: str | None,
        seed: int,
        cfg_scale: float,
        flow_steps: int,
        sigma: float,
        temperature: float,
        min_decode_steps: int | None,
        max_decode_steps: int | None,
        stop_threshold: float | None,
    ) -> MingGenerationResult:
        cond = request.conditioning
        speaker_slot = cond != "no_rml"
        speaker_count: int | None = None
        campplus_rows = 0

        if prepared_reference is not None:
            ref = (
                _speaker_only_reference(prepared_reference)
                if cond == "speaker_only"
                else prepared_reference
            )
            if cond == "multi_speaker":
                speaker_count = ref.speaker_count
                campplus_rows = ref.speaker_count
            elif cond in {"prompt_latent", "speaker_only"}:
                campplus_rows = 1
            result = self.model.generate_speech(
                self.model.tokenizer,
                request.text,
                None,
                instruction=request.instruction,
                prepared_reference=ref if cond in {"multi_speaker", "prompt_latent", "speaker_only"} else None,
                target_language=request.target_language,
                include_target_language=request.include_target_language,
                speaker_slot=speaker_slot,
                speaker_count=speaker_count,
                assistant_instruction=request.assistant_instruction,
                mute_speaker=(cond == "masked_speaker"),
                decode_alignment_override=decode_alignment_override,
                seed=seed,
                cfg_scale=cfg_scale,
                flow_steps=flow_steps,
                sigma=sigma,
                temperature=temperature,
                min_decode_steps=min_decode_steps,
                max_decode_steps=max_decode_steps,
                stop_threshold=stop_threshold,
            )
            result.campplus_speaker_rows = campplus_rows
            return result

        speaker_embedding: mx.array | None = None
        prompt_waveform: mx.array | None = None
        model_prompt_text: str | None = None

        if cond == "multi_speaker":
            audios = request.prompt_audio
            assert isinstance(audios, tuple) and len(audios) >= 2
            rows = [
                self._extract_speaker_embedding(a, source_sample_rate=reference_sample_rate)
                for a in audios
            ]
            speaker_embedding = mx.concatenate(rows, axis=0)
            speaker_count = len(audios)
            campplus_rows = speaker_count
            wavs_44k = [
                _load_mono_waveform(
                    a,
                    source_sample_rate=reference_sample_rate,
                    target_sample_rate=self.sample_rate,
                )
                for a in audios
            ]
            prompt_waveform = self._align_prompt_waveform(np.concatenate(wavs_44k, axis=-1))
            model_prompt_text = request.prompt_text
        elif cond == "prompt_latent":
            assert request.prompt_audio is not None
            speaker_embedding = self._extract_speaker_embedding(
                request.prompt_audio, source_sample_rate=reference_sample_rate
            )
            campplus_rows = 1
            wav_44k = _load_mono_waveform(
                request.prompt_audio,
                source_sample_rate=reference_sample_rate,
                target_sample_rate=self.sample_rate,
            )
            prompt_waveform = self._align_prompt_waveform(wav_44k)
            model_prompt_text = request.prompt_text
        elif cond == "speaker_only":
            assert request.prompt_audio is not None
            speaker_embedding = self._extract_speaker_embedding(
                request.prompt_audio, source_sample_rate=reference_sample_rate
            )
            campplus_rows = 1
        elif cond in {"masked_speaker", "zero_speaker", "no_rml"}:
            speaker_embedding = None
        else:
            raise ValueError(f"unsupported conditioning mode {cond!r}")

        result = self.model.generate_speech(
            self.model.tokenizer,
            request.text,
            speaker_embedding,
            instruction=request.instruction,
            prompt_waveform=prompt_waveform,
            prompt_text=model_prompt_text,
            target_language=request.target_language,
            include_target_language=request.include_target_language,
            speaker_slot=speaker_slot,
            speaker_count=speaker_count,
            assistant_instruction=request.assistant_instruction,
            mute_speaker=(cond == "masked_speaker"),
            decode_alignment_override=decode_alignment_override,
            seed=seed,
            cfg_scale=cfg_scale,
            flow_steps=flow_steps,
            sigma=sigma,
            temperature=temperature,
            min_decode_steps=min_decode_steps,
            max_decode_steps=max_decode_steps,
            stop_threshold=stop_threshold,
        )
        result.campplus_speaker_rows = campplus_rows
        return result

    def _run_fragment_batch(
        self,
        request_template: ResolvedTaskRequest,
        texts: Sequence[str],
        *,
        prepared_reference: MingReference | None,
        decode_alignment_override: str | None,
        seeds: Sequence[int],
        cfg_scale: float,
        flow_steps: int,
        sigma: float,
        temperature: float,
        min_decode_steps: int | None,
        max_decode_steps: Sequence[int | None],
        stop_threshold: float | None,
        batch_size: int,
    ) -> list[MingGenerationResult]:
        count = len(texts)
        if count == 0:
            return []
        cond = request_template.conditioning
        speaker_slot = cond != "no_rml"
        speaker_count: int | None = None
        campplus_rows = 0
        if prepared_reference is not None:
            if cond == "multi_speaker":
                speaker_count = prepared_reference.speaker_count
                campplus_rows = prepared_reference.speaker_count
            elif cond in {"prompt_latent", "speaker_only"}:
                campplus_rows = 1

        default_budget = self.model.config.tts.maximum_decode_steps
        order = sorted(
            range(count),
            key=lambda i: (
                default_budget if max_decode_steps[i] is None else int(max_decode_steps[i]),
                len(texts[i]),
            ),
        )
        out: list[MingGenerationResult | None] = [None] * count
        for start in range(0, count, batch_size):
            bucket = order[start : start + batch_size]
            bucket_results = self.model.generate_speech_batch(
                self.model.tokenizer,
                [texts[i] for i in bucket],
                None,
                instruction=request_template.instruction,
                prepared_reference=prepared_reference,
                target_language=request_template.target_language,
                include_target_language=request_template.include_target_language,
                speaker_slot=speaker_slot,
                speaker_count=speaker_count,
                assistant_instruction=request_template.assistant_instruction,
                mute_speaker=(cond == "masked_speaker"),
                decode_alignment_override=decode_alignment_override,
                seeds=[seeds[i] for i in bucket],
                cfg_scale=cfg_scale,
                flow_steps=flow_steps,
                sigma=sigma,
                temperature=temperature,
                min_decode_steps=min_decode_steps,
                max_decode_steps=[max_decode_steps[i] for i in bucket],
                stop_threshold=stop_threshold,
            )
            for idx, res in zip(bucket, bucket_results, strict=True):
                res.campplus_speaker_rows = campplus_rows
                out[idx] = res
        return [item for item in out if item is not None]

    def _podcast_decode_alignment(self) -> str:
        alignment = self.model.config.tts.task_decode_alignment.get("podcast")
        if alignment not in {"old_shift", "unshifted"}:
            raise RuntimeError(
                "Podcast requires task_decode_alignment.podcast in config.json"
            )
        return alignment

    def synthesize(
        self,
        text: str,
        *,
        task: str,
        reference_audio: ReferenceInput | None = None,
        reference_text: str | Sequence[str] | None = None,
        reference_sample_rate: int | None = None,
        target_language: str | None = None,
        instruction: str | None = None,
        dialect: str | None = None,
        emotion: str | None = None,
        style: str | None = None,
        speed: str | None = None,
        pitch: str | None = None,
        volume: str | None = None,
        ip: str | None = None,
        seed: int | None = None,
        cfg_scale: float = FORMAL_CFG,
        flow_steps: int = FORMAL_FLOW_STEPS,
        sigma: float = FORMAL_SIGMA,
        temperature: float = FORMAL_TEMPERATURE,
        min_decode_steps: int | None = None,
        max_decode_steps: int | None = None,
        stop_threshold: float | None = None,
        min_generation_frames: int | None = None,
        max_generation_frames: int | None = None,
        max_length: int = 24,
        raw_text: bool = False,
        trim_silence: bool = True,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> MingTTSOutput:
        """Synthesize speech for any of the 10 Ming-3.0-tts-tiny tasks.

        When long text splits into multiple semantic fragments, fragments decode
        in parallel batches (for ``voice_design`` / ``freeform``, fragment 0
        establishes the voice anchor first and remaining fragments batch-decode
        against that anchor).
        """
        if not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        request, prepared_ref = self._resolve_request_with_reference(
            task=task,
            text=text,
            reference_audio=reference_audio,
            reference_text=reference_text,
            reference_sample_rate=reference_sample_rate,
            target_language=target_language,
            instruction=instruction,
            dialect=dialect,
            emotion=emotion,
            style=style,
            speed=speed,
            pitch=pitch,
            volume=volume,
            ip=ip,
        )
        resolved_seed = resolve_generation_seed(request.task, seed)
        if not raw_text:
            request = self._prepare_request_text(request)

        fragments = (
            [request.text]
            if raw_text or request.task == "podcast"
            else split_text(request.text, max_length)
        )

        decode_alignment_override: str | None = None
        if request.task == "podcast":
            if min_decode_steps is not None or max_decode_steps is not None:
                raise ValueError(
                    "Podcast uses min_generation_frames/max_generation_frames; "
                    "do not pass decode-step bounds directly"
                )
            if (min_generation_frames is None) != (max_generation_frames is None):
                raise ValueError(
                    "min_generation_frames and max_generation_frames must be paired"
                )
            if min_generation_frames is None:
                min_generation_frames, max_generation_frames = (
                    podcast_generation_frame_bounds(request.text)
                )
            assert max_generation_frames is not None
            min_decode_steps, max_decode_steps = podcast_frame_bounds_to_decode_steps(
                min_generation_frames,
                max_generation_frames,
                self.model.config.tts.patch_size,
            )
            decode_alignment_override = self._podcast_decode_alignment()
        elif min_generation_frames is not None or max_generation_frames is not None:
            raise ValueError("generation-frame bounds are only valid for Podcast")

        frag_sr: int | None = (
            None if reference_sample_rate is None else int(reference_sample_rate)
        )
        segments: list[MingGenerationResult] = []
        waveforms_np: list[np.ndarray] = []

        if len(fragments) == 1:
            result = self._run_fragment(
                replace(request, text=fragments[0]),
                prepared_reference=prepared_ref,
                reference_sample_rate=frag_sr,
                decode_alignment_override=decode_alignment_override,
                seed=resolved_seed,
                cfg_scale=cfg_scale,
                flow_steps=flow_steps,
                sigma=sigma,
                temperature=temperature,
                min_decode_steps=min_decode_steps,
                max_decode_steps=max_decode_steps,
                stop_threshold=stop_threshold,
            )
            wav_np = np.asarray(result.waveform, dtype=np.float32).reshape(-1)
            if trim_silence:
                wav_np = trim_trailing_silence(wav_np, self.sample_rate)
                result.waveform = mx.array(wav_np[None, :], dtype=mx.float32)
            segments.append(result)
            waveforms_np.append(wav_np)
        elif request.task in {"voice_design", "freeform"} and request.conditioning == "masked_speaker":
            # Generate fragment 0 first to lock speaker & room tone, then batch fragments 1..N.
            first_result = self._run_fragment(
                replace(request, text=fragments[0]),
                prepared_reference=None,
                reference_sample_rate=frag_sr,
                decode_alignment_override=decode_alignment_override,
                seed=resolved_seed,
                cfg_scale=cfg_scale,
                flow_steps=flow_steps,
                sigma=sigma,
                temperature=temperature,
                min_decode_steps=min_decode_steps,
                max_decode_steps=max_decode_steps,
                stop_threshold=stop_threshold,
            )
            first_wav = np.asarray(first_result.waveform, dtype=np.float32).reshape(-1)
            if trim_silence:
                first_wav = trim_trailing_silence(first_wav, self.sample_rate)
                first_result.waveform = mx.array(first_wav[None, :], dtype=mx.float32)
            segments.append(first_result)
            waveforms_np.append(first_wav)

            anchor_ref = self.prepare_reference(
                first_wav,
                reference_text=fragments[0],
                reference_sample_rate=self.sample_rate,
                seed=resolved_seed,
            )
            rest_template = replace(
                request,
                prompt_audio=None,
                prompt_text=fragments[0],
                conditioning="prompt_latent",
            )
            rest_results = self._run_fragment_batch(
                rest_template,
                fragments[1:],
                prepared_reference=anchor_ref,
                decode_alignment_override=decode_alignment_override,
                seeds=[resolved_seed] * (len(fragments) - 1),
                cfg_scale=cfg_scale,
                flow_steps=flow_steps,
                sigma=sigma,
                temperature=temperature,
                min_decode_steps=min_decode_steps,
                max_decode_steps=[max_decode_steps] * (len(fragments) - 1),
                stop_threshold=stop_threshold,
                batch_size=int(batch_size),
            )
            for res in rest_results:
                wav_np = np.asarray(res.waveform, dtype=np.float32).reshape(-1)
                if trim_silence:
                    wav_np = trim_trailing_silence(wav_np, self.sample_rate)
                    res.waveform = mx.array(wav_np[None, :], dtype=mx.float32)
                segments.append(res)
                waveforms_np.append(wav_np)
        else:
            baked_ref = self._materialize_reference(
                request,
                prepared_reference=prepared_ref,
                reference_sample_rate=frag_sr,
                seed=resolved_seed,
            )
            batch_results = self._run_fragment_batch(
                request,
                fragments,
                prepared_reference=baked_ref,
                decode_alignment_override=decode_alignment_override,
                seeds=[resolved_seed] * len(fragments),
                cfg_scale=cfg_scale,
                flow_steps=flow_steps,
                sigma=sigma,
                temperature=temperature,
                min_decode_steps=min_decode_steps,
                max_decode_steps=[max_decode_steps] * len(fragments),
                stop_threshold=stop_threshold,
                batch_size=int(batch_size),
            )
            for res in batch_results:
                wav_np = np.asarray(res.waveform, dtype=np.float32).reshape(-1)
                if trim_silence:
                    wav_np = trim_trailing_silence(wav_np, self.sample_rate)
                    res.waveform = mx.array(wav_np[None, :], dtype=mx.float32)
                segments.append(res)
                waveforms_np.append(wav_np)

        joined_np = (
            waveforms_np[0] if len(waveforms_np) == 1 else np.concatenate(waveforms_np, axis=0)
        )
        joined_latents = (
            segments[0].latents
            if len(segments) == 1
            else mx.concatenate([seg.latents for seg in segments], axis=1)
        )
        all_stops = [p for seg in segments for p in seg.stop_probabilities]
        stopped_all = all(seg.stopped for seg in segments)
        return MingTTSOutput(
            waveform=mx.array(joined_np, dtype=mx.float32),
            sample_rate=self.sample_rate,
            latents=joined_latents,
            stop_probabilities=all_stops,
            stopped=stopped_all,
            task=request.task,
            prompt_token_count=sum(seg.prompt_token_count for seg in segments),
            prompt_latent_steps=sum(seg.prompt_latent_steps for seg in segments),
            segments=segments,
        )

    def synthesize_batch(
        self,
        texts: Sequence[str],
        *,
        task: str,
        reference_audio: ReferenceInput | None = None,
        reference_text: str | Sequence[str] | None = None,
        reference_sample_rate: int | None = None,
        target_language: str | None = None,
        instruction: str | None = None,
        dialect: str | None = None,
        emotion: str | None = None,
        style: str | None = None,
        speed: str | None = None,
        pitch: str | None = None,
        volume: str | None = None,
        ip: str | None = None,
        seed: int | None = None,
        seeds: Sequence[int] | None = None,
        cfg_scale: float = FORMAL_CFG,
        flow_steps: int = FORMAL_FLOW_STEPS,
        sigma: float = FORMAL_SIGMA,
        temperature: float = FORMAL_TEMPERATURE,
        min_decode_steps: int | None = None,
        max_decode_steps: int | Sequence[int | None] | None = None,
        stop_threshold: float | None = None,
        min_generation_frames: int | Sequence[int | None] | None = None,
        max_generation_frames: int | Sequence[int | None] | None = None,
        raw_text: bool = False,
        trim_silence: bool = True,
        batch_size: int = DEFAULT_BATCH_SIZE,
        anchor_first: bool | None = None,
    ) -> list[MingTTSOutput]:
        """Synthesize a batch of independent utterances in input order.

        Each input string produces exactly one output clip (no implicit
        re-splitting). When ``seeds`` is omitted, every item draws from its own
        independent RNG initialized with the same ``seed`` so re-generating any
        single utterance alone matches its batched output. For reference-free
        ``voice_design`` / ``freeform``, ``anchor_first`` defaults to ``True``:
        item 0 generates first, locks into an in-RAM :class:`MingReference`, and
        items ``1..N-1`` decode in parallel batches against that anchor.
        """
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of strings, not a single string")
        text_list = list(texts)
        if not text_list:
            return []
        if not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

        count = len(text_list)
        canonical_task = normalize_task(task)
        resolved_seed = resolve_generation_seed(canonical_task, seed)
        if seeds is not None:
            if len(seeds) != count:
                raise ValueError(f"seeds length ({len(seeds)}) must match texts ({count})")
            item_seeds = [int(s) for s in seeds]
        else:
            item_seeds = [resolved_seed] * count

        # Resolve per-item task requests and prepare text without re-splitting.
        resolved_requests: list[ResolvedTaskRequest] = []
        prepared_ref: MingReference | None = None
        for idx, item_text in enumerate(text_list):
            if not isinstance(item_text, str) or not item_text.strip():
                raise ValueError(f"texts[{idx}] must be a non-empty string")
            req, ref_i = self._resolve_request_with_reference(
                task=canonical_task,
                text=item_text,
                reference_audio=reference_audio,
                reference_text=reference_text,
                reference_sample_rate=reference_sample_rate,
                target_language=target_language,
                instruction=instruction,
                dialect=dialect,
                emotion=emotion,
                style=style,
                speed=speed,
                pitch=pitch,
                volume=volume,
                ip=ip,
            )
            if not raw_text:
                req = self._prepare_request_text(req)
            resolved_requests.append(req)
            if idx == 0:
                prepared_ref = ref_i

        template = resolved_requests[0]
        prepared_texts = [req.text for req in resolved_requests]

        # Validate anchor_first semantics.
        if anchor_first is None:
            use_anchor = (
                canonical_task in {"voice_design", "freeform"}
                and template.conditioning == "masked_speaker"
                and count > 1
            )
        else:
            use_anchor = bool(anchor_first)
            if use_anchor:
                if reference_audio is not None:
                    raise ValueError(
                        "anchor_first cannot be combined with reference_audio; "
                        "the reference already anchors the batch"
                    )
                if canonical_task not in _ANCHORABLE_TASKS:
                    raise ValueError(
                        "anchor_first is only supported for reference-free tasks "
                        f"({sorted(_ANCHORABLE_TASKS)}), got {canonical_task!r}"
                    )

        decode_alignment_override: str | None = None
        per_item_max_steps: list[int | None]
        per_item_min_steps: int | None = min_decode_steps

        if canonical_task == "podcast":
            if min_decode_steps is not None or max_decode_steps is not None:
                raise ValueError(
                    "Podcast uses min_generation_frames/max_generation_frames; "
                    "do not pass decode-step bounds directly"
                )
            mins = _expand_per_item(min_generation_frames, count, "min_generation_frames")
            maxs = _expand_per_item(max_generation_frames, count, "max_generation_frames")
            per_item_max_steps = []
            resolved_mins: list[int] = []
            for idx, (min_f, max_f) in enumerate(zip(mins, maxs, strict=True)):
                if (min_f is None) != (max_f is None):
                    raise ValueError(
                        "min_generation_frames and max_generation_frames must be paired"
                    )
                if min_f is None:
                    min_f, max_f = podcast_generation_frame_bounds(prepared_texts[idx])
                assert max_f is not None
                min_s, max_s = podcast_frame_bounds_to_decode_steps(
                    min_f, max_f, self.model.config.tts.patch_size
                )
                resolved_mins.append(min_s)
                per_item_max_steps.append(max_s)
            if len(set(resolved_mins)) > 1:
                # Podcast scripts with different turn counts have different min_decode_steps;
                # run each distinct min_steps group in its own sub-batch cleanly.
                per_item_min_steps = None
            else:
                per_item_min_steps = resolved_mins[0]
            decode_alignment_override = self._podcast_decode_alignment()
        else:
            if min_generation_frames is not None or max_generation_frames is not None:
                raise ValueError("generation-frame bounds are only valid for Podcast")
            per_item_max_steps = _expand_per_item(max_decode_steps, count, "max_decode_steps")
            resolved_mins = []

        def _wrap(res: MingGenerationResult) -> MingTTSOutput:
            wav_np = np.asarray(res.waveform, dtype=np.float32).reshape(-1)
            if trim_silence:
                wav_np = trim_trailing_silence(wav_np, self.sample_rate)
                res.waveform = mx.array(wav_np[None, :], dtype=mx.float32)
            return MingTTSOutput(
                waveform=mx.array(wav_np, dtype=mx.float32),
                sample_rate=self.sample_rate,
                latents=res.latents,
                stop_probabilities=list(res.stop_probabilities),
                stopped=res.stopped,
                task=canonical_task,
                prompt_token_count=res.prompt_token_count,
                prompt_latent_steps=res.prompt_latent_steps,
                segments=[res],
            )

        if use_anchor and count > 1:
            first_res = self._run_fragment(
                resolved_requests[0],
                prepared_reference=None,
                reference_sample_rate=None,
                decode_alignment_override=decode_alignment_override,
                seed=item_seeds[0],
                cfg_scale=cfg_scale,
                flow_steps=flow_steps,
                sigma=sigma,
                temperature=temperature,
                min_decode_steps=per_item_min_steps,
                max_decode_steps=per_item_max_steps[0],
                stop_threshold=stop_threshold,
            )
            first_out = _wrap(first_res)
            anchor_wav = np.asarray(first_out.waveform, dtype=np.float32).reshape(-1)
            anchor_ref = self.prepare_reference(
                anchor_wav,
                reference_text=prepared_texts[0],
                reference_sample_rate=self.sample_rate,
                seed=item_seeds[0],
            )
            rest_template = replace(
                template,
                prompt_audio=None,
                prompt_text=prepared_texts[0],
                conditioning="prompt_latent",
            )
            rest_res = self._run_fragment_batch(
                rest_template,
                prepared_texts[1:],
                prepared_reference=anchor_ref,
                decode_alignment_override=decode_alignment_override,
                seeds=item_seeds[1:],
                cfg_scale=cfg_scale,
                flow_steps=flow_steps,
                sigma=sigma,
                temperature=temperature,
                min_decode_steps=per_item_min_steps,
                max_decode_steps=per_item_max_steps[1:],
                stop_threshold=stop_threshold,
                batch_size=int(batch_size),
            )
            return [first_out, *(_wrap(res) for res in rest_res)]

        baked_ref = self._materialize_reference(
            template,
            prepared_reference=prepared_ref,
            reference_sample_rate=reference_sample_rate,
            seed=item_seeds[0],
        )

        # Podcast scripts with varying min_decode_steps partition by min_steps cleanly.
        if canonical_task == "podcast" and per_item_min_steps is None:
            outputs: list[MingTTSOutput | None] = [None] * count
            groups: dict[int, list[int]] = {}
            for idx, min_s in enumerate(resolved_mins):
                groups.setdefault(min_s, []).append(idx)
            for min_s, indices in groups.items():
                group_res = self._run_fragment_batch(
                    template,
                    [prepared_texts[i] for i in indices],
                    prepared_reference=baked_ref,
                    decode_alignment_override=decode_alignment_override,
                    seeds=[item_seeds[i] for i in indices],
                    cfg_scale=cfg_scale,
                    flow_steps=flow_steps,
                    sigma=sigma,
                    temperature=temperature,
                    min_decode_steps=min_s,
                    max_decode_steps=[per_item_max_steps[i] for i in indices],
                    stop_threshold=stop_threshold,
                    batch_size=int(batch_size),
                )
                for idx, res in zip(indices, group_res, strict=True):
                    outputs[idx] = _wrap(res)
            return [item for item in outputs if item is not None]

        batch_res = self._run_fragment_batch(
            template,
            prepared_texts,
            prepared_reference=baked_ref,
            decode_alignment_override=decode_alignment_override,
            seeds=item_seeds,
            cfg_scale=cfg_scale,
            flow_steps=flow_steps,
            sigma=sigma,
            temperature=temperature,
            min_decode_steps=per_item_min_steps,
            max_decode_steps=per_item_max_steps,
            stop_threshold=stop_threshold,
            batch_size=int(batch_size),
        )
        return [_wrap(res) for res in batch_res]


__all__ = [
    "AudioInput",
    "DEFAULT_BATCH_SIZE",
    "FinishReason",
    "MingReference",
    "MingTTSOutput",
    "MingTTSRuntime",
    "ReferenceInput",
]
