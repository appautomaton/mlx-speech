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
# Upstream ``reference_first``: a text in these tasks that splits into several
# fragments uses its own first fragment as the reference for the rest.
_REFERENCE_FIRST_TASKS = frozenset({"voice_design", "freeform"})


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

    def _trim_result(self, result: MingGenerationResult, trim_silence: bool) -> MingGenerationResult:
        if trim_silence:
            wav = np.asarray(result.waveform, dtype=np.float32).reshape(-1)
            wav = trim_trailing_silence(wav, self.sample_rate)
            result.waveform = mx.array(wav[None, :], dtype=mx.float32)
        return result

    def _join_segments(
        self, segments: Sequence[MingGenerationResult], *, task: str
    ) -> MingTTSOutput:
        waves = [np.asarray(seg.waveform, dtype=np.float32).reshape(-1) for seg in segments]
        return MingTTSOutput(
            waveform=mx.array(
                waves[0] if len(waves) == 1 else np.concatenate(waves), dtype=mx.float32
            ),
            sample_rate=self.sample_rate,
            latents=(
                segments[0].latents
                if len(segments) == 1
                else mx.concatenate([seg.latents for seg in segments], axis=1)
            ),
            stop_probabilities=[p for seg in segments for p in seg.stop_probabilities],
            stopped=all(seg.stopped for seg in segments),
            task=task,
            prompt_token_count=sum(seg.prompt_token_count for seg in segments),
            prompt_latent_steps=sum(seg.prompt_latent_steps for seg in segments),
            segments=list(segments),
        )

    def _decode_fragments(
        self,
        request: ResolvedTaskRequest,
        jobs: Sequence[tuple[str, int]],
        *,
        prepared_reference: MingReference | None,
        reference_sample_rate: int | None,
        decode_alignment_override: str | None,
        item_seeds: Sequence[int],
        item_min_steps: Sequence[int | None],
        item_max_steps: Sequence[int | None],
        cfg_scale: float,
        flow_steps: int,
        sigma: float,
        temperature: float,
        stop_threshold: float | None,
        trim_silence: bool,
        batch_size: int,
    ) -> list[MingGenerationResult]:
        """Decode ``(fragment text, owning item)`` jobs that share one request and voice."""
        if len(jobs) == 1:
            text, item = jobs[0]
            result = self._run_fragment(
                replace(request, text=text),
                prepared_reference=prepared_reference,
                reference_sample_rate=reference_sample_rate,
                decode_alignment_override=decode_alignment_override,
                seed=item_seeds[item],
                cfg_scale=cfg_scale,
                flow_steps=flow_steps,
                sigma=sigma,
                temperature=temperature,
                min_decode_steps=item_min_steps[item],
                max_decode_steps=item_max_steps[item],
                stop_threshold=stop_threshold,
            )
            return [self._trim_result(result, trim_silence)]

        reference = self._materialize_reference(
            request,
            prepared_reference=prepared_reference,
            reference_sample_rate=reference_sample_rate,
            seed=item_seeds[jobs[0][1]],
        )
        # One decode loop needs one minimum length; only Podcast texts differ here.
        groups: dict[int | None, list[int]] = {}
        for index, (_, item) in enumerate(jobs):
            groups.setdefault(item_min_steps[item], []).append(index)
        out: list[MingGenerationResult | None] = [None] * len(jobs)
        for min_steps, indices in groups.items():
            decoded = self._run_fragment_batch(
                request,
                [jobs[i][0] for i in indices],
                prepared_reference=reference,
                decode_alignment_override=decode_alignment_override,
                seeds=[item_seeds[jobs[i][1]] for i in indices],
                cfg_scale=cfg_scale,
                flow_steps=flow_steps,
                sigma=sigma,
                temperature=temperature,
                min_decode_steps=min_steps,
                max_decode_steps=[item_max_steps[jobs[i][1]] for i in indices],
                stop_threshold=stop_threshold,
                batch_size=batch_size,
            )
            for index, result in zip(indices, decoded, strict=True):
                out[index] = self._trim_result(result, trim_silence)
        return [result for result in out if result is not None]

    def _synthesize_items(
        self,
        template: ResolvedTaskRequest,
        item_texts: Sequence[str],
        *,
        split: bool,
        max_length: int,
        prepared_reference: MingReference | None,
        reference_sample_rate: int | None,
        decode_alignment_override: str | None,
        item_seeds: Sequence[int],
        item_min_steps: Sequence[int | None],
        item_max_steps: Sequence[int | None],
        cfg_scale: float,
        flow_steps: int,
        sigma: float,
        temperature: float,
        stop_threshold: float | None,
        trim_silence: bool,
        batch_size: int,
    ) -> list[MingTTSOutput]:
        """Run upstream ``MingTinyTTS.generate`` on every text, batching across fragments.

        Upstream splits a text into fragments that share its request and seed
        and never read one another, so the fragments of every text decode
        together. For ``voice_design`` and ``freeform``, a text with several
        fragments references its own first fragment, trimmed, for the rest
        (upstream ``reference_first``); those fragments decode in a second round.
        """
        fragments = [split_text(text, max_length) if split else [text] for text in item_texts]
        reference_first = template.task in _REFERENCE_FIRST_TASKS
        results: list[list[MingGenerationResult]] = [[] for _ in fragments]
        decode_options = dict(
            decode_alignment_override=decode_alignment_override,
            item_seeds=item_seeds,
            item_min_steps=item_min_steps,
            item_max_steps=item_max_steps,
            cfg_scale=cfg_scale,
            flow_steps=flow_steps,
            sigma=sigma,
            temperature=temperature,
            stop_threshold=stop_threshold,
            trim_silence=trim_silence,
            batch_size=batch_size,
        )

        first_round = [
            (text, item)
            for item, texts in enumerate(fragments)
            for text in (texts[:1] if reference_first else texts)
        ]
        decoded = self._decode_fragments(
            template,
            first_round,
            prepared_reference=prepared_reference,
            reference_sample_rate=reference_sample_rate,
            **decode_options,
        )
        for (_, item), result in zip(first_round, decoded, strict=True):
            results[item].append(result)

        if reference_first:
            for item, texts in enumerate(fragments):
                if len(texts) < 2:
                    continue
                first = np.asarray(results[item][0].waveform, dtype=np.float32).reshape(-1)
                reference = self.prepare_reference(
                    first,
                    reference_text=texts[0],
                    reference_sample_rate=self.sample_rate,
                    seed=item_seeds[item],
                )
                results[item].extend(
                    self._decode_fragments(
                        replace(
                            template,
                            prompt_audio=None,
                            prompt_text=texts[0],
                            conditioning="prompt_latent",
                        ),
                        [(text, item) for text in texts[1:]],
                        prepared_reference=reference,
                        reference_sample_rate=None,
                        **decode_options,
                    )
                )

        return [self._join_segments(segments, task=template.task) for segments in results]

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

        Follows upstream ``MingTinyTTS.generate``: the text is prepared, split
        at punctuation into fragments of about ``max_length`` semantic units,
        each fragment decodes with the same request and seed, and the trimmed
        fragments are joined. Fragments decode together, ``batch_size`` at a
        time. ``max_decode_steps`` caps each fragment, not the whole text.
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

        return self._synthesize_items(
            request,
            [request.text],
            split=not raw_text and request.task != "podcast",
            max_length=max_length,
            prepared_reference=prepared_ref,
            reference_sample_rate=(
                None if reference_sample_rate is None else int(reference_sample_rate)
            ),
            decode_alignment_override=decode_alignment_override,
            item_seeds=[resolved_seed],
            item_min_steps=[min_decode_steps],
            item_max_steps=[max_decode_steps],
            cfg_scale=cfg_scale,
            flow_steps=flow_steps,
            sigma=sigma,
            temperature=temperature,
            stop_threshold=stop_threshold,
            trim_silence=trim_silence,
            batch_size=int(batch_size),
        )[0]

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
        max_decode_steps: int | None = None,
        stop_threshold: float | None = None,
        min_generation_frames: int | Sequence[int | None] | None = None,
        max_generation_frames: int | Sequence[int | None] | None = None,
        max_length: int = 24,
        raw_text: bool = False,
        trim_silence: bool = True,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> list[MingTTSOutput]:
        """Synthesize several texts with one task and voice, returning one clip per text.

        Every text goes through exactly what :meth:`synthesize` does to it:
        preparation, ``split_text(max_length)``, per-fragment decoding with the
        text's seed, trimming, and joining. Batching only decodes the fragments
        of all texts together, ``batch_size`` at a time, so with a shared seed
        ``synthesize_batch(texts)[i]`` matches ``synthesize(texts[i])``.
        ``seeds`` gives each text its own seed; by default every text uses
        ``seed``. ``max_decode_steps`` caps each fragment, as upstream does.
        """
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of strings, not a single string")
        text_list = list(texts)
        if not text_list:
            return []
        if not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        if max_decode_steps is not None and (
            not isinstance(max_decode_steps, Integral) or isinstance(max_decode_steps, bool)
        ):
            raise TypeError(
                "max_decode_steps caps every fragment of every text; pass one int or None"
            )

        count = len(text_list)
        canonical_task = normalize_task(task)
        resolved_seed = resolve_generation_seed(canonical_task, seed)
        if seeds is not None:
            if len(seeds) != count:
                raise ValueError(f"seeds length ({len(seeds)}) must match texts ({count})")
            item_seeds = [int(s) for s in seeds]
        else:
            item_seeds = [resolved_seed] * count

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
        prepared_texts = [req.text for req in resolved_requests]

        decode_alignment_override: str | None = None
        item_min_steps: list[int | None]
        item_max_steps: list[int | None]
        if canonical_task == "podcast":
            if min_decode_steps is not None or max_decode_steps is not None:
                raise ValueError(
                    "Podcast uses min_generation_frames/max_generation_frames; "
                    "do not pass decode-step bounds directly"
                )
            mins = _expand_per_item(min_generation_frames, count, "min_generation_frames")
            maxs = _expand_per_item(max_generation_frames, count, "max_generation_frames")
            item_min_steps, item_max_steps = [], []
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
                item_min_steps.append(min_s)
                item_max_steps.append(max_s)
            decode_alignment_override = self._podcast_decode_alignment()
        else:
            if min_generation_frames is not None or max_generation_frames is not None:
                raise ValueError("generation-frame bounds are only valid for Podcast")
            item_min_steps = [min_decode_steps] * count
            item_max_steps = [None if max_decode_steps is None else int(max_decode_steps)] * count

        return self._synthesize_items(
            resolved_requests[0],
            prepared_texts,
            split=not raw_text and canonical_task != "podcast",
            max_length=max_length,
            prepared_reference=prepared_ref,
            reference_sample_rate=(
                None if reference_sample_rate is None else int(reference_sample_rate)
            ),
            decode_alignment_override=decode_alignment_override,
            item_seeds=item_seeds,
            item_min_steps=item_min_steps,
            item_max_steps=item_max_steps,
            cfg_scale=cfg_scale,
            flow_steps=flow_steps,
            sigma=sigma,
            temperature=temperature,
            stop_threshold=stop_threshold,
            trim_silence=trim_silence,
            batch_size=int(batch_size),
        )

__all__ = [
    "AudioInput",
    "DEFAULT_BATCH_SIZE",
    "FinishReason",
    "MingReference",
    "MingTTSOutput",
    "MingTTSRuntime",
    "ReferenceInput",
]
