"""Top-level pure-MLX Ming-3.0-tts-tiny model (backbone, AudioVAE, Flow/DiT, heads, CAM++)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Literal

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .audio_vae import MingAudioVAE
from .backbone import BailingMoeV3Model, LayerCache
from .checkpoint import iter_upstream_weights
from .config import MingTTSConfig
from .flow import MingAggregator, MingFlowHead
from .prompt import (
    FORMAL_CFG,
    FORMAL_FLOW_STEPS,
    FORMAL_SEED,
    FORMAL_SIGMA,
    FORMAL_TEMPERATURE,
    MingTokenizer,
    OLD_SHIFT_DECODE_ALIGNMENT,
    UNSHIFTED_DECODE_ALIGNMENT,
    build_multispeaker_prompt_ids,
    build_tts_prompt_ids,
)
from .speaker import MingSpeakerEncoder

FinishReason = Literal["eos", "length"]
_COMPACT_FINISHED_FRACTION = 0.25
_CLEAR_CACHE_STEPS = 64
_PREFILL_TOKEN_BUDGET = 4096
_PREFILL_CHUNK_SIZE = 128
_VAE_EVAL_GROUP = 8


@dataclass(frozen=True)
class MingReference:
    """Pre-encoded voice reference reused across Ming-3.0-tts-tiny generations.

    Holds the CAM++ speaker embedding (``[S, 192]``) and, when a transcript is
    supplied, the deterministic AudioVAE prompt latents, 8-layer Aggregator
    hidden states, and trailing flow ``latent_history`` so every utterance and
    batch continues from the exact same acoustic state without re-encoding.
    """

    speaker_embedding: mx.array
    prompt_text: str | None = None
    prompt_latent: mx.array | None = None
    prompt_hidden: mx.array | None = None
    latent_history: mx.array | None = None
    speaker_count: int = 1


@dataclass
class MingGenerationResult:
    waveform: mx.array
    latents: mx.array
    stop_probabilities: list[float]
    stopped: bool
    prompt_token_count: int
    prompt_latent_steps: int
    speaker_slot_count: int = 0
    campplus_speaker_rows: int = 0

    @property
    def finish_reason(self) -> FinishReason:
        return "eos" if self.stopped else "length"

    @property
    def num_frames(self) -> int:
        return int(self.latents.shape[1])


def _cache_arrays(cache: Sequence[LayerCache]) -> list[mx.array]:
    arrays: list[mx.array] = []
    for layer_cache in cache:
        arrays.extend(layer_cache.arrays())
    return arrays


def _compact_batch(
    keep: list[int],
    *,
    active: list[int],
    pads_list: list[int],
    cache: Sequence[LayerCache],
    state_tensor: mx.array,
    latent_history: mx.array,
    rng_keys: mx.array,
) -> tuple[list[int], list[int], mx.array | None, mx.array, mx.array, mx.array]:
    rows = mx.array(keep, dtype=mx.int32)
    for layer_cache in cache:
        layer_cache.select_rows(rows)
    next_active = [active[row] for row in keep]
    next_pads = [pads_list[row] for row in keep]
    next_pad_rows = mx.array(next_pads, dtype=mx.int32) if any(next_pads) else None
    return (
        next_active,
        next_pads,
        next_pad_rows,
        state_tensor[rows],
        latent_history[rows],
        rng_keys[rows],
    )


def _resolve_batch_budgets(
    max_decode_steps: int | Sequence[int | None] | None,
    *,
    batch_count: int,
    default_max: int,
    min_steps: int,
) -> list[int]:
    if max_decode_steps is None:
        budgets = [default_max] * batch_count
    elif isinstance(max_decode_steps, Integral) and not isinstance(max_decode_steps, bool):
        budgets = [int(max_decode_steps)] * batch_count
    elif isinstance(max_decode_steps, Sequence) and not isinstance(
        max_decode_steps, (str, bytes)
    ):
        if len(max_decode_steps) != batch_count:
            raise ValueError(
                f"max_decode_steps sequence length ({len(max_decode_steps)}) "
                f"must match batch size ({batch_count})"
            )
        budgets = [
            default_max if step is None else int(step)
            for step in max_decode_steps
        ]
    else:
        raise TypeError("max_decode_steps must be an int, a sequence of ints, or None")

    for budget in budgets:
        if budget < 1:
            raise ValueError(f"max_decode_steps must be positive, got {budget}")
        if not 0 <= min_steps <= budget:
            raise ValueError(f"min_decode_steps={min_steps} must lie in [0, {budget}]")
    return budgets


class MingTTSModel(nn.Module):
    """Complete pure-MLX Ming-3.0-tts-tiny architecture loaded directly from upstream weights."""

    def __init__(self, config: MingTTSConfig):
        super().__init__()
        self.config = config
        self.backbone = BailingMoeV3Model(config.llm)
        self.audio = MingAudioVAE(config.audio)
        self.aggregator = MingAggregator(config.aggregator, config.llm.hidden_size)
        self.flow = MingFlowHead(config.flow, config.llm.hidden_size)
        self.stop_head = nn.Linear(config.llm.hidden_size, 2, bias=True)
        self.spk_head = nn.Linear(
            config.tts.speaker_embedding_dim, config.llm.hidden_size, bias=True
        )
        # Non-parameter runtime components attached by from_dir().
        object.__setattr__(self, "tokenizer", None)
        object.__setattr__(self, "speaker_encoder", None)

    @property
    def sample_rate(self) -> int:
        return self.config.tts.sample_rate

    @classmethod
    def from_dir(
        cls,
        model_dir: str | Path,
        *,
        load_speaker_encoder: bool = True,
    ) -> MingTTSModel:
        root = Path(model_dir).expanduser().resolve()
        config = MingTTSConfig.from_path(root)
        model = cls(config)

        expected_keys = {k for k, _ in tree_flatten(model.parameters())}
        loaded_weights: list[tuple[str, mx.array]] = []
        seen_keys: set[str] = set()
        for key, value in iter_upstream_weights(root, config):
            if key in seen_keys:
                raise ValueError(f"duplicate weight key {key!r} while loading {root}")
            seen_keys.add(key)
            loaded_weights.append((key, value))

        missing = expected_keys - seen_keys
        extra = seen_keys - expected_keys
        if missing or extra:
            raise ValueError(
                f"Ming-3.0-tts-tiny weight key mismatch in {root}: "
                f"{len(missing)} missing (sample: {sorted(missing)[:5]}), "
                f"{len(extra)} extra (sample: {sorted(extra)[:5]})"
            )

        model.load_weights(loaded_weights, strict=True)
        mx.eval(model.parameters())

        tokenizer = MingTokenizer.from_dir(root)
        tokenizer.validate(config.tts, config.llm.eos_token_id)
        object.__setattr__(model, "tokenizer", tokenizer)

        if load_speaker_encoder and config.tts.with_rml:
            campplus_path = root / "campplus.onnx"
            if campplus_path.is_file():
                object.__setattr__(
                    model, "speaker_encoder", MingSpeakerEncoder.from_onnx(campplus_path)
                )
        return model

    def encode_prompt_audio(
        self,
        prompt_waveform: mx.array,
        *,
        rng_key: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Encode aligned 44.1 kHz prompt audio into ``(prompt_latent, prompt_hidden, latent_history)``."""
        if prompt_waveform.ndim == 1:
            prompt_waveform = prompt_waveform[None, :]
        if prompt_waveform.ndim != 2 or int(prompt_waveform.shape[0]) != 1:
            raise ValueError(
                f"prompt_waveform must have shape [samples] or [1, samples], got {prompt_waveform.shape}"
            )
        if int(prompt_waveform.shape[1]) < 1:
            raise ValueError("prompt_waveform must not be empty")

        # Zero-pad the waveform to a multiple of pad_align_samples (3528) so
        # AudioVAE patching never pads hidden states before the CLS aggregator.
        pad_align = self.config.pad_align_samples
        rem = int(prompt_waveform.shape[1]) % pad_align
        if rem:
            prompt_waveform = mx.pad(prompt_waveform, [(0, 0), (0, pad_align - rem)])

        tts_cfg = self.config.tts
        patch_size = tts_cfg.patch_size
        history_size = tts_cfg.history_size
        latent_dim = tts_cfg.latent_dim

        prompt_latent = self.audio.encode_latent(prompt_waveform, rng_key=rng_key)
        prompt_latent_steps = int(prompt_latent.shape[1])
        if prompt_latent_steps % patch_size:
            raise ValueError(
                f"prompt latent length {prompt_latent_steps} is not divisible by patch_size={patch_size}"
            )
        prompt_latent_tokens = prompt_latent_steps // patch_size
        grouped = prompt_latent.reshape(-1, patch_size, latent_dim)
        prompt_hidden = self.aggregator(grouped).reshape(1, prompt_latent_tokens, -1)

        hist_src = prompt_latent.astype(mx.float32)
        if prompt_latent_steps >= history_size:
            latent_history = hist_src[:, -history_size:, :]
        else:
            pad_zeros = mx.zeros(
                (1, history_size - prompt_latent_steps, latent_dim), dtype=mx.float32
            )
            latent_history = mx.concatenate([pad_zeros, hist_src], axis=1)

        mx.eval(prompt_latent, prompt_hidden, latent_history)
        return prompt_latent, prompt_hidden, latent_history

    def _inject_prompt_embeddings(
        self,
        input_ids: list[int],
        *,
        prompt_hidden: mx.array | None,
        prompt_latent_tokens: int,
        speaker_embedding: mx.array | None,
        speaker_positions: list[int],
        rml_enabled: bool,
        multispeaker: bool,
        speaker_count: int | None,
        mute_speaker: bool,
    ) -> mx.array:
        ids_arr = mx.array([input_ids], dtype=mx.int32)
        inputs_embeds = self.backbone.word_embeddings(ids_arr)
        embed_dtype = inputs_embeds.dtype
        hidden_size = int(inputs_embeds.shape[-1])

        if prompt_hidden is not None:
            prompt_start = len(input_ids) - prompt_latent_tokens
            expected_patch = self.config.tts.audio_patch_token_id
            if any(tok != expected_patch for tok in input_ids[prompt_start:]):
                raise RuntimeError("prompt latent placeholders are not at the end of prompt_ids")
            inputs_embeds = mx.concatenate(
                [inputs_embeds[:, :prompt_start, :], prompt_hidden.astype(embed_dtype)],
                axis=1,
            )

        if not rml_enabled:
            if speaker_positions:
                raise RuntimeError("no-speaker-slot prompt unexpectedly has a speaker slot")
            if speaker_embedding is not None:
                raise ValueError("no-speaker-slot inference must not receive speaker_embedding")
            return inputs_embeds

        if not speaker_positions:
            raise RuntimeError("speaker-slot prompt is missing its speaker placeholder")

        speaker_dim = self.config.tts.speaker_embedding_dim
        if multispeaker:
            assert speaker_count is not None
            if speaker_embedding is None:
                raise ValueError("Podcast requires speaker_embedding with one row per speaker")
            if tuple(speaker_embedding.shape) != (speaker_count, speaker_dim):
                raise ValueError(
                    f"Podcast speaker_embedding must have shape ({speaker_count}, {speaker_dim}), "
                    f"got {tuple(speaker_embedding.shape)}"
                )
            if len(speaker_positions) != speaker_count:
                raise RuntimeError("Podcast speaker slot count disagrees with speaker_count")
            projected = self.spk_head(speaker_embedding.astype(embed_dtype))
            # Build updated inputs_embeds cleanly without in-place mutation bugs.
            rows = [inputs_embeds[:, i : i + 1, :] for i in range(len(input_ids))]
            for slot_idx, pos in enumerate(speaker_positions):
                rows[pos] = projected[slot_idx : slot_idx + 1, :][None, :, :]
            return mx.concatenate(rows, axis=1)

        pos = speaker_positions[0]
        if mute_speaker:
            if speaker_embedding is not None:
                raise ValueError("mute_speaker inference must not receive speaker_embedding")
            # Zero projected row AFTER spk_head (non-equivalent to spk_head(0) due to bias).
            replacement = mx.zeros((1, 1, hidden_size), dtype=embed_dtype)
        else:
            if speaker_embedding is None:
                emb = mx.zeros((1, speaker_dim), dtype=embed_dtype)
            else:
                emb = speaker_embedding.astype(embed_dtype)
                if emb.ndim == 1:
                    emb = emb[None, :]
                emb = emb.reshape(emb.shape[0], -1)
                if tuple(emb.shape) != (1, speaker_dim):
                    raise ValueError(
                        f"speaker_embedding must have shape ({speaker_dim},) or (1, {speaker_dim}), "
                        f"got {tuple(emb.shape)}"
                    )
            replacement = self.spk_head(emb)[:, None, :]

        return mx.concatenate(
            [inputs_embeds[:, :pos, :], replacement, inputs_embeds[:, pos + 1 :, :]],
            axis=1,
        )

    def _build_prompt_embeds(
        self,
        tokenizer: MingTokenizer,
        target_text: str,
        *,
        instruction: str | None,
        prompt_text: str | None,
        prompt_hidden: mx.array | None,
        prompt_latent_tokens: int,
        speaker_embedding: mx.array | None,
        speaker_slot: bool | None,
        speaker_count: int | None,
        assistant_instruction: bool,
        target_language: str | None,
        include_target_language: bool | None,
        mute_speaker: bool,
    ) -> tuple[mx.array, int, bool]:
        tts_cfg = self.config.tts
        multispeaker = speaker_count is not None
        if multispeaker:
            assert prompt_text is not None
            prompt_ids, speaker_positions = build_multispeaker_prompt_ids(
                tokenizer,
                target_text,
                tts_cfg,
                speaker_count=speaker_count,
                prompt_text=prompt_text,
                prompt_latent_tokens=prompt_latent_tokens,
                target_language=target_language,
                include_target_language=include_target_language,
            )
        else:
            prompt_ids, speaker_pos = build_tts_prompt_ids(
                tokenizer,
                target_text,
                tts_cfg,
                instruction=instruction,
                prompt_text=prompt_text,
                prompt_latent_tokens=prompt_latent_tokens,
                speaker_slot=speaker_slot,
                assistant_instruction=assistant_instruction,
                target_language=target_language,
                include_target_language=include_target_language,
            )
            speaker_positions = [] if speaker_pos is None else [speaker_pos]

        rml_enabled = tts_cfg.with_rml if speaker_slot is None else bool(speaker_slot)
        inputs_embeds = self._inject_prompt_embeddings(
            prompt_ids,
            prompt_hidden=prompt_hidden,
            prompt_latent_tokens=prompt_latent_tokens,
            speaker_embedding=speaker_embedding,
            speaker_positions=speaker_positions,
            rml_enabled=rml_enabled,
            multispeaker=multispeaker,
            speaker_count=speaker_count,
            mute_speaker=mute_speaker,
        )
        return inputs_embeds, len(prompt_ids), rml_enabled

    def generate_speech(
        self,
        tokenizer: MingTokenizer,
        target_text: str,
        speaker_embedding: mx.array | None,
        *,
        instruction: str | None = None,
        prompt_waveform: mx.array | None = None,
        prompt_text: str | None = None,
        prepared_reference: MingReference | None = None,
        target_language: str | None = None,
        include_target_language: bool | None = None,
        speaker_slot: bool | None = None,
        speaker_count: int | None = None,
        assistant_instruction: bool = False,
        mute_speaker: bool = False,
        decode_alignment_override: str | None = None,
        seed: int = FORMAL_SEED,
        cfg_scale: float = FORMAL_CFG,
        flow_steps: int = FORMAL_FLOW_STEPS,
        sigma: float = FORMAL_SIGMA,
        temperature: float = FORMAL_TEMPERATURE,
        max_decode_steps: int | None = None,
        min_decode_steps: int | None = None,
        stop_threshold: float | None = None,
        return_waveform: bool = True,
    ) -> MingGenerationResult:
        """Run end-to-end Ming-3.0-tts-tiny autoregressive flow decoding and AudioVAE synthesis."""
        if not target_text:
            raise ValueError("target_text must not be empty")
        if cfg_scale < 0:
            raise ValueError("cfg_scale must be non-negative")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if prepared_reference is not None:
            if prompt_waveform is not None or speaker_embedding is not None:
                raise ValueError(
                    "pass either prepared_reference or raw speaker_embedding/prompt_waveform, not both"
                )
            speaker_embedding = prepared_reference.speaker_embedding
            if prompt_text is None:
                prompt_text = prepared_reference.prompt_text
        else:
            if (prompt_waveform is None) != (prompt_text is None):
                raise ValueError("prompt_waveform and prompt_text must be provided together")
            if prompt_text == "":
                raise ValueError("prompt_text must not be empty")
        if mute_speaker and speaker_slot is False:
            raise ValueError("mute_speaker requires an existing speaker slot")

        tts_cfg = self.config.tts
        max_steps = (
            tts_cfg.maximum_decode_steps if max_decode_steps is None else int(max_decode_steps)
        )
        min_steps = (
            tts_cfg.minimum_decode_steps if min_decode_steps is None else int(min_decode_steps)
        )
        threshold = tts_cfg.stop_threshold if stop_threshold is None else float(stop_threshold)
        if max_steps < 1:
            raise ValueError("max_decode_steps must be positive")
        if not 0 <= min_steps <= max_steps:
            raise ValueError(f"min_decode_steps={min_steps} must lie in [0, {max_steps}]")

        multispeaker = speaker_count is not None
        if multispeaker:
            if instruction is not None:
                raise ValueError("Podcast must not receive an instruction")
            has_prompt_audio = (
                prepared_reference is not None and prepared_reference.prompt_hidden is not None
            ) or prompt_waveform is not None
            if not has_prompt_audio or prompt_text is None:
                raise ValueError("Podcast requires prompt_waveform and prompt_text")
            if speaker_slot is False or mute_speaker:
                raise ValueError("Podcast requires active RML speaker slots")

        alignment = (
            str(decode_alignment_override)
            if decode_alignment_override is not None
            else tts_cfg.decode_alignment
        )
        if alignment not in {OLD_SHIFT_DECODE_ALIGNMENT, UNSHIFTED_DECODE_ALIGNMENT}:
            raise ValueError(f"unsupported decode_alignment={alignment!r}")
        old_shift = alignment == OLD_SHIFT_DECODE_ALIGNMENT

        rng_key = mx.random.key(int(seed) & 0xFFFFFFFF)
        patch_size = tts_cfg.patch_size
        history_size = tts_cfg.history_size
        latent_dim = tts_cfg.latent_dim

        prompt_latent: mx.array | None = None
        prompt_hidden: mx.array | None = None
        prompt_latent_steps = 0
        prompt_latent_tokens = 0
        latent_history = mx.zeros((1, history_size, latent_dim), dtype=mx.float32)

        if prepared_reference is not None and prepared_reference.prompt_hidden is not None:
            assert (
                prepared_reference.prompt_latent is not None
                and prepared_reference.latent_history is not None
            )
            # Match unbaked generate_speech() RNG progression so prepared and raw
            # references yield identical audio for the same seed.
            rng_key, _ = mx.random.split(rng_key)
            prompt_latent = prepared_reference.prompt_latent
            prompt_hidden = prepared_reference.prompt_hidden
            latent_history = prepared_reference.latent_history
            prompt_latent_steps = int(prompt_latent.shape[1])
            prompt_latent_tokens = int(prompt_hidden.shape[1])
        elif prompt_waveform is not None:
            rng_key, vae_key = mx.random.split(rng_key)
            prompt_latent, prompt_hidden, latent_history = self.encode_prompt_audio(
                prompt_waveform, rng_key=vae_key
            )
            prompt_latent_steps = int(prompt_latent.shape[1])
            prompt_latent_tokens = int(prompt_hidden.shape[1])

        inputs_embeds, prompt_len, rml_enabled = self._build_prompt_embeds(
            tokenizer,
            target_text,
            instruction=instruction,
            prompt_text=prompt_text if prompt_hidden is not None else None,
            prompt_hidden=prompt_hidden,
            prompt_latent_tokens=prompt_latent_tokens,
            speaker_embedding=speaker_embedding,
            speaker_slot=speaker_slot,
            speaker_count=speaker_count,
            assistant_instruction=assistant_instruction,
            target_language=target_language,
            include_target_language=include_target_language,
            mute_speaker=mute_speaker,
        )

        max_pos = self.config.llm.max_position_embeddings
        needed_positions = prompt_len + (max_steps if old_shift else max_steps + 1)
        if needed_positions > max_pos:
            raise ValueError(
                f"prompt length ({prompt_len}) + decode steps ({max_steps}) exceeds "
                f"max_position_embeddings={max_pos}; shorten prompt audio or max_decode_steps"
            )

        cache = self.backbone.make_cache(
            batch_size=1,
            initial_capacity=min(needed_positions + 16, max_pos),
            dtype=inputs_embeds.dtype,
        )
        current_embeds = inputs_embeds
        generated: list[mx.array] = []
        stop_probabilities: list[float] = []
        stopped = False

        decode_iterations = max_steps if old_shift else max_steps + 1
        for step_idx in range(decode_iterations):
            hidden_seq, cache = self.backbone(inputs_embeds=current_embeds, cache=cache)
            hidden = hidden_seq[:, -1:, :]
            generated_steps = len(generated)

            if not old_shift:
                stop_p = float(
                    mx.softmax(self.stop_head(hidden).astype(mx.float32), axis=-1)[0, 0, 1].item()
                )
                stop_probabilities.append(stop_p)
                if generated_steps >= min_steps and stop_p > threshold:
                    stopped = True
                    break
            if generated_steps >= max_steps:
                break

            rng_key, step_key = mx.random.split(rng_key)
            sampled = self.flow.sample(
                hidden,
                latent_history,
                patch_size=patch_size,
                cfg_scale=cfg_scale,
                steps=flow_steps,
                sigma=sigma,
                temperature=temperature,
                rng_key=step_key,
            )

            if old_shift:
                stop_p_arr = mx.softmax(self.stop_head(hidden).astype(mx.float32), axis=-1)[
                    0, 0, 1
                ]
                mx.eval(sampled, stop_p_arr)
                stop_p = float(stop_p_arr.item())
                stop_probabilities.append(stop_p)
            else:
                mx.eval(sampled)
                stop_p = stop_probabilities[-1]

            generated.append(sampled)
            generated_steps = len(generated)
            if old_shift and generated_steps >= min_steps and stop_p > threshold:
                stopped = True
                break

            if step_idx + 1 < decode_iterations:
                current_embeds = self.aggregator(sampled)
                if history_size == patch_size:
                    latent_history = sampled
                else:
                    latent_history = mx.concatenate(
                        [latent_history[:, patch_size:, :], sampled], axis=1
                    )

        if not generated:
            raise RuntimeError("Ming-3.0-tts-tiny generated no audio latents")

        latents = mx.concatenate(generated, axis=1)
        if return_waveform:
            waveform = self.audio.decode_latent(latents).astype(mx.float32)
            mx.eval(waveform)
            if not bool(mx.all(mx.isfinite(waveform)).item()):
                raise FloatingPointError("Ming-3.0-tts-tiny generated non-finite waveform")
        else:
            waveform = mx.zeros((1, 0), dtype=mx.float32)

        return MingGenerationResult(
            waveform=waveform,
            latents=latents,
            stop_probabilities=stop_probabilities,
            stopped=stopped,
            prompt_token_count=prompt_len,
            prompt_latent_steps=prompt_latent_steps,
            speaker_slot_count=(
                speaker_count if speaker_count is not None else int(rml_enabled)
            ),
        )

    def generate_speech_batch(
        self,
        tokenizer: MingTokenizer,
        target_texts: Sequence[str],
        speaker_embedding: mx.array | None,
        *,
        instruction: str | None = None,
        prompt_waveform: mx.array | None = None,
        prompt_text: str | None = None,
        prepared_reference: MingReference | None = None,
        target_language: str | None = None,
        include_target_language: bool | None = None,
        speaker_slot: bool | None = None,
        speaker_count: int | None = None,
        assistant_instruction: bool = False,
        mute_speaker: bool = False,
        decode_alignment_override: str | None = None,
        seeds: Sequence[int] | None = None,
        seed: int = FORMAL_SEED,
        cfg_scale: float = FORMAL_CFG,
        flow_steps: int = FORMAL_FLOW_STEPS,
        sigma: float = FORMAL_SIGMA,
        temperature: float = FORMAL_TEMPERATURE,
        max_decode_steps: int | Sequence[int | None] | None = None,
        min_decode_steps: int | None = None,
        stop_threshold: float | None = None,
        return_waveform: bool = True,
    ) -> list[MingGenerationResult]:
        """Batched pure-MLX prefill + decode across independent utterances sharing voice conditioning.

        Each row carries its own RNG key, frame budget, left-padded KDA/MLA state,
        and independent ``stop_head`` stopping criterion. Completed rows are
        compacted out of the active batch so long stragglers never waste compute
        on finished utterances.
        """
        if isinstance(target_texts, (str, bytes)):
            raise TypeError("target_texts must be a sequence of strings, not a single string")
        texts = list(target_texts)
        if not texts:
            return []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text:
                raise ValueError(f"target_texts[{idx}] must be a non-empty string")
        if cfg_scale < 0:
            raise ValueError("cfg_scale must be non-negative")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if mute_speaker and speaker_slot is False:
            raise ValueError("mute_speaker requires an existing speaker slot")

        batch_count = len(texts)
        if seeds is not None:
            if len(seeds) != batch_count:
                raise ValueError(
                    f"seeds length ({len(seeds)}) must match target_texts ({batch_count})"
                )
            item_seeds = [int(s) for s in seeds]
        else:
            item_seeds = [int(seed)] * batch_count

        if prepared_reference is not None:
            if prompt_waveform is not None or speaker_embedding is not None:
                raise ValueError(
                    "pass either prepared_reference or raw speaker_embedding/prompt_waveform, not both"
                )
            speaker_embedding = prepared_reference.speaker_embedding
            if prompt_text is None:
                prompt_text = prepared_reference.prompt_text
        else:
            if (prompt_waveform is None) != (prompt_text is None):
                raise ValueError("prompt_waveform and prompt_text must be provided together")
            if prompt_text == "":
                raise ValueError("prompt_text must not be empty")

        tts_cfg = self.config.tts
        min_steps = (
            tts_cfg.minimum_decode_steps if min_decode_steps is None else int(min_decode_steps)
        )
        threshold = tts_cfg.stop_threshold if stop_threshold is None else float(stop_threshold)
        item_budgets = _resolve_batch_budgets(
            max_decode_steps,
            batch_count=batch_count,
            default_max=tts_cfg.maximum_decode_steps,
            min_steps=min_steps,
        )

        multispeaker = speaker_count is not None
        if multispeaker:
            if instruction is not None:
                raise ValueError("Podcast must not receive an instruction")
            has_prompt_audio = (
                prepared_reference is not None and prepared_reference.prompt_hidden is not None
            ) or prompt_waveform is not None
            if not has_prompt_audio or prompt_text is None:
                raise ValueError("Podcast requires prompt_waveform and prompt_text")
            if speaker_slot is False or mute_speaker:
                raise ValueError("Podcast requires active RML speaker slots")

        alignment = (
            str(decode_alignment_override)
            if decode_alignment_override is not None
            else tts_cfg.decode_alignment
        )
        if alignment not in {OLD_SHIFT_DECODE_ALIGNMENT, UNSHIFTED_DECODE_ALIGNMENT}:
            raise ValueError(f"unsupported decode_alignment={alignment!r}")
        old_shift = alignment == OLD_SHIFT_DECODE_ALIGNMENT

        patch_size = tts_cfg.patch_size
        history_size = tts_cfg.history_size
        latent_dim = tts_cfg.latent_dim

        # Resolve shared reference acoustic state once for the whole batch and
        # synchronize RNG state with generate_speech() for exact B=1 parity.
        prompt_hidden: mx.array | None = None
        prompt_latent_steps = 0
        prompt_latent_tokens = 0
        base_history = mx.zeros((1, history_size, latent_dim), dtype=mx.float32)

        if prepared_reference is not None and prepared_reference.prompt_hidden is not None:
            assert (
                prepared_reference.prompt_latent is not None
                and prepared_reference.latent_history is not None
            )
            prompt_hidden = prepared_reference.prompt_hidden
            base_history = prepared_reference.latent_history
            prompt_latent_steps = int(prepared_reference.prompt_latent.shape[1])
            prompt_latent_tokens = int(prompt_hidden.shape[1])
            rng_keys = mx.stack(
                [mx.random.split(mx.random.key(s & 0xFFFFFFFF))[0] for s in item_seeds]
            )
        elif prompt_waveform is not None:
            _, vae_key = mx.random.split(mx.random.key(item_seeds[0] & 0xFFFFFFFF))
            prompt_latent, prompt_hidden, base_history = self.encode_prompt_audio(
                prompt_waveform, rng_key=vae_key
            )
            prompt_latent_steps = int(prompt_latent.shape[1])
            prompt_latent_tokens = int(prompt_hidden.shape[1])
            rng_keys = mx.stack(
                [mx.random.split(mx.random.key(s & 0xFFFFFFFF))[0] for s in item_seeds]
            )
        else:
            rng_keys = mx.stack([mx.random.key(s & 0xFFFFFFFF) for s in item_seeds])

        # Build per-item prompt embeddings and verify each row's position budget.
        max_pos = self.config.llm.max_position_embeddings
        row_embeds: list[mx.array] = []
        prompt_lengths: list[int] = []
        rml_enabled = tts_cfg.with_rml if speaker_slot is None else bool(speaker_slot)
        for text, budget in zip(texts, item_budgets, strict=True):
            embeds_i, prompt_len, rml_enabled = self._build_prompt_embeds(
                tokenizer,
                text,
                instruction=instruction,
                prompt_text=prompt_text if prompt_hidden is not None else None,
                prompt_hidden=prompt_hidden,
                prompt_latent_tokens=prompt_latent_tokens,
                speaker_embedding=speaker_embedding,
                speaker_slot=speaker_slot,
                speaker_count=speaker_count,
                assistant_instruction=assistant_instruction,
                target_language=target_language,
                include_target_language=include_target_language,
                mute_speaker=mute_speaker,
            )
            needed_i = prompt_len + (budget if old_shift else budget + 1)
            if needed_i > max_pos:
                raise ValueError(
                    f"prompt length ({prompt_len}) + decode steps ({budget}) exceeds "
                    f"max_position_embeddings={max_pos}; shorten prompt audio or max_decode_steps"
                )
            row_embeds.append(embeds_i)
            prompt_lengths.append(prompt_len)

        longest = max(prompt_lengths)
        max_budget = max(item_budgets)
        pads_list = [longest - length for length in prompt_lengths]
        pad_rows: mx.array | None = (
            mx.array(pads_list, dtype=mx.int32) if any(pads_list) else None
        )

        padded_rows = [
            mx.pad(embeds_i, [(0, 0), (pad_i, 0), (0, 0)]) if pad_i > 0 else embeds_i
            for embeds_i, pad_i in zip(row_embeds, pads_list, strict=True)
        ]
        padded_embeds = mx.concatenate(padded_rows, axis=0)
        latent_history = mx.broadcast_to(
            base_history, (batch_count, history_size, latent_dim)
        )

        needed_batch_positions = longest + (max_budget if old_shift else max_budget + 1)
        cache = self.backbone.make_cache(
            batch_size=batch_count,
            initial_capacity=needed_batch_positions + 16,
            max_capacity=max(max_pos, needed_batch_positions + 16),
            dtype=padded_embeds.dtype,
        )

        # Batched prefill (chunked on very large batches to bound intermediate memory).
        prefill_chunk = (
            _PREFILL_CHUNK_SIZE
            if batch_count * longest > _PREFILL_TOKEN_BUDGET
            else longest
        )
        hidden_seq: mx.array | None = None
        for start in range(0, longest, prefill_chunk):
            end = min(start + prefill_chunk, longest)
            hidden_seq, cache = self.backbone(
                inputs_embeds=padded_embeds[:, start:end, :],
                cache=cache,
                pads=pad_rows,
            )
            mx.eval(hidden_seq, *_cache_arrays(cache))
        assert hidden_seq is not None
        hidden = hidden_seq[:, -1:, :]

        active = list(range(batch_count))
        finished: set[int] = set()
        stopped = [False] * batch_count
        stop_probs: list[list[float]] = [[] for _ in range(batch_count)]
        produced = [0] * batch_count
        req_latents: list[list[mx.array]] = [[] for _ in range(batch_count)]

        decode_iterations = max_budget if old_shift else max_budget + 1
        for step_idx in range(decode_iterations):
            if not active:
                break

            if not old_shift:
                stop_p_vec = mx.softmax(
                    self.stop_head(hidden).astype(mx.float32), axis=-1
                )[:, 0, 1]
                mx.eval(stop_p_vec)
                stop_vals = stop_p_vec.tolist()
                keep_before: list[int] = []
                for row, sp in enumerate(stop_vals):
                    req = active[row]
                    if req in finished:
                        continue
                    stop_probs[req].append(float(sp))
                    if produced[req] >= min_steps and sp > threshold:
                        stopped[req] = True
                        finished.add(req)
                    elif produced[req] >= item_budgets[req]:
                        finished.add(req)
                    else:
                        keep_before.append(row)
                if not keep_before:
                    break
                if len(keep_before) < len(active):
                    active, pads_list, pad_rows, hidden, latent_history, rng_keys = (
                        _compact_batch(
                            keep_before,
                            active=active,
                            pads_list=pads_list,
                            cache=cache,
                            state_tensor=hidden,
                            latent_history=latent_history,
                            rng_keys=rng_keys,
                        )
                    )
                    mx.clear_cache()

            split_rng = mx.vmap(mx.random.split)(rng_keys)
            rng_keys = split_rng[:, 0]
            step_keys = split_rng[:, 1]

            sampled = self.flow.sample(
                hidden,
                latent_history,
                patch_size=patch_size,
                cfg_scale=cfg_scale,
                steps=flow_steps,
                sigma=sigma,
                temperature=temperature,
                rng_keys=step_keys,
            )

            if old_shift:
                stop_p_vec = mx.softmax(
                    self.stop_head(hidden).astype(mx.float32), axis=-1
                )[:, 0, 1]
                mx.eval(sampled, stop_p_vec)
                stop_vals = stop_p_vec.tolist()
            else:
                mx.eval(sampled)
                stop_vals = []

            keep_after: list[int] = []
            for row, req in enumerate(active):
                if req in finished:
                    continue
                req_latents[req].append(sampled[row : row + 1])
                produced[req] += 1
                if old_shift:
                    sp = float(stop_vals[row])
                    stop_probs[req].append(sp)
                    if produced[req] >= min_steps and sp > threshold:
                        stopped[req] = True
                        finished.add(req)
                        continue
                    if produced[req] >= item_budgets[req]:
                        finished.add(req)
                        continue
                keep_after.append(row)

            if not keep_after:
                break

            if step_idx + 1 >= decode_iterations:
                break

            dropped = len(active) - len(keep_after)
            if dropped > 0 and (
                dropped >= len(active) * _COMPACT_FINISHED_FRACTION or len(active) <= 8
            ):
                active, pads_list, pad_rows, sampled, latent_history, rng_keys = (
                    _compact_batch(
                        keep_after,
                        active=active,
                        pads_list=pads_list,
                        cache=cache,
                        state_tensor=sampled,
                        latent_history=latent_history,
                        rng_keys=rng_keys,
                    )
                )
                mx.clear_cache()

            current_embeds = self.aggregator(sampled)
            if history_size == patch_size:
                latent_history = sampled
            else:
                latent_history = mx.concatenate(
                    [latent_history[:, patch_size:, :], sampled], axis=1
                )
            hidden_seq, cache = self.backbone(
                inputs_embeds=current_embeds,
                cache=cache,
                pads=pad_rows,
            )
            hidden = hidden_seq[:, -1:, :]
            if step_idx % _CLEAR_CACHE_STEPS == _CLEAR_CACHE_STEPS - 1:
                mx.eval(hidden, rng_keys, latent_history, *_cache_arrays(cache))
                mx.clear_cache()

        assembled_latents: list[mx.array] = []
        for req in range(batch_count):
            if not req_latents[req]:
                raise RuntimeError(
                    f"Ming-3.0-tts-tiny batch item {req} generated no audio latents"
                )
            assembled_latents.append(mx.concatenate(req_latents[req], axis=1))

        waveforms: list[mx.array]
        if return_waveform:
            waveforms = []
            # Pipeline AudioVAE decodes in bounded groups to avoid per-item GPU sync bubbles
            # while keeping exact unpadded ISTFT boundaries for every utterance.
            for start in range(0, batch_count, _VAE_EVAL_GROUP):
                group_latents = assembled_latents[start : start + _VAE_EVAL_GROUP]
                group_wavs = [
                    self.audio.decode_latent(lat).astype(mx.float32) for lat in group_latents
                ]
                group_ok = [mx.all(mx.isfinite(w)) for w in group_wavs]
                mx.eval(*group_wavs, *group_ok)
                for offset, ok in enumerate(group_ok):
                    if not bool(ok.item()):
                        raise FloatingPointError(
                            f"Ming-3.0-tts-tiny batch item {start + offset} generated non-finite waveform"
                        )
                waveforms.extend(group_wavs)
        else:
            waveforms = [mx.zeros((1, 0), dtype=mx.float32) for _ in range(batch_count)]

        results: list[MingGenerationResult] = []
        slot_count = speaker_count if speaker_count is not None else int(rml_enabled)
        for req in range(batch_count):
            results.append(
                MingGenerationResult(
                    waveform=waveforms[req],
                    latents=assembled_latents[req],
                    stop_probabilities=stop_probs[req],
                    stopped=stopped[req],
                    prompt_token_count=prompt_lengths[req],
                    prompt_latent_steps=prompt_latent_steps,
                    speaker_slot_count=slot_count,
                )
            )
        return results


__all__ = ["FinishReason", "MingGenerationResult", "MingReference", "MingTTSModel"]
