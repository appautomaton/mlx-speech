"""Pure-MLX inference runtime for Cohere Transcribe 2 (ASR + word timestamps + forced alignment)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mlx.core as mx
import numpy as np

from ..models.cohere_asr_v2 import (
    LANGUAGES,
    AlignedWord,
    AlignmentResult,
    CohereAsrV2Config,
    CohereAsrV2FeatureExtractor,
    CohereAsrV2ForConditionalGeneration,
    CohereAsrV2Tokenizer,
    align_chunk_timestamps,
    align_text_across_chunks,
    join_chunk_texts,
    load_checkpoint_into_model,
    load_cohere_asr_v2_checkpoint,
)


@dataclass(frozen=True)
class CohereAsrV2Result:
    text: str
    tokens: list[int]
    language: str | None
    transcript_mode: str = "verbatim"
    words: list[AlignedWord] | None = None
    unaligned_words: list[dict[str, object]] = field(default_factory=list)
    alignment_error: str | None = None


class CohereAsrV2Runtime:
    """Loaded Cohere Transcribe 2 runtime with compiled static-KV decoding."""

    def __init__(
        self,
        model: CohereAsrV2ForConditionalGeneration,
        feature_extractor: CohereAsrV2FeatureExtractor,
        tokenizer: CohereAsrV2Tokenizer,
        config: CohereAsrV2Config,
        *,
        dtype: mx.Dtype | None = None,
        compile_decode: bool = True,
    ) -> None:
        self.model = model
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.config = config
        self._dtype = dtype if dtype is not None else model.encoder.out_norm.weight.dtype
        self._compile_decode = compile_decode
        self._compiled_step_no_mask: Callable | None = None
        self._compiled_step_with_mask: Callable | None = None

    @classmethod
    def from_dir(
        cls,
        model_dir: str | Path,
        *,
        dtype: mx.Dtype = mx.bfloat16,
        alignment_dtype: mx.Dtype = mx.float32,
        dither: float | None = 0.0,
        compile_decode: bool = True,
    ) -> "CohereAsrV2Runtime":
        """Load upstream or MLX Cohere Transcribe 2 checkpoint directly (no torch)."""
        model_dir = Path(model_dir)
        ckpt = load_cohere_asr_v2_checkpoint(model_dir)
        model = CohereAsrV2ForConditionalGeneration(ckpt.config)
        load_checkpoint_into_model(model, ckpt, strict=True)

        model.set_dtype(dtype)
        # Keep alignment_head in FP32 matching upstream `_keep_in_fp32_modules_strict`
        model.alignment_head.set_dtype(alignment_dtype)
        model.eval()
        mx.eval(model.parameters())

        feature_extractor = CohereAsrV2FeatureExtractor.from_dir(model_dir, dither=dither)
        tokenizer = CohereAsrV2Tokenizer.from_dir(model_dir)
        return cls(
            model=model,
            feature_extractor=feature_extractor,
            tokenizer=tokenizer,
            config=ckpt.config,
            dtype=dtype,
            compile_decode=compile_decode,
        )

    @classmethod
    def from_path(
        cls,
        model_dir: str | Path,
        *,
        dtype: mx.Dtype = mx.bfloat16,
        alignment_dtype: mx.Dtype = mx.float32,
        dither: float | None = 0.0,
        compile_decode: bool = True,
    ) -> "CohereAsrV2Runtime":
        return cls.from_dir(
            model_dir,
            dtype=dtype,
            alignment_dtype=alignment_dtype,
            dither=dither,
            compile_decode=compile_decode,
        )

    def _get_decode_step_fn(self, *, with_mask: bool) -> Callable:
        if not with_mask:
            if self._compiled_step_no_mask is None:

                def _step_no_mask(
                    token_ids: mx.array,
                    pos: mx.array,
                    self_keys: list[mx.array],
                    self_values: list[mx.array],
                    cross_keys: list[mx.array],
                    cross_values: list[mx.array],
                ) -> tuple[mx.array, list[mx.array], list[mx.array]]:
                    logits, nk, nv = self.model.decoder.step_static(
                        token_ids,
                        pos,
                        self_keys,
                        self_values,
                        cross_keys,
                        cross_values,
                        encoder_mask=None,
                    )
                    next_tok = mx.argmax(logits[:, 0, :], axis=-1).astype(mx.int32)
                    return next_tok, nk, nv

                self._compiled_step_no_mask = (
                    mx.compile(_step_no_mask) if self._compile_decode else _step_no_mask
                )
            return self._compiled_step_no_mask

        if self._compiled_step_with_mask is None:

            def _step_with_mask(
                token_ids: mx.array,
                pos: mx.array,
                self_keys: list[mx.array],
                self_values: list[mx.array],
                cross_keys: list[mx.array],
                cross_values: list[mx.array],
                encoder_mask: mx.array,
            ) -> tuple[mx.array, list[mx.array], list[mx.array]]:
                logits, nk, nv = self.model.decoder.step_static(
                    token_ids,
                    pos,
                    self_keys,
                    self_values,
                    cross_keys,
                    cross_values,
                    encoder_mask=encoder_mask,
                )
                next_tok = mx.argmax(logits[:, 0, :], axis=-1).astype(mx.int32)
                return next_tok, nk, nv

            self._compiled_step_with_mask = (
                mx.compile(_step_with_mask) if self._compile_decode else _step_with_mask
            )
        return self._compiled_step_with_mask

    def _prepare_waveform(
        self, audio: np.ndarray | mx.array | str | Path, sample_rate: int
    ) -> np.ndarray:
        if isinstance(audio, (str, Path)):
            from ..audio import load_audio

            wav, sr = load_audio(
                audio, sample_rate=self.feature_extractor.sampling_rate, mono=True
            )
            if sr != self.feature_extractor.sampling_rate:
                raise ValueError(
                    f"Expected {self.feature_extractor.sampling_rate} Hz audio, got {sr} Hz"
                )
            return np.asarray(wav, dtype=np.float32)
        if sample_rate != self.feature_extractor.sampling_rate:
            raise ValueError(
                f"Cohere Transcribe 2 requires {self.feature_extractor.sampling_rate} Hz audio; "
                f"got {sample_rate} Hz. Resample before calling."
            )
        if isinstance(audio, mx.array):
            if audio.dtype == mx.bfloat16:
                audio = audio.astype(mx.float32)
            mx.eval(audio)
            wav = np.asarray(audio, dtype=np.float32)
        else:
            wav = np.asarray(audio, dtype=np.float32)
        if not np.all(np.isfinite(wav)):
            raise ValueError("Audio waveform contains non-finite values (NaN or Inf).")
        return wav

    def _decode_chunk(
        self,
        features: np.ndarray,
        attention_mask: np.ndarray,
        *,
        language: str | None,
        transcript_mode: str,
        max_new_tokens: int,
        return_timestamps: bool,
        use_boundary_head: bool,
    ) -> tuple[str, list[int], AlignmentResult | None]:
        model_dtype = self._dtype
        valid_mel_frames = int(attention_mask.sum())
        has_padding = valid_mel_frames < len(attention_mask)

        features_mx = mx.array(features, dtype=model_dtype)[None]  # (1, T_mel, 128)
        mask_mx = mx.array(attention_mask, dtype=mx.bool_)[None]  # (1, T_mel)

        prompt_ids = self.tokenizer.get_decoder_prompt_ids(
            language=language, transcript_mode=transcript_mode
        )
        prompt_len = len(prompt_ids)
        effective_max_new_tokens = max(
            0, min(max_new_tokens, self.config.decoder.max_position_embeddings - prompt_len)
        )
        if effective_max_new_tokens == 0:
            empty_align = (
                AlignmentResult(text="", words=[], unaligned_words=[], alignment_error=None)
                if return_timestamps
                else None
            )
            return "", [], empty_align

        enc_states, enc_mask, align_logits = self.model.encode(
            features_mx,
            mask_mx,
            return_alignment_logits=return_timestamps and use_boundary_head,
            return_word_timestamp_logits=return_timestamps and not use_boundary_head,
            alignment_only=False,
            has_padding=has_padding,
        )

        generated: list[int] = []
        if effective_max_new_tokens > 0:
            # For batch=1, trim trailing padded encoder frames so cross-attention needs no mask
            if enc_mask is not None:
                valid_enc = int(enc_mask[0].sum().item())
                if valid_enc < enc_states.shape[1]:
                    enc_states = enc_states[:, :valid_enc, :]

            # Bucket cross-attention length to multiples of 64 (<=7 buckets for <=35 s audio)
            # so fixed-shape mx.compile reuses compiled graphs across clips of varying length.
            t_enc = int(enc_states.shape[1])
            bucket_enc = ((t_enc + 63) // 64) * 64
            cross_mask: mx.array | None = None
            if self._compile_decode and bucket_enc > t_enc:
                pad_enc = bucket_enc - t_enc
                enc_states = mx.pad(enc_states, [(0, 0), (0, pad_enc), (0, 0)])
                cross_mask = mx.arange(bucket_enc, dtype=mx.int32)[None, :] < t_enc

            # Start with capacity=256 (fits most <=35 s utterances) and grow dynamically if needed
            capacity = min(
                max(256, ((prompt_len + 64 + 255) // 256) * 256),
                self.config.decoder.max_position_embeddings,
            )

            cache = self.model.prepare_decoder_cache(enc_states, capacity=capacity)
            prompt_mx = mx.array([prompt_ids], dtype=mx.int32)
            prefill_logits = self.model.decode(prompt_mx, encoder_mask=cross_mask, cache=cache)
            cur_tok_mx = mx.argmax(prefill_logits[:, -1, :], axis=-1).astype(mx.int32)
            mx.async_eval(cur_tok_mx)

            eos_id = self.config.eos_token_id
            step_fn = self._get_decode_step_fn(with_mask=cross_mask is not None)
            self_keys = cache.self_keys
            self_values = cache.self_values
            cross_keys = cache.cross_keys
            cross_values = cache.cross_values
            pos = prompt_len

            # True 1-step async pipelining: enqueue step t+1 before syncing token t to CPU
            for step_idx in range(effective_max_new_tokens):
                if step_idx + 1 < effective_max_new_tokens:
                    if pos >= capacity:
                        cache.self_keys = self_keys
                        cache.self_values = self_values
                        cache.offset = pos
                        cache.ensure_capacity(
                            pos + 1, max_capacity=self.config.decoder.max_position_embeddings
                        )
                        self_keys = cache.self_keys
                        self_values = cache.self_values
                        capacity = cache.capacity

                    tok_in = cur_tok_mx[:, None]  # (1, 1)
                    pos_mx = mx.array(pos, dtype=mx.int32)
                    if cross_mask is None:
                        nxt_tok_mx, self_keys, self_values = step_fn(
                            tok_in, pos_mx, self_keys, self_values, cross_keys, cross_values
                        )
                    else:
                        nxt_tok_mx, self_keys, self_values = step_fn(
                            tok_in,
                            pos_mx,
                            self_keys,
                            self_values,
                            cross_keys,
                            cross_values,
                            cross_mask,
                        )
                    mx.async_eval(nxt_tok_mx)
                else:
                    nxt_tok_mx = None

                tok_id = int(cur_tok_mx[0].item())
                if tok_id == eos_id:
                    if nxt_tok_mx is not None:
                        # Drain the speculative async_eval step so no in-flight Metal work escapes
                        mx.eval(nxt_tok_mx)
                    break
                generated.append(tok_id)
                if nxt_tok_mx is None:
                    break
                cur_tok_mx = nxt_tok_mx
                pos += 1

        text = self.tokenizer.decode(generated, skip_special_tokens=True)

        alignment_res: AlignmentResult | None = None
        if return_timestamps and align_logits is not None:
            assert align_logits.word_timestamp_logits is not None
            ts_mx = align_logits.word_timestamp_logits[0]
            wb_mx = (
                align_logits.word_boundary_logits[0]
                if align_logits.word_boundary_logits is not None
                else None
            )
            hop_s = self.feature_extractor.hop_length / self.feature_extractor.sampling_rate
            alignment_res = align_chunk_timestamps(
                text,
                ts_mx,
                wb_mx,
                valid_mel_frames,
                tokenizer=self.tokenizer,
                language=language,
                subsampling_factor=self.config.encoder.subsampling_factor,
                hop_duration_s=hop_s,
                word_boundary_window_frames=self.config.word_boundary_window_frames,
                word_boundary_penalty=self.config.word_boundary_penalty,
                word_boundary_min_duration_frames=self.config.word_boundary_min_duration_frames,
            )

        return text, generated, alignment_res

    def transcribe(
        self,
        audio: np.ndarray | mx.array | str | Path,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
        transcript_mode: str = "verbatim",
        max_new_tokens: int = 506,
        return_timestamps: bool = False,
        use_boundary_head: bool = True,
    ) -> CohereAsrV2Result:
        """Transcribe an audio waveform or file, optionally returning word timestamps."""
        wav = self._prepare_waveform(audio, sample_rate)
        chunks = self.feature_extractor.process_audio(wav)
        hop_s = self.feature_extractor.hop_length / self.feature_extractor.sampling_rate

        chunk_texts: list[str] = []
        all_tokens: list[int] = []
        all_words: list[AlignedWord] = []
        all_unaligned: list[dict[str, object]] = []
        errors: list[str] = []
        time_offset = 0.0

        for features, attention_mask in chunks:
            text, tokens, align_res = self._decode_chunk(
                features,
                attention_mask,
                language=language,
                transcript_mode=transcript_mode,
                max_new_tokens=max_new_tokens,
                return_timestamps=return_timestamps,
                use_boundary_head=use_boundary_head,
            )
            chunk_texts.append(text)
            all_tokens.extend(tokens)
            if return_timestamps and align_res is not None:
                pos_offset = len(all_words) + len(all_unaligned)
                for w in align_res.words:
                    all_words.append(
                        AlignedWord(
                            text=w.text,
                            start_s=round(time_offset + w.start_s, 2),
                            end_s=round(time_offset + w.end_s, 2),
                        )
                    )
                for u in align_res.unaligned_words:
                    all_unaligned.append({"text": u["text"], "index": pos_offset + int(u["index"])})
                if align_res.alignment_error:
                    errors.append(align_res.alignment_error)
            time_offset += int(attention_mask.sum()) * hop_s

        full_text = join_chunk_texts(chunk_texts, language=language)
        return CohereAsrV2Result(
            text=full_text,
            tokens=all_tokens,
            language=language,
            transcript_mode=transcript_mode,
            words=all_words if return_timestamps else None,
            unaligned_words=all_unaligned,
            alignment_error=" ".join(errors) or None,
        )

    def align(
        self,
        audio: np.ndarray | mx.array | str | Path,
        text: str,
        *,
        language: str | None = None,
        sample_rate: int = 16000,
        use_boundary_head: bool = True,
    ) -> AlignmentResult:
        """Forced alignment of a known transcript against audio (encoder-only early exit)."""
        if language is not None and language not in LANGUAGES:
            raise ValueError(
                f"Unsupported language {language!r}. Expected None or one of {sorted(LANGUAGES)}."
            )
        wav = self._prepare_waveform(audio, sample_rate)
        chunks = self.feature_extractor.process_audio(wav)
        model_dtype = self._dtype
        hop_s = self.feature_extractor.hop_length / self.feature_extractor.sampling_rate

        # Fast path for single-chunk audio: GPU-sliced logsumexp directly on mx.array
        if len(chunks) == 1:
            features, attention_mask = chunks[0]
            valid_mel_frames = int(attention_mask.sum())
            has_padding = valid_mel_frames < len(attention_mask)
            features_mx = mx.array(features, dtype=model_dtype)[None]
            mask_mx = mx.array(attention_mask, dtype=mx.bool_)[None]

            _, _, align_logits = self.model.encode(
                features_mx,
                mask_mx,
                return_alignment_logits=use_boundary_head,
                return_word_timestamp_logits=not use_boundary_head,
                alignment_only=True,
                has_padding=has_padding,
            )
            assert align_logits is not None and align_logits.word_timestamp_logits is not None
            return align_chunk_timestamps(
                text,
                align_logits.word_timestamp_logits[0],
                align_logits.word_boundary_logits[0] if use_boundary_head else None,
                valid_mel_frames,
                tokenizer=self.tokenizer,
                language=language,
                subsampling_factor=self.config.encoder.subsampling_factor,
                hop_duration_s=hop_s,
                word_boundary_window_frames=self.config.word_boundary_window_frames,
                word_boundary_penalty=self.config.word_boundary_penalty,
                word_boundary_min_duration_frames=self.config.word_boundary_min_duration_frames,
            )

        chunk_ts_logits: list[np.ndarray] = []
        chunk_wb_logits: list[np.ndarray] | None = [] if use_boundary_head else None
        chunk_mel_lengths: list[int] = []

        for features, attention_mask in chunks:
            valid_mel_frames = int(attention_mask.sum())
            has_padding = valid_mel_frames < len(attention_mask)
            features_mx = mx.array(features, dtype=model_dtype)[None]
            mask_mx = mx.array(attention_mask, dtype=mx.bool_)[None]

            _, _, align_logits = self.model.encode(
                features_mx,
                mask_mx,
                return_alignment_logits=use_boundary_head,
                return_word_timestamp_logits=not use_boundary_head,
                alignment_only=True,
                has_padding=has_padding,
            )
            assert align_logits is not None and align_logits.word_timestamp_logits is not None
            ts_mx = align_logits.word_timestamp_logits[0].astype(mx.float32)
            if use_boundary_head and align_logits.word_boundary_logits is not None:
                wb_mx = align_logits.word_boundary_logits[0].astype(mx.float32)
                mx.eval(ts_mx, wb_mx)
                assert chunk_wb_logits is not None
                chunk_wb_logits.append(np.asarray(wb_mx, dtype=np.float32))
            else:
                mx.eval(ts_mx)
            chunk_ts_logits.append(np.asarray(ts_mx, dtype=np.float32))
            chunk_mel_lengths.append(valid_mel_frames)

        return align_text_across_chunks(
            text,
            chunk_ts_logits,
            chunk_wb_logits,
            chunk_mel_lengths,
            tokenizer=self.tokenizer,
            language=language,
            subsampling_factor=self.config.encoder.subsampling_factor,
            hop_duration_s=hop_s,
            word_boundary_window_frames=self.config.word_boundary_window_frames,
            word_boundary_penalty=self.config.word_boundary_penalty,
            word_boundary_min_duration_frames=self.config.word_boundary_min_duration_frames,
        )
