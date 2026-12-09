"""Top-level Cohere Transcribe 2 (cohere_asr_v2) model in pure MLX."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .alignment import CohereAsrV2AlignmentHead, CohereAsrV2AlignmentLogits
from .config import CohereAsrV2Config
from .decoder import CohereAsrV2Decoder, CohereAsrV2DecoderCache
from .encoder import CohereAsrV2Encoder


class CohereAsrV2ForConditionalGeneration(nn.Module):
    """FastConformer v2 encoder + Transformer v2 decoder + dual alignment head."""

    def __init__(self, config: CohereAsrV2Config) -> None:
        super().__init__()
        self.config = config
        self.encoder = CohereAsrV2Encoder(config.encoder)
        self.decoder = CohereAsrV2Decoder(config.decoder)
        self.alignment_head = CohereAsrV2AlignmentHead(config)

    def encode(
        self,
        input_features: mx.array,
        attention_mask: mx.array | None = None,
        *,
        return_alignment_logits: bool = False,
        return_word_timestamp_logits: bool = False,
        alignment_only: bool = False,
        has_padding: bool = True,
    ) -> tuple[mx.array, mx.array | None, CohereAsrV2AlignmentLogits | None]:
        """Run the acoustic encoder and optionally compute alignment logits in one pass.

        When `alignment_only=True`, stops encoding right after the highest layer needed
        by the requested alignment head(s), skipping upper encoder layers and `out_norm`.
        """
        ah = self.config.alignment_head
        capture: set[int] | None = None
        stop_after: int | None = None

        if return_alignment_logits:
            capture = {ah.word_timestamp_layer, ah.word_boundary_layer}
            if alignment_only:
                stop_after = max(capture)
        elif return_word_timestamp_logits:
            capture = {ah.word_timestamp_layer}
            if alignment_only:
                stop_after = ah.word_timestamp_layer

        enc_states, enc_mask, captured = self.encoder(
            input_features,
            attention_mask,
            capture_layers=capture,
            stop_after_layer=stop_after,
            has_padding=has_padding,
        )

        alignment_logits: CohereAsrV2AlignmentLogits | None = None
        if return_alignment_logits or return_word_timestamp_logits:
            alignment_logits = self.alignment_head(
                captured,
                input_features,
                attention_mask,
                include_boundary=return_alignment_logits,
            )

        return enc_states, enc_mask, alignment_logits

    def prepare_decoder_cache(
        self, encoder_states: mx.array, *, capacity: int = 512
    ) -> CohereAsrV2DecoderCache:
        return self.decoder.prepare_cache(encoder_states, capacity=capacity)

    def decode(
        self,
        input_ids: mx.array,
        *,
        encoder_states: mx.array | None = None,
        encoder_mask: mx.array | None = None,
        cache: CohereAsrV2DecoderCache | None = None,
    ) -> mx.array:
        return self.decoder(
            input_ids,
            encoder_states=encoder_states,
            encoder_mask=encoder_mask,
            cache=cache,
        )
