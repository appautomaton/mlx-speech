"""Cohere Transcribe 2 (cohere_asr_v2) forced-alignment adapter."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from ...generation.cohere_asr_v2 import CohereAsrV2Runtime
from .._adapter import AlignItem


class CohereV2AlignAdapter:
    def __init__(self, runtime: CohereAsrV2Runtime) -> None:
        self._runtime = runtime

    @classmethod
    def from_dir(cls, model_dir: Path) -> "CohereV2AlignAdapter":
        return cls(CohereAsrV2Runtime.from_dir(model_dir))

    def generate(
        self,
        audio: np.ndarray | mx.array | str | Path,
        text: str,
        *,
        language: str | None = None,
        sample_rate: int = 16000,
    ) -> list[AlignItem]:
        result = self._runtime.align(
            audio,
            text,
            language=language,
            sample_rate=sample_rate,
        )
        if result.unaligned_words:
            detail = result.alignment_error or (
                f"{len(result.unaligned_words)} words could not be aligned."
            )
            raise ValueError(f"Forced alignment failed: {detail}")
        if not result.words:
            raise ValueError("Forced alignment text contains no alignable characters or words.")
        return [AlignItem(w.text, w.start_s, w.end_s) for w in result.words]


__all__ = ["CohereV2AlignAdapter"]
