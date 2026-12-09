"""Cohere Transcribe 2 (cohere_asr_v2) ASR adapter."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from ...generation.cohere_asr_v2 import CohereAsrV2Runtime
from .._adapter import ASROutput


class CohereV2ASRAdapter:
    def __init__(self, runtime: CohereAsrV2Runtime) -> None:
        self._runtime = runtime

    @classmethod
    def from_dir(cls, model_dir: Path) -> "CohereV2ASRAdapter":
        return cls(CohereAsrV2Runtime.from_dir(model_dir))

    def generate(
        self,
        audio: np.ndarray | mx.array | str | Path,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
        **kwargs,
    ) -> ASROutput:
        result = self._runtime.transcribe(
            audio,
            sample_rate=sample_rate,
            language=language,
            **kwargs,
        )
        return ASROutput(text=result.text, language=result.language or "auto")


__all__ = ["CohereV2ASRAdapter"]
