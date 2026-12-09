"""mlx-speech ASR: unified automatic speech recognition interface.

Usage::

    import mlx_speech

    model = mlx_speech.asr.load("cohere-asr")
    result = model.generate("audio.wav")
    # result.text: str, result.language: str
"""

from .._hub import get_model_path as _get_model_path
from .._hub import list_models as _list_all
from ._adapter import ASRModel, ASROutput, ASRStreamSession, StreamingASRModel
from ._registry import _resolve_asr_family

__all__ = [
    "load",
    "list_models",
    "ASRModel",
    "ASROutput",
    "ASRStreamSession",
    "StreamingASRModel",
]


def list_models() -> dict[str, tuple[str, str]]:
    """List available ASR models.

    Returns:
        Dict mapping alias → (hf_repo_id, description).
    """
    return _list_all("asr")


def load(
    path_or_hf_repo: str,
    *,
    revision: str | None = None,
) -> ASRModel:
    """Load an ASR model by local path, short alias, or HuggingFace repo ID.

    Args:
        path_or_hf_repo: Local directory, alias (e.g. ``"cohere-asr"``),
            or HF repo ID (e.g. ``"appautomaton/cohere-asr-mlx"``).
        revision: Optional HF revision (branch, tag, or commit hash).

    Returns:
        An :class:`ASRModel` with a ``.generate(audio, ...)`` method.
    """
    model_dir = _get_model_path(path_or_hf_repo, revision=revision)
    family = _resolve_asr_family(model_dir)

    if family == "cohere":
        from ._adapters.cohere import CohereASRAdapter

        return CohereASRAdapter.from_dir(model_dir)
    if family == "cohere_v2":
        from ._adapters.cohere_v2 import CohereV2ASRAdapter

        return CohereV2ASRAdapter.from_dir(model_dir)
    if family == "granite":
        from ._adapters.granite_speech import GraniteSpeechASRAdapter

        return GraniteSpeechASRAdapter.from_dir(model_dir)
    if family == "qwen3":
        from ._adapters.qwen3 import Qwen3ASRAdapter

        return Qwen3ASRAdapter.from_dir(model_dir)
    if family == "nemotron":
        from ._adapters.nemotron import NemotronASRAdapter

        return NemotronASRAdapter.from_dir(model_dir)
    if family == "audio8":
        from ._adapters.audio8_asr_infinite import Audio8ASRAdapter

        return Audio8ASRAdapter.from_dir(model_dir)
    if family == "r2t2":
        from ._adapters.confucius4_r2t2 import Confucius4R2T2Adapter

        return Confucius4R2T2Adapter.from_dir(model_dir)

    raise ValueError(f"Unsupported ASR family: {family!r}")
