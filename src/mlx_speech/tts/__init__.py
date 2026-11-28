"""mlx-speech TTS: unified text-to-speech interface.

Usage::

    import mlx_speech

    model = mlx_speech.tts.load("fish-s2-pro")
    result = model.generate("Hello world!")
    # result.waveform: mx.array, result.sample_rate: int
"""

from .._hub import ModelInfo, _TTS_MODELS
from .._hub import get_model_path as _get_model_path
from .._hub import list_models as _list_all
from .._hub import resolve_codec_path as _resolve_codec_path
from .._hub import resolve_gemma_backbone_path as _resolve_gemma_backbone_path
from ._adapter import StreamingTTSModel, TTSModel, TTSOutput
from ._registry import _resolve_tts_family

__all__ = [
    "load",
    "list_models",
    "ModelInfo",
    "StreamingTTSModel",
    "TTSModel",
    "TTSOutput",
]


def list_models(
    *,
    detailed: bool = False,
) -> dict[str, tuple[str, str]] | dict[str, ModelInfo]:
    """List available TTS models.

    Returns:
        Dict mapping alias → ``(hf_repo_id, description)``. Pass
        ``detailed=True`` to preserve shared-repository artifact subdirectories.
    """
    return _list_all("tts", detailed=detailed)


def load(
    path_or_hf_repo: str,
    *,
    artifact_subdir: str | None = None,
    codec_path_or_repo: str | None = None,
    gemma_path_or_repo: str | None = None,
    revision: str | None = None,
) -> TTSModel:
    """Load a TTS model by local path, short alias, or HuggingFace repo ID.

    Args:
        path_or_hf_repo: Local directory, alias (e.g. ``"fish-s2-pro"``),
            or HF repo ID (e.g. ``"appautomaton/vibevoice-mlx"``).
        artifact_subdir: Explicit runtime artifact inside a shared local or
            Hugging Face repository. Known aliases select this automatically.
        codec_path_or_repo: For MOSS models that need a separate codec.
            Defaults to ``appautomaton/openmoss-audio-tokenizer-mlx``.
        gemma_path_or_repo: For DramaBox, the Gemma 3 12B text-encoder backbone.
            Defaults to ``appautomaton/gemma-3-12b-it-backbone-4bit-mlx``.
        revision: Optional HF revision (branch, tag, or commit hash).

    Returns:
        A :class:`TTSModel` with a ``.generate(text, ...)`` method.
    """
    # Alias-first resolution: if the user passed a known alias, we already
    # know the family (needed to disambiguate moss-sound-effect from moss-ttsd
    # since both have the same model_type).
    hint_family: str | None = None
    if path_or_hf_repo in _TTS_MODELS:
        hint_family = _TTS_MODELS[path_or_hf_repo].family_hint

    model_dir = _get_model_path(
        path_or_hf_repo,
        artifact_subdir=artifact_subdir,
        revision=revision,
    )
    family = hint_family or _resolve_tts_family(model_dir)

    if family == "fish_s2_pro":
        from ._adapters.fish_s2_pro import FishS2ProAdapter

        return FishS2ProAdapter.from_dir(model_dir)

    if family == "fish_drama_3":
        from ._adapters.fish_drama_3 import FishDrama3Adapter

        return FishDrama3Adapter.from_dir(model_dir)

    if family == "vibevoice":
        from ._adapters.vibevoice import VibeVoiceAdapter

        return VibeVoiceAdapter.from_dir(model_dir)

    if family == "longcat":
        from ._adapters.longcat import LongCatAdapter

        return LongCatAdapter.from_dir(model_dir)

    if family == "step_audio":
        from ._adapters.step_audio import StepAudioAdapter

        return StepAudioAdapter.from_dir(model_dir)

    if family == "dramabox":
        from ._adapters.dramabox import DramaBoxAdapter

        gemma_dir = _resolve_gemma_backbone_path(gemma_path_or_repo, revision=revision)
        return DramaBoxAdapter.from_dir(model_dir, gemma_dir=gemma_dir)

    if family == "dots_tts":
        from ._adapters.dots_tts import DotsTTSAdapter

        return DotsTTSAdapter.from_dir(model_dir)

    if family == "fireredtts3":
        from ._adapters.fireredtts3 import FireRedTTS3Adapter

        return FireRedTTS3Adapter.from_dir(model_dir)

    if family == "breeze_tts":
        from ._adapters.breeze_tts import BreezeTTSAdapter

        return BreezeTTSAdapter.from_dir(model_dir)

    if family == "ming_tts":
        from ._adapters.ming_tts import MingTTSAdapter

        return MingTTSAdapter.from_dir(model_dir)

    if family in ("moss_local", "moss_delay", "moss_sound_effect"):
        codec_dir = _resolve_codec_path(codec_path_or_repo, revision=revision)
        if family == "moss_local":
            from ._adapters.moss_local import MossLocalAdapter

            return MossLocalAdapter.from_dir(model_dir, codec_dir=codec_dir)
        if family == "moss_sound_effect":
            from ._adapters.moss_sound_effect import MossSoundEffectAdapter

            return MossSoundEffectAdapter.from_dir(model_dir, codec_dir=codec_dir)

        from ._adapters.moss_delay import MossDelayAdapter

        return MossDelayAdapter.from_dir(model_dir, codec_dir=codec_dir)

    raise ValueError(f"Unsupported TTS family: {family!r}")
