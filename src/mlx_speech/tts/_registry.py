"""TTS model family dispatch from config.json."""

from __future__ import annotations

import json
from pathlib import Path


def _resolve_tts_family(model_dir: Path) -> str:
    """Determine the TTS model family from config.json on disk."""
    config_path = model_dir / "config.json"
    if not config_path.exists():
        if (model_dir / "fireredtts3_base" / "config.json").is_file():
            return "fireredtts3"  # the upstream FireRedTTS3 release
        raise FileNotFoundError(
            f"No config.json found at {model_dir}. Cannot auto-detect model type."
        )

    with config_path.open(encoding="utf-8") as f:
        payload = json.load(f)

    model_type = payload.get("model_type", "")
    mlx_speech = payload.get("mlx_speech")
    if isinstance(mlx_speech, dict) and mlx_speech.get("family") == "breeze_tts":
        return "breeze_tts"

    if model_type == "fish_qwen3_omni":
        return "fish_s2_pro"
    if model_type == "fish_omni":
        return "fish_drama_3"
    if model_type == "vibevoice":
        return "vibevoice"
    if model_type == "audiodit":
        return "longcat"
    if model_type == "step1":
        return "step_audio"
    if model_type == "dramabox-tts":
        return "dramabox"
    if model_type == "dots_tts":
        return "dots_tts"
    if model_type == "fireredtts3_base":
        return "fireredtts3"
    if model_type == "breeze":
        return "breeze_tts"
    if model_type == "lingv3_tts":
        return "ming_tts"
    if model_type == "moss_tts_delay":
        dir_lower = str(model_dir).lower()
        if "sound_effect" in dir_lower or "sound-effect" in dir_lower:
            return "moss_sound_effect"
        n_vq = int(payload.get("n_vq", 0))
        return "moss_local" if n_vq > 20 else "moss_delay"

    raise ValueError(
        f"Unknown TTS model_type {model_type!r} in {model_dir}. "
        "Supported: fish_qwen3_omni, fish_omni, vibevoice, audiodit, step1, "
        "dramabox-tts, moss_tts_delay, dots_tts, fireredtts3_base, breeze_tts, lingv3_tts."
    )
