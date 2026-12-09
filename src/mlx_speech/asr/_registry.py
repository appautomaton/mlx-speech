"""ASR model family dispatch from config.json."""

from __future__ import annotations

import json
from pathlib import Path


def _resolve_asr_family(model_dir: Path) -> str:
    """Determine the ASR model family from config.json on disk."""
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"No config.json found at {model_dir}. "
            "Cannot auto-detect model type."
        )

    with config_path.open(encoding="utf-8") as f:
        payload = json.load(f)

    model_type = payload.get("model_type", "")

    mlx_speech = payload.get("mlx_speech")
    if isinstance(mlx_speech, dict) and mlx_speech.get("family") == "confucius4_r2t2":
        return "r2t2"

    if model_type == "cohere_asr":
        return "cohere"
    if model_type == "cohere_asr_v2":
        return "cohere_v2"
    if model_type == "granite_speech":
        return "granite"
    if model_type == "qwen3_asr":
        thinker = payload.get("thinker_config")
        if isinstance(thinker, dict) and "forced_aligner" in str(thinker.get("model_type", "")):
            raise ValueError(
                f"{model_dir} is a Qwen3-ForcedAligner checkpoint, not ASR. "
                "Load it with mlx_speech.align.load()."
            )
        return "qwen3"
    if model_type == "nemotron_asr":
        return "nemotron"
    if model_type == "audio8_asr_infinite":
        return "audio8"

    raise ValueError(
        f"Unknown ASR model_type {model_type!r} in {model_dir}. "
        "Supported: cohere_asr, granite_speech, qwen3_asr, nemotron_asr."
    )
