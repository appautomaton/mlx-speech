"""Runtime tests for Cohere Transcribe 2 against Cohere's upstream test samples."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import pytest
import soundfile as sf

import mlx_speech
from mlx_speech.generation.cohere_asr_v2 import CohereAsrV2Runtime
from mlx_speech.models.cohere_asr_v2.tokenizer import split_no_space_units

pytestmark = pytest.mark.runtime

NANO_DIR = Path("models/cohere/cohere_transcribe_2_nano/original")
FULL_DIR = Path("models/cohere/cohere_transcribe_2/original")


def _require_dir(model_dir: Path) -> Path:
    if not (model_dir / "model.safetensors").is_file():
        pytest.skip(f"Cohere Transcribe 2 checkpoint not present: {model_dir}")
    return model_dir


def _load_sample(model_dir: Path, language: str) -> tuple[dict, Path]:
    samples_path = model_dir / "tests" / "samples.json"
    if not samples_path.is_file():
        pytest.skip(f"Upstream test samples not present: {samples_path}")
    with samples_path.open(encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    sample = next(s for s in samples if s["language"] == language)
    return sample, model_dir / "tests" / sample["audio"]


@pytest.mark.parametrize("model_dir", (NANO_DIR, FULL_DIR), ids=("nano", "2b"))
def test_transcribe_and_align_en_and_zh(model_dir: Path) -> None:
    model_dir = _require_dir(model_dir)
    rt = CohereAsrV2Runtime.from_dir(model_dir, dtype=mx.bfloat16)

    for lang in ("en", "zh"):
        sample, audio_path = _load_sample(model_dir, lang)
        wav, sr = sf.read(audio_path, dtype="float32")
        assert sr == 16000

        ref_verb = sample["outputs"]["verbatim"]
        res = rt.transcribe(wav, language=lang, transcript_mode="verbatim", return_timestamps=True)
        assert res.text == ref_verb["nemo_transcript"]
        assert res.words is not None
        if lang == "en":
            assert len(res.words) == len(ref_verb["words"])
            for got, (ref_w, ref_s, ref_e) in zip(res.words, ref_verb["words"]):
                assert got.text == ref_w
                assert abs(got.start_s - ref_s) <= 0.12
                assert abs(got.end_s - ref_e) <= 0.12
        else:
            expected_units = split_no_space_units(ref_verb["nemo_transcript"])
            assert [w.text for w in res.words] == expected_units
            times = [t for w in res.words for t in (w.start_s, w.end_s)]
            assert times == sorted(times)

        # Clean mode and auto-LID
        res_clean = rt.transcribe(wav, language=lang, transcript_mode="clean")
        assert res_clean.text == sample["outputs"]["clean"]["nemo_transcript"]
        res_auto = rt.transcribe(wav, language=None, transcript_mode="verbatim")
        assert res_auto.text == ref_verb["nemo_transcript"]

        # Standalone encoder-only forced alignment
        aligned = rt.align(wav, ref_verb["nemo_transcript"], language=lang)
        assert aligned.alignment_error is None
        if lang == "en":
            assert len(aligned.words) == len(ref_verb["words"])
        else:
            assert [w.text for w in aligned.words] == split_no_space_units(
                ref_verb["nemo_transcript"]
            )


def test_zh_alignment_preserves_byte_fallback_characters_on_nano() -> None:
    """Upstream sample cmn_hans_cn-1759 contains byte-fallback CJK chars and inline Latin/digits."""
    model_dir = _require_dir(NANO_DIR)
    samples_path = model_dir / "tests" / "samples.json"
    if not samples_path.is_file():
        pytest.skip(f"Upstream test samples not present: {samples_path}")
    with samples_path.open(encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    sample = next(s for s in samples if s["sample_id"] == "cmn_hans_cn-1759__row_000709")
    audio_path = model_dir / "tests" / sample["audio"]
    ref_text = sample["reference"]

    aligner = mlx_speech.align.load(model_dir)
    items = aligner.generate(audio_path, ref_text, language="zh")
    texts = [it.text for it in items]
    assert texts == split_no_space_units(ref_text)
    for unit in ("俄", "亥", "郊", "恤", "衫", "裤", "躺", "药", "malar", "29"):
        assert unit in texts
    assert all(it.end_s > it.start_s for it in items)


def test_public_asr_and_align_load_on_nano() -> None:
    model_dir = _require_dir(NANO_DIR)
    sample, audio_path = _load_sample(model_dir, "zh")
    ref_text = sample["outputs"]["verbatim"]["nemo_transcript"]

    asr_model = mlx_speech.asr.load(str(model_dir))
    out = asr_model.generate(audio_path, language="zh")
    assert out.text == ref_text
    assert out.language == "zh"

    aligner = mlx_speech.align.load(model_dir)
    items = aligner.generate(audio_path, ref_text, language="zh")
    assert [it.text for it in items] == split_no_space_units(ref_text)
    assert items[0].start_s < items[0].end_s
