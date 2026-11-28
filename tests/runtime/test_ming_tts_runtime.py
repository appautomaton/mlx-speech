"""Real-weight end-to-end runtime verification for Ming-3.0-tts-tiny."""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import soundfile as sf

import mlx_speech
from mlx_speech.models.dots_tts.speaker import _sinc_resample
from mlx_speech.tts._adapters.ming_tts import MingTTSAdapter

MODEL_DIR = Path("models/inclusionai/ming_3_0_tts_tiny/original")
PRESET_DIR = Path(".references/Ming-3.0-tts/data/voice_presets/voice_audio")
LOCAL_ASR_DIR = Path("models/qwen3_asr_1_7b/mlx-int8")


def _require_checkpoint() -> Path:
    if (MODEL_DIR / "config.json").is_file() and (
        MODEL_DIR / "model.safetensors.index.json"
    ).is_file():
        return MODEL_DIR
    message = f"Ming-3.0-tts-tiny checkpoint not found at {MODEL_DIR}"
    if os.environ.get("MLX_SPEECH_REQUIRE_CHECKPOINTS") == "1":
        pytest.fail(message)
    pytest.skip(message)


@pytest.fixture(scope="module")
def ming_model() -> MingTTSAdapter:
    root = _require_checkpoint()
    t0 = time.perf_counter()
    model = mlx_speech.tts.load(str(root))
    load_sec = time.perf_counter() - t0
    assert isinstance(model, MingTTSAdapter)
    print(f"\n[Ming-3.0-tts-tiny] loaded in {load_sec:.2f}s, peak={mx.get_peak_memory()/1e9:.2f}GB")
    yield model
    del model
    gc.collect()
    mx.clear_cache()


@pytest.fixture(scope="module")
def local_asr():
    if not LOCAL_ASR_DIR.is_dir():
        yield None
        return
    asr = mlx_speech.asr.load(str(LOCAL_ASR_DIR))
    yield asr
    del asr
    gc.collect()
    mx.clear_cache()


def _assert_valid_speech(waveform: mx.array, sample_rate: int, *, min_sec: float = 0.8) -> np.ndarray:
    assert sample_rate == 44100
    assert waveform.ndim == 1
    wav = np.asarray(waveform, dtype=np.float32)
    assert wav.size >= int(min_sec * sample_rate), f"waveform too short: {wav.size / sample_rate:.2f}s"
    assert np.isfinite(wav).all()
    rms = float(np.sqrt(np.mean(wav * wav)))
    assert 0.005 < rms < 0.8, f"unexpected speech RMS energy: {rms:.4f}"
    return wav


def _transcribe_44k(local_asr, wav: np.ndarray, *, sample_rate: int, language: str) -> str:
    wav_16k = _sinc_resample(wav, sample_rate, 16000)
    return local_asr.generate(wav_16k, sample_rate=16000, language=language).text


@pytest.mark.runtime
def test_real_voice_cloning_seed_chinese(ming_model: MingTTSAdapter, local_asr) -> None:
    ref_wav = PRESET_DIR / "lingguang.wav"
    if not ref_wav.is_file():
        pytest.skip(f"Missing reference preset {ref_wav}")

    target_text = "傍晚的风从山口吹过来，远处的云慢慢染成了金色。"
    prompt_text = "诶，你今天有空吗？我们能不能聊聊这件事啊？"

    t0 = time.perf_counter()
    out = ming_model.generate(
        target_text,
        reference_audio=ref_wav,
        reference_text=prompt_text,
        language="Chinese",
        seed=1234,
    )
    elapsed = time.perf_counter() - t0
    wav = _assert_valid_speech(out.waveform, out.sample_rate, min_sec=1.5)
    dur = wav.size / out.sample_rate

    # Verify speaker similarity via CAM++ encoder.
    spk_enc = ming_model._runtime.model.speaker_encoder
    assert spk_enc is not None
    ref_audio, ref_sr = sf.read(str(ref_wav), dtype="float32")
    emb_ref = np.asarray(spk_enc(ref_audio, sample_rate=ref_sr), dtype=np.float32).reshape(-1)
    emb_gen = np.asarray(spk_enc(wav, sample_rate=out.sample_rate), dtype=np.float32).reshape(-1)
    cos_sim = float(np.dot(emb_ref, emb_gen) / (np.linalg.norm(emb_ref) * np.linalg.norm(emb_gen)))
    print(
        f"[seed-zh] dur={dur:.2f}s, wall={elapsed:.2f}s, rtf={elapsed/dur:.2f}, "
        f"spk_cos={cos_sim:.4f}"
    )
    assert cos_sim > 0.55, f"speaker cosine similarity too low: {cos_sim:.4f}"

    if local_asr is not None:
        transcript = _transcribe_44k(local_asr, wav, sample_rate=out.sample_rate, language="Chinese")
        print(f"[seed-zh] ASR transcript: {transcript!r}")
        for keyword in ("傍晚", "山口", "金色"):
            assert keyword in transcript, f"expected {keyword!r} in ASR transcript {transcript!r}"


@pytest.mark.runtime
def test_real_builtin_ip_voice_english(ming_model: MingTTSAdapter, local_asr) -> None:
    target_text = "The garden will remain open until sunset."
    t0 = time.perf_counter()
    out = ming_model.generate(target_text, ip="UK_George", seed=1234)
    elapsed = time.perf_counter() - t0
    wav = _assert_valid_speech(out.waveform, out.sample_rate, min_sec=1.0)
    dur = wav.size / out.sample_rate
    print(f"[ip-en] dur={dur:.2f}s, wall={elapsed:.2f}s, rtf={elapsed/dur:.2f}")

    if local_asr is not None:
        transcript = _transcribe_44k(local_asr, wav, sample_rate=out.sample_rate, language="English")
        print(f"[ip-en] ASR transcript: {transcript!r}")
        lower = transcript.lower()
        for word in ("garden", "open", "sunset"):
            assert word in lower, f"expected {word!r} in ASR transcript {transcript!r}"


@pytest.mark.runtime
def test_real_voice_design_chinese(ming_model: MingTTSAdapter, local_asr) -> None:
    out = ming_model.generate(
        "冰川在漫长岁月中缓缓移动。",
        style="成熟沉稳的男性纪录片旁白，吐字清晰，节奏舒缓。",
        seed=1234,
    )
    wav = _assert_valid_speech(out.waveform, out.sample_rate, min_sec=1.0)
    print(f"[voice_design] dur={wav.size / out.sample_rate:.2f}s")
    if local_asr is not None:
        transcript = _transcribe_44k(local_asr, wav, sample_rate=out.sample_rate, language="Chinese")
        print(f"[voice_design] ASR transcript: {transcript!r}")
        assert "冰川" in transcript and "移动" in transcript


@pytest.mark.runtime
def test_real_podcast_multispeaker(ming_model: MingTTSAdapter, local_asr) -> None:
    wav1 = PRESET_DIR / "lingguang.wav"
    wav2 = PRESET_DIR / "db30.wav"
    if not (wav1.is_file() and wav2.is_file()):
        pytest.skip("Missing podcast voice preset files")

    out = ming_model.generate(
        "speaker_1: 你最近去那家面馆了吗？\nspeaker_2: 去了，真的很好吃。",
        reference_audio=[wav1, wav2],
        reference_text=["诶，你今天有空吗？我们能不能聊聊这件事啊？", "感谢你的认可。"],
    )
    wav = _assert_valid_speech(out.waveform, out.sample_rate, min_sec=1.5)
    print(f"[podcast] dur={wav.size / out.sample_rate:.2f}s")
    if local_asr is not None:
        transcript = _transcribe_44k(local_asr, wav, sample_rate=out.sample_rate, language="Chinese")
        print(f"[podcast] ASR transcript: {transcript!r}")
        assert "面馆" in transcript and "好吃" in transcript


@pytest.mark.runtime
def test_real_batch_parity_and_reference_first(ming_model: MingTTSAdapter, local_asr) -> None:
    ref_wav = PRESET_DIR / "lingguang.wav"
    if not ref_wav.is_file():
        pytest.skip(f"Missing reference preset {ref_wav}")

    prompt_text = "诶，你今天有空吗？我们能不能聊聊这件事啊？"
    lines = [
        "傍晚的风从山口吹过来，远处的云慢慢染成了金色。",
        "夜色降临后，街角的灯光一盏接一盏地亮了起来。",
        "明天一早我们出发去海边看日出。",
        "这本书写得很克制，却把人物的内心刻画得极为动人。",
    ]

    ref = ming_model.prepare_reference(ref_wav, reference_text=prompt_text, seed=1234)
    single0 = ming_model.generate(
        lines[0],
        reference_audio=ref,
        language="Chinese",
        seed=1234,
        raw_text=True,
        trim_silence=False,
    )

    t0 = time.perf_counter()
    batch_outs = ming_model.generate_batch(
        lines,
        reference_audio=ref,
        language="Chinese",
        seed=1234,
        raw_text=True,
        trim_silence=False,
        batch_size=4,
    )
    elapsed = time.perf_counter() - t0
    assert len(batch_outs) == len(lines)

    total_dur = 0.0
    spk_enc = ming_model._runtime.model.speaker_encoder
    assert spk_enc is not None
    ref_audio, ref_sr = sf.read(str(ref_wav), dtype="float32")
    emb_ref = np.asarray(spk_enc(ref_audio, sample_rate=ref_sr), dtype=np.float32).reshape(-1)

    cos_sims: list[float] = []
    for idx, out in enumerate(batch_outs):
        wav = _assert_valid_speech(out.waveform, out.sample_rate, min_sec=1.2)
        total_dur += wav.size / out.sample_rate
        emb_gen = np.asarray(spk_enc(wav, sample_rate=out.sample_rate), dtype=np.float32).reshape(-1)
        cos = float(np.dot(emb_ref, emb_gen) / (np.linalg.norm(emb_ref) * np.linalg.norm(emb_gen)))
        cos_sims.append(cos)
        assert cos > 0.55, f"batch line {idx} speaker cosine too low: {cos:.4f}"

    # Verify line 0 generated in a batch of 4 closely matches standalone B=1 generation.
    w_single = np.asarray(single0.waveform, dtype=np.float32)
    w_batch0 = np.asarray(batch_outs[0].waveform, dtype=np.float32)
    dur_diff = abs(w_single.size - w_batch0.size) / single0.sample_rate
    print(
        f"[seed-batch-4] total_dur={total_dur:.2f}s, wall={elapsed:.2f}s, "
        f"rtf={elapsed/total_dur:.3f}, spk_cos={[round(c, 3) for c in cos_sims]}, "
        f"b1_vs_b4_dur_diff={dur_diff:.3f}s"
    )
    assert dur_diff < 0.25, f"unexpected B=1 vs B=4 duration divergence: {dur_diff:.3f}s"

    if local_asr is not None:
        expected_keywords = [("傍晚", "金色"), ("灯光",), ("海边", "日出"), ("克制", "动人")]
        for idx, (out, kws) in enumerate(zip(batch_outs, expected_keywords, strict=True)):
            wav = np.asarray(out.waveform, dtype=np.float32)
            transcript = _transcribe_44k(local_asr, wav, sample_rate=out.sample_rate, language="Chinese")
            print(f"[seed-batch-4] line {idx} ASR: {transcript!r}")
            for kw in kws:
                assert kw in transcript, f"expected {kw!r} in line {idx} ASR {transcript!r}"

    # Upstream reference_first: a split voice_design text keeps the voice of its first fragment.
    vd_out = ming_model._runtime.synthesize(
        "冰川在漫长岁月中缓缓移动，山谷里的融水汇成了清澈的河流。远方的雪峰在阳光下闪耀着银光。",
        task="voice_design",
        style="成熟沉稳的男性纪录片旁白，吐字清晰，节奏舒缓。",
        seed=1234,
    )
    assert len(vd_out.segments) >= 2
    assert vd_out.segments[0].prompt_latent_steps == 0
    assert all(seg.prompt_latent_steps > 0 for seg in vd_out.segments[1:])
    vd_embs = [
        np.asarray(
            spk_enc(np.asarray(seg.waveform, dtype=np.float32).reshape(-1), sample_rate=44100),
            dtype=np.float32,
        ).reshape(-1)
        for seg in vd_out.segments
    ]
    first_sims = [
        float(np.dot(vd_embs[0], emb) / (np.linalg.norm(vd_embs[0]) * np.linalg.norm(emb)))
        for emb in vd_embs[1:]
    ]
    print(f"[voice_design-reference-first] cosine to first fragment: {[round(c, 3) for c in first_sims]}")
    assert all(sim > 0.55 for sim in first_sims), f"voice_design drifted from its first fragment: {first_sims}"


@pytest.mark.runtime
def test_real_batch_splits_long_text_like_generate(ming_model: MingTTSAdapter, local_asr) -> None:
    """A long cloning line in a batch splits at punctuation, every fragment stops, and none is dropped."""
    ref_wav = PRESET_DIR / "lingguang.wav"
    if not ref_wav.is_file():
        pytest.skip(f"Missing reference preset {ref_wav}")
    runtime = ming_model._runtime
    ref = ming_model.prepare_reference(
        ref_wav, reference_text="诶，你今天有空吗？我们能不能聊聊这件事啊？", seed=1234
    )
    long_line = (
        "傍晚的风从山口吹过来，远处的云慢慢染成了金色，村子里的炊烟一缕一缕地升起，"
        "孩子们在田埂上追逐着晚霞，直到最后一抹光消失在山后。"
    )
    lines = ["明天一早我们出发去海边看日出。", long_line]

    single = runtime.synthesize(long_line, task="seed", reference_audio=ref, target_language="Chinese")
    batch = runtime.synthesize_batch(lines, task="seed", reference_audio=ref, target_language="Chinese")

    assert len(batch) == 2
    assert len(batch[1].segments) == len(single.segments) >= 2
    assert [seg.finish_reason for seg in batch[1].segments] == ["eos"] * len(batch[1].segments)
    wav = _assert_valid_speech(batch[1].waveform, batch[1].sample_rate, min_sec=6.0)
    print(
        f"[seed-long-batch] fragments={len(batch[1].segments)}, dur={wav.size / 44100:.2f}s, "
        f"single_dur={np.asarray(single.waveform).size / 44100:.2f}s"
    )

    if local_asr is not None:
        transcript = _transcribe_44k(local_asr, wav, sample_rate=44100, language="Chinese")
        print(f"[seed-long-batch] ASR: {transcript!r}")
        for keyword in ("金色", "炊烟", "晚霞"):
            assert keyword in transcript, f"expected {keyword!r} in ASR {transcript!r}"
