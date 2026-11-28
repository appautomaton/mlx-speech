"""Real-weight checkpoint contract tests for Ming-3.0-tts-tiny (models/inclusionai/ming_3_0_tts_tiny/original)."""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import soundfile as sf
from safetensors import safe_open

from mlx_speech.checkpoints.sharded import ShardedCheckpointIndex
from mlx_speech.models.ming_tts.checkpoint import SKIPPED_CHECKPOINT_KEYS
from mlx_speech.models.ming_tts.config import MingTTSConfig
from mlx_speech.models.ming_tts.model import MingTTSModel
from mlx_speech.models.ming_tts.onnx_reader import load_onnx_graph
from mlx_speech.models.ming_tts.prompt import (
    MingTokenizer,
    PARALINGUISTIC_TAGS,
    build_multispeaker_prompt_ids,
    build_tts_prompt_ids,
    resolve_task_request,
)
from mlx_speech.models.ming_tts.speaker import MingSpeakerEncoder, extract_campplus_weights
from mlx_speech.tts._registry import _resolve_tts_family

MODEL_DIR = Path("models/inclusionai/ming_3_0_tts_tiny/original")
PRESET_DIR = Path(".references/Ming-3.0-tts/data/voice_presets/voice_audio")
UPSTREAM_MING_TINY_DIR = Path(".references/Ming-3.0-tts/ming_tiny")


def _require_checkpoint() -> Path:
    if (MODEL_DIR / "config.json").is_file() and (
        MODEL_DIR / "model.safetensors.index.json"
    ).is_file():
        return MODEL_DIR
    message = f"Ming-3.0-tts-tiny checkpoint not found at {MODEL_DIR}"
    if os.environ.get("MLX_SPEECH_REQUIRE_CHECKPOINTS") == "1":
        pytest.fail(message)
    pytest.skip(message)


def test_real_config_index_and_tokenizer_contract() -> None:
    root = _require_checkpoint()
    assert _resolve_tts_family(root) == "ming_tts"

    config = MingTTSConfig.from_path(root)
    assert config.llm.num_hidden_layers == 24
    assert config.llm.hidden_size == 1536
    assert config.llm.num_experts == 128
    assert config.llm.num_experts_per_tok == 8
    assert config.llm.n_group == 8
    assert config.llm.topk_group == 4
    assert config.tts.sample_rate == 44100
    assert config.pad_align_samples == 3528

    index = ShardedCheckpointIndex.from_directory(root)
    assert len(index.shard_names) == 30
    assert len(index.weight_map) == 10285
    assert SKIPPED_CHECKPOINT_KEYS.issubset(index.weight_map.keys())

    tokenizer = MingTokenizer.from_dir(root)
    ids = tokenizer.validate(config.tts, config.llm.eos_token_id)
    assert ids == {
        "<audioPatch>": 157164,
        "<audio>": 157165,
        "</audio>": 157166,
        "<spk>": 157175,
        "</spk>": 157176,
    }
    for tag in PARALINGUISTIC_TAGS:
        assert len(tokenizer.encode(tag)) >= 1


def test_real_campplus_onnx_load_and_speaker_separation() -> None:
    root = _require_checkpoint()
    onnx_path = root / "campplus.onnx"
    assert onnx_path.is_file()

    graph = load_onnx_graph(onnx_path)
    weights = extract_campplus_weights(graph)
    assert len(weights) > 0

    encoder = MingSpeakerEncoder.from_onnx(onnx_path)
    # Smoke test on deterministic synthetic speech-like tones when presets are absent,
    # or real voice presets when available.
    wav_a = PRESET_DIR / "lingguang.wav"
    wav_b = PRESET_DIR / "db30.wav"
    if wav_a.is_file() and wav_b.is_file():
        audio_a, sr_a = sf.read(str(wav_a), dtype="float32")
        audio_b, sr_b = sf.read(str(wav_b), dtype="float32")
        emb_a = np.asarray(encoder(audio_a, sample_rate=sr_a), dtype=np.float32).reshape(-1)
        emb_b = np.asarray(encoder(audio_b, sample_rate=sr_b), dtype=np.float32).reshape(-1)
        assert emb_a.shape == (192,) and emb_b.shape == (192,)
        assert np.isfinite(emb_a).all() and np.isfinite(emb_b).all()
        cos_ab = float(np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b)))
        assert -1.0 <= cos_ab < 0.85, f"expected distinct speakers, got cosine={cos_ab:.4f}"
    else:
        t = np.linspace(0.0, 2.0, 32000, dtype=np.float32)
        emb = np.asarray(encoder(0.2 * np.sin(2 * np.pi * 220 * t), sample_rate=16000))
        assert emb.shape == (1, 192)
        assert np.isfinite(emb).all()


def test_real_checkpoint_strict_load_dtypes_and_shapes() -> None:
    root = _require_checkpoint()
    model = MingTTSModel.from_dir(root, load_speaker_encoder=True)
    try:
        assert model.tokenizer is not None
        assert model.speaker_encoder is not None
        # Layer 0: KDA + dense MLP
        assert model.backbone.layers[0].is_linear is True
        assert model.backbone.layers[0].attention.q_conv1d.weight.shape == (2048, 4, 1)
        assert model.backbone.layers[0].attention.A_log.dtype == mx.float32
        assert model.backbone.layers[0].attention.dt_bias.dtype == mx.float32
        assert model.backbone.layers[0].mlp.gate_proj.weight.shape == (4608, 1536)

        # Layer 1: KDA + 128-expert BF16 MoE with FP32 expert_bias
        assert model.backbone.layers[1].mlp.gate.expert_bias.dtype == mx.float32
        assert model.backbone.layers[1].mlp.experts.gate_proj.weight.shape == (128, 512, 1536)
        assert model.backbone.layers[1].mlp.experts.gate_proj.weight.dtype == mx.bfloat16

        # Layer 3: MLA + MoE
        assert model.backbone.layers[3].is_linear is False
        assert model.backbone.layers[3].attention.kv_b_proj.weight.shape == (4096, 512)
        assert model.backbone.layers[3].attention.g_proj.weight.shape == (16, 1536)

        # Flow / Aggregator / AudioVAE FP32 buffers
        assert model.flow.dit.rotary_inv_freq.dtype == mx.float32
        assert model.aggregator.rotary_inv_freq.dtype == mx.float32
        assert model.audio.decoder.head.istft.window.dtype == mx.float32
        assert model.audio.decoder.head.istft.window.shape == (3528,)

        # Verify all 59 FP32 state tensors (36 KDA + 23 MoE expert_bias) match safetensors bit-exact.
        index = ShardedCheckpointIndex.from_directory(root)
        checked_fp32 = 0
        for layer_idx, layer in enumerate(model.backbone.layers):
            if layer.is_linear:
                for suffix, param in (
                    ("A_log", layer.attention.A_log),
                    ("dt_bias", layer.attention.dt_bias),
                ):
                    key = f"model.model.layers.{layer_idx}.attention.{suffix}"
                    with safe_open(str(root / index.weight_map[key]), framework="numpy") as f:
                        expected = f.get_tensor(key)
                    assert expected.dtype == np.float32 and param.dtype == mx.float32
                    np.testing.assert_array_equal(np.asarray(param), expected)
                    checked_fp32 += 1
            if layer_idx >= model.config.llm.first_k_dense_replace:
                key = f"model.model.layers.{layer_idx}.mlp.gate.expert_bias"
                with safe_open(str(root / index.weight_map[key]), framework="numpy") as f:
                    expected = f.get_tensor(key)
                param = layer.mlp.gate.expert_bias
                assert expected.dtype == np.float32 and param.dtype == mx.float32
                np.testing.assert_array_equal(np.asarray(param), expected)
                checked_fp32 += 1
        assert checked_fp32 == 59
    finally:
        del model
        gc.collect()
        mx.clear_cache()


def test_real_tokenizer_all_10_tasks_match_upstream_prompt_contract() -> None:
    """Compare pure-Python prompt IDs across all 10 tasks against upstream prompt_contract.py."""
    root = _require_checkpoint()
    if not (UPSTREAM_MING_TINY_DIR / "prompt_contract.py").is_file():
        pytest.skip("Upstream .references/Ming-3.0-tts/ming_tiny checkout not present")

    # Load upstream pure-Python prompt_contract & task_protocol without torch/transformers.
    def _load_mod(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    pkg_name = "_ming_upstream_ref"
    pkg_spec = importlib.util.spec_from_loader(pkg_name, loader=None, is_package=True)
    assert pkg_spec is not None
    pkg_mod = importlib.util.module_from_spec(pkg_spec)
    pkg_mod.__path__ = [str(UPSTREAM_MING_TINY_DIR)]
    sys.modules[pkg_name] = pkg_mod
    up_prompt = _load_mod(f"{pkg_name}.prompt_contract", UPSTREAM_MING_TINY_DIR / "prompt_contract.py")
    up_task = _load_mod(f"{pkg_name}.task_protocol", UPSTREAM_MING_TINY_DIR / "task_protocol.py")

    raw_cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    raw_tts_cfg = raw_cfg["tts_config"]
    cfg = MingTTSConfig.from_dict(raw_cfg)
    tok = MingTokenizer.from_dir(root)

    class _UpstreamTokAdapter:
        eos_token_id = tok.eos_token_id

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert not add_special_tokens
            return tok.encode(text)

    up_tok = _UpstreamTokAdapter()

    cases = [
        ("seed", dict(text="傍晚的风从山口吹过来。", prompt_wav="a.wav", prompt_text="你好。", target_language="Chinese"), 4),
        ("multilingual", dict(text="Bonjour tout le monde.", prompt_wav="a.wav", prompt_text="Salut.", target_language="French"), 3),
        ("paralinguistic", dict(text="[Sigh]雨还是没有停，[Cough]回家吧。", prompt_wav="a.wav", prompt_text="你好。", target_language="Chinese"), 4),
        ("podcast", dict(text="speaker_1: 你好\nspeaker_2: 大家好", prompt_wav=["a.wav", "b.wav"], prompt_text=["一", "二"]), 5),
        ("basic", dict(text="请耐心等待。", prompt_wav="a.wav", speed="慢速", pitch="中", volume="高"), 0),
        ("emotion", dict(text="太好了！", prompt_wav="a.wav", emotion="happy"), 0),
        ("dialect", dict(text="今日天气几好。", prompt_wav="a.wav", dialect="cantonese"), 0),
        ("voice_design", dict(text="冰川在缓缓移动。", style="成熟沉稳男声"), 0),
        ("ip", dict(text="The garden stays open.", ip="UK_George"), 0),
        ("freeform", dict(text="The radio crackled.", instruction="warm storytelling voice"), 0),
    ]

    for task_name, kwargs, prompt_tokens in cases:
        up_req = up_task.resolve_task_request(task_name, **kwargs)
        ours_kwargs = {
            ("prompt_audio" if k == "prompt_wav" else k): v for k, v in kwargs.items()
        }
        our_req = resolve_task_request(task_name, **ours_kwargs)
        assert our_req.instruction == up_req.instruction, f"{task_name}: instruction mismatch"
        assert our_req.text == up_req.text, f"{task_name}: text mismatch"
        assert our_req.prompt_text == up_req.prompt_text, f"{task_name}: prompt_text mismatch"
        assert our_req.target_language == up_req.target_language, f"{task_name}: language mismatch"
        assert our_req.conditioning == up_req.conditioning, f"{task_name}: conditioning mismatch"

        if task_name == "podcast":
            up_ids, up_slots = up_prompt.build_multispeaker_tts_prompt_ids(
                up_tok,
                up_req.text,
                raw_tts_cfg,
                speaker_count=len(up_req.prompt_wav),
                prompt_text=up_req.prompt_text,
                prompt_latent_tokens=prompt_tokens,
                target_language=up_req.target_language,
                include_target_language=up_req.include_target_language,
            )
            our_ids, our_slots = build_multispeaker_prompt_ids(
                tok,
                our_req.text,
                cfg.tts,
                speaker_count=len(our_req.prompt_audio),
                prompt_text=our_req.prompt_text or "",
                prompt_latent_tokens=prompt_tokens,
                target_language=our_req.target_language,
                include_target_language=our_req.include_target_language,
            )
            assert our_ids == up_ids, "podcast prompt_ids mismatch"
            assert our_slots == up_slots, "podcast speaker_slots mismatch"
        else:
            up_ids, up_pos = up_prompt.build_tts_prompt_ids(
                up_tok,
                up_req.text,
                raw_tts_cfg,
                instruction=up_req.instruction,
                prompt_text=up_req.prompt_text,
                prompt_latent_tokens=prompt_tokens,
                speaker_slot=True,
                assistant_instruction=up_req.assistant_instruction,
                target_language=up_req.target_language,
                include_target_language=up_req.include_target_language,
            )
            our_ids, our_pos = build_tts_prompt_ids(
                tok,
                our_req.text,
                cfg.tts,
                instruction=our_req.instruction,
                prompt_text=our_req.prompt_text,
                prompt_latent_tokens=prompt_tokens,
                speaker_slot=True,
                assistant_instruction=our_req.assistant_instruction,
                target_language=our_req.target_language,
                include_target_language=our_req.include_target_language,
            )
            assert our_ids == up_ids, f"{task_name} prompt_ids mismatch"
            assert our_pos == up_pos, f"{task_name} speaker_pos mismatch"
