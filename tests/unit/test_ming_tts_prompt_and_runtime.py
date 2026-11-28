"""Unit tests for Ming-3.0-tts-tiny config, prompt contract, sharded loader, runtime, and adapter."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import soundfile as sf
from mlx.utils import tree_flatten
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from mlx_speech.generation.ming_tts import MingReference, MingTTSRuntime
from mlx_speech.models.ming_tts.checkpoint import (
    SKIPPED_CHECKPOINT_KEYS,
    remap_non_expert_key,
)
from mlx_speech.models.ming_tts.config import BASE_PROTOCOL, MingTTSConfig
from mlx_speech.models.ming_tts.model import MingTTSModel
from mlx_speech.models.ming_tts.prompt import (
    CONTROL_FIELD_ORDER,
    EMOTION_CONTROL_FIELD_ORDER,
    MingTokenizer,
    PARALINGUISTIC_TAGS,
    add_period,
    build_control_instruction,
    build_multispeaker_prompt_ids,
    build_tts_prompt_ids,
    canonicalize_podcast_script,
    get_semantic_length,
    normalize_task,
    podcast_frame_bounds_to_decode_steps,
    podcast_generation_frame_bounds,
    prepare_text,
    preprosess_text,
    resolve_task_request,
    split_text,
    trim_trailing_silence,
)
from mlx_speech.models.ming_tts.prompt import _join
from mlx_speech.tts._adapters.ming_tts import MingTTSAdapter
from mlx_speech.tts._registry import _resolve_tts_family


def _tiny_config_dict() -> dict:
    return {
        "model_type": "lingv3_tts",
        "llm_config": {
            "model_type": "bailing_moe_v3",
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 8,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 256,
            "rope_theta": 10000.0,
            "use_qkv_bias": False,
            "use_bias": False,
            "eos_token_id": [1, 2],
            "pad_token_id": 0,
            "num_experts": 4,
            "num_shared_experts": 1,
            "num_experts_per_tok": 2,
            "n_group": 2,
            "topk_group": 1,
            "moe_intermediate_size": 16,
            "moe_shared_expert_intermediate_size": 16,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 2.5,
            "norm_topk_prob": True,
            "moe_layer_freq": [0, 1, 1, 1],
            "layer_group_size": 4,
            "q_lora_rank": 16,
            "kv_lora_rank": 16,
            "qk_nope_head_dim": 8,
            "qk_rope_head_dim": 8,
            "v_head_dim": 8,
            "rope_interleave": True,
            "gated_attention_proj_granularity_type": "head_wise",
            "no_kda_lora": True,
            "kda_safe_gate": True,
            "kda_lower_bound": -5.0,
            "short_conv_kernel_size": 4,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
        },
        "audio_config": {
            "sample_rate": 44100,
            "patch_size": 4,
            "enc_kwargs": {
                "input_dim": 16,
                "hop_size": 16,
                "latent_dim": 8,
                "backbone": {
                    "model_type": "qwen2",
                    "hidden_size": 32,
                    "intermediate_size": 48,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "max_position_embeddings": 256,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 1000000.0,
                    "sliding_window": 16,
                    "max_window_layers": 0,
                    "use_sliding_window": True,
                },
            },
            "dec_kwargs": {
                "output_dim": 16,
                "latent_dim": 8,
                "backbone": {
                    "model_type": "qwen2",
                    "hidden_size": 32,
                    "intermediate_size": 48,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "max_position_embeddings": 256,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 1000000.0,
                    "sliding_window": 16,
                    "max_window_layers": 0,
                    "use_sliding_window": True,
                },
            },
        },
        "aggregator_config": {
            "in_channels": 8,
            "hidden_size": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2,
        },
        "flow_config": {
            "z_channels": 8,
            "hidden_size": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_ratio": 2,
        },
        "tts_config": {
            "protocol_version": "thinking_v1",
            "prompt_format": "legacy_antmmf",
            "tokenizer_contract": "legacy_antmmf",
            "sampling_contract": "native_fp32",
            "enable_tts_target_language": True,
            "infer_tts_language_from_text": True,
            "conditioning_mode": "prompt_latent",
            "prompt_eos_token_id": 2,
            "sample_rate": 44100,
            "speaker_embedding_dim": 16,
            "latent_dim": 8,
            "patch_size": 1,
            "history_size": 1,
            "audio_patch_token_id": 10,
            "audio_start_token_id": 11,
            "audio_end_token_id": 12,
            "speaker_start_token_id": 13,
            "speaker_end_token_id": 14,
            "stop_threshold": 0.5,
            "minimum_decode_steps": 2,
            "maximum_decode_steps": 5,
            "decode_alignment": "old_shift",
            "task_contract": "lingv3_sft_multitask_v1",
            "task_decode_alignment": {"podcast": "old_shift"},
            "with_rml": True,
        },
    }


def _write_tiny_tokenizer(model_dir: Path) -> None:
    vocab = {
        "<pad>": 0,
        "<unk>": 1,
        "<|role_end|>": 2,
        "<role>HUMAN</role>": 3,
        "<role>ASSISTANT</role>": 4,
        "hello": 5,
        "world": 6,
        "Please": 7,
        "generate": 8,
        "speech": 9,
        "<audioPatch>": 10,
        "<audio>": 11,
        "</audio>": 12,
        "<spk>": 13,
        "</spk>": 14,
        "speaker_1:": 15,
        "speaker_2:": 16,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.add_special_tokens(["<|role_end|>", "<audioPatch>", "<audio>", "</audio>", "<spk>", "</spk>"])
    tok.save(str(model_dir / "tokenizer.json"))
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|role_end|>"}), encoding="utf-8"
    )


def _mlx_to_upstream_key(mlx_key: str) -> str:
    if mlx_key.startswith("backbone."):
        return "model.model." + mlx_key[len("backbone.") :]
    if mlx_key.startswith("audio."):
        return mlx_key
    if mlx_key.startswith("aggregator."):
        sub = mlx_key[len("aggregator.") :]
        sub = sub.replace("rotary_inv_freq", "rotary_embed.inv_freq")
        sub = sub.replace(".attn.to_out.", ".attn.to_out.0.")
        sub = sub.replace(".mlp.proj_in.", ".mlp.ff.0.0.")
        sub = sub.replace(".mlp.proj_out.", ".mlp.ff.2.")
        return "linear_proj_audio." + sub
    if mlx_key.startswith("flow.dit."):
        sub = mlx_key[len("flow.dit.") :]
        sub = sub.replace("rotary_inv_freq", "rotary_embed.inv_freq")
        sub = sub.replace("c_embedder.", "c_embedder.cond_embedder.")
        sub = sub.replace("t_embedder.fc1.", "t_embedder.time_mlp.0.")
        sub = sub.replace("t_embedder.fc2.", "t_embedder.time_mlp.2.")
        sub = sub.replace(".attn.to_out.", ".attn.to_out.0.")
        sub = sub.replace(".mlp.proj_in.", ".mlp.ff.0.0.")
        sub = sub.replace(".mlp.proj_out.", ".mlp.ff.2.")
        return "flowloss.cfm.model." + sub
    return mlx_key


def _build_synthetic_sharded_bundle(model_dir: Path) -> MingTTSConfig:
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = _tiny_config_dict()
    (model_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    _write_tiny_tokenizer(model_dir)

    cfg = MingTTSConfig.from_dict(cfg_dict)
    template = MingTTSModel(cfg)
    mx.eval(template.parameters())

    upstream_tensors: dict[str, mx.array] = {}
    for key, val in tree_flatten(template.parameters()):
        if ".mlp.experts." in key:
            # Split stacked [E, out, in] back into per-expert upstream tensors.
            parts = key.split(".")
            layer_idx = parts[2]
            proj = parts[5]
            for e in range(cfg.llm.num_experts):
                u_key = f"model.model.layers.{layer_idx}.mlp.experts.{e}.{proj}.weight"
                upstream_tensors[u_key] = val[e].astype(mx.bfloat16)
            continue
        u_key = _mlx_to_upstream_key(key)
        if key.endswith((".attention.q_conv1d.weight", ".attention.k_conv1d.weight", ".attention.v_conv1d.weight")):
            upstream_tensors[u_key] = val.transpose(0, 2, 1).astype(mx.bfloat16)
        elif key.endswith((".attention.A_log", ".attention.dt_bias", ".mlp.gate.expert_bias")):
            upstream_tensors[u_key] = val.astype(mx.float32)
        else:
            # Store buffers like inv_freq and istft.window in BF16 just like upstream!
            upstream_tensors[u_key] = val.astype(mx.bfloat16)

    # Add all 6 skipped upstream tensors to verify the loader drops them cleanly.
    upstream_tensors["model.lm_head.weight"] = mx.zeros((128, 32), dtype=mx.bfloat16)
    upstream_tensors["audio.encoder.encoder.embed_tokens.weight"] = mx.zeros((1, 32), dtype=mx.bfloat16)
    upstream_tensors["audio.encoder.aggregator.embed_tokens.weight"] = mx.zeros((1, 32), dtype=mx.bfloat16)
    upstream_tensors["audio.decoder.decoder.embed_tokens.weight"] = mx.zeros((1, 32), dtype=mx.bfloat16)
    upstream_tensors["audio.encoder.norm.weight"] = mx.ones((32,), dtype=mx.bfloat16)
    upstream_tensors["audio.encoder.norm.bias"] = mx.zeros((32,), dtype=mx.bfloat16)

    all_keys = sorted(upstream_tensors)
    mid = len(all_keys) // 2
    shard1 = {k: upstream_tensors[k] for k in all_keys[:mid]}
    shard2 = {k: upstream_tensors[k] for k in all_keys[mid:]}
    mx.save_safetensors(str(model_dir / "model-00001-of-00002.safetensors"), shard1)
    mx.save_safetensors(str(model_dir / "model-00002-of-00002.safetensors"), shard2)
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    return cfg


def test_config_and_registry_dispatch(tmp_path: Path) -> None:
    cfg_dict = _tiny_config_dict()
    cfg = MingTTSConfig.from_dict(cfg_dict)
    assert cfg.tts.prompt_format == BASE_PROTOCOL
    assert cfg.tts.tokenizer_contract == BASE_PROTOCOL
    assert cfg.pad_align_samples == 64
    assert cfg.llm.attention_layer_type(0) == "linear_attention"
    assert cfg.llm.attention_layer_type(3) == "attention"

    (tmp_path / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    assert _resolve_tts_family(tmp_path) == "ming_tts"

    bad = json.loads(json.dumps(cfg_dict))
    bad["model_type"] = "other"
    with pytest.raises(ValueError, match="model_type"):
        MingTTSConfig.from_dict(bad)

    # Strict validation of boolean and enum protocol fields in tts_config.
    for field, bad_val, pattern in (
        ("with_rml", "false", "boolean"),
        ("decode_alignment", "bogus", "decode_alignment"),
        ("protocol_version", "v99", "protocol_version"),
        ("sampling_contract", "fp8", "sampling_contract"),
    ):
        corrupted = json.loads(json.dumps(cfg_dict))
        corrupted["tts_config"][field] = bad_val
        with pytest.raises(ValueError, match=pattern):
            MingTTSConfig.from_dict(corrupted)


def test_control_json_order_tasks_and_text_helpers() -> None:
    normal = json.loads(build_control_instruction(style="warm"))
    assert tuple(normal["audio_sequence"][0].keys()) == CONTROL_FIELD_ORDER

    emo_req = resolve_task_request(
        "emotion", text="Hello", prompt_audio="ref.wav", emotion="happy"
    )
    assert emo_req.instruction is not None
    emo_json = json.loads(emo_req.instruction)
    assert tuple(emo_json["audio_sequence"][0].keys()) == EMOTION_CONTROL_FIELD_ORDER
    assert emo_json["audio_sequence"][0]["情感"] == "高兴"
    assert emo_req.conditioning == "speaker_only"

    # Aliases and all conditioning contracts
    assert normalize_task("clone") == "seed"
    assert normalize_task("voice_actor") == "ip"
    ip_req = resolve_task_request("ip", text="Hello", ip="UK_George")
    assert ip_req.conditioning == "masked_speaker"
    assert ip_req.include_target_language is False

    ff_req = resolve_task_request("freeform", text="Hi", instruction="Speak softly")
    assert ff_req.instruction == "Speaking instruction: Speak in this style: Speak softly"
    assert ff_req.conditioning == "masked_speaker"

    ff_ref = resolve_task_request(
        "freeform", text="Hi", prompt_audio="a.wav", instruction="Speaking instruction: calm"
    )
    assert ff_ref.conditioning == "speaker_only"

    with pytest.raises(ValueError, match="not a sequence"):
        resolve_task_request(
            "freeform", text="Hi", prompt_audio=["a.wav", "b.wav"], instruction="calm"
        )
    with pytest.raises(ValueError, match="requires language"):
        resolve_task_request(
            "seed", text="Hello", prompt_audio="a.wav", prompt_text="Hi"
        )

    pod_req = resolve_task_request(
        "podcast",
        text="speaker_1: Hi!\nspeaker_2: Hello there.",
        prompt_audio=["a.wav", "b.wav"],
        prompt_text=["First.", "Second."],
    )
    assert pod_req.conditioning == "multi_speaker"
    assert pod_req.prompt_text == " speaker_1:First.\n speaker_2:Second.\n"
    assert pod_req.text == " speaker_1:Hi!\n speaker_2:Hello there.\n"
    min_f, max_f = podcast_generation_frame_bounds(pod_req.text)
    min_s, max_s = podcast_frame_bounds_to_decode_steps(min_f, max_f, 1)
    assert 8 <= min_s <= max_s <= 600

    with pytest.raises(ValueError, match="speaker_N"):
        canonicalize_podcast_script("bad line", 2)

    # Text preprocessing protects paralinguistic tags and strips Markdown
    cleaned = preprosess_text("**Hi** [Laughter](quietly) [link](https://example.com) `code`")
    assert "[Laughter](quietly)" in cleaned
    assert "Hi" in cleaned and "**" not in cleaned and "https://" not in cleaned
    assert add_period("你好，") == "你好。"
    assert add_period("Hello,") == "Hello."
    assert prepare_text("こんにちは", task="multilingual", language="Japanese") == "こんにちは"
    assert len(PARALINGUISTIC_TAGS) == 14

    long_zh = "今天天气非常好，我们去公园散步吧。公园里有很多花朵，微风吹过让人感到非常惬意。"
    frags = split_text(long_zh, max_length=12)
    assert len(frags) >= 2

    # Trim trailing silence keeps fixed tail (0.3s) beyond last active 0.1s frame.
    sr = 1000
    sig = np.concatenate([np.ones(500, dtype=np.float32) * 0.5, np.zeros(1000, dtype=np.float32)])
    trimmed = trim_trailing_silence(sig, sr)
    assert trimmed.shape == (800,)  # 0.5s active + 0.3s tail


def test_prompt_ids_segment_structure_base_v1(tmp_path: Path) -> None:
    _write_tiny_tokenizer(tmp_path)
    cfg = MingTTSConfig.from_dict(_tiny_config_dict())
    tok = MingTokenizer.from_dir(tmp_path)
    tok.validate(cfg.tts, cfg.llm.eos_token_id)

    ids, spk_pos = build_tts_prompt_ids(
        tok,
        "hello world",
        cfg.tts,
        instruction="hello",
        prompt_text="world",
        prompt_latent_tokens=3,
        assistant_instruction=True,
    )
    assert spk_pos is not None
    assert ids[spk_pos - 1 : spk_pos + 2] == [13, 10, 14]
    assert ids[-4:] == [11, 10, 10, 10]
    # Assistant instruction terminated by EOS (2) immediately before <audio> (11)
    assert ids[-5] == 2

    pod_ids, pod_slots = build_multispeaker_prompt_ids(
        tok,
        " speaker_1:hello\n speaker_2:world\n",
        cfg.tts,
        speaker_count=2,
        prompt_text=" speaker_1:hello\n speaker_2:world\n",
        prompt_latent_tokens=2,
    )
    assert len(pod_slots) == 2
    assert pod_ids[-3:] == [11, 10, 10]


def test_sharded_checkpoint_load_and_end_to_end_adapter(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "ming_tiny"
    _build_synthetic_sharded_bundle(bundle_dir)

    for skipped in SKIPPED_CHECKPOINT_KEYS:
        with pytest.raises(ValueError, match="SKIPPED"):
            remap_non_expert_key(skipped)

    model = MingTTSModel.from_dir(bundle_dir, load_speaker_encoder=False)
    # Verify FP32 state preservation on KDA, MoE, RoPE inv_freq, and ISTFT window.
    assert model.backbone.layers[0].attention.A_log.dtype == mx.float32
    assert model.backbone.layers[0].attention.dt_bias.dtype == mx.float32
    assert model.backbone.layers[1].mlp.gate.expert_bias.dtype == mx.float32
    assert model.flow.dit.rotary_inv_freq.dtype == mx.float32
    assert model.aggregator.rotary_inv_freq.dtype == mx.float32
    assert model.audio.decoder.head.istft.window.dtype == mx.float32

    # Attach lightweight deterministic speaker encoder double matching (1, 16) contract.
    class _StubSpeaker:
        def __call__(self, audio, *, sample_rate: int) -> mx.array:
            return mx.ones((1, 16), dtype=mx.float32) * 0.25

    object.__setattr__(model, "speaker_encoder", _StubSpeaker())
    runtime = MingTTSRuntime(model)
    adapter = MingTTSAdapter(runtime)

    # 1. Built-in IP voice (masked_speaker)
    out_ip = adapter.generate("hello world", ip="UK_George", max_new_tokens=3, trim_silence=False)
    assert out_ip.sample_rate == 44100
    assert out_ip.waveform.ndim == 1
    assert out_ip.waveform.shape[0] > 0
    assert bool(mx.all(mx.isfinite(out_ip.waveform)).item())

    # 2. Voice cloning (prompt_latent) with real WAV file
    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), np.sin(np.linspace(0, 20, 4410, dtype=np.float32)) * 0.2, 44100)
    out_clone = adapter.generate(
        "hello world",
        reference_audio=ref_wav,
        reference_text="hello",
        language="English",
        max_new_tokens=3,
        trim_silence=False,
    )
    assert out_clone.waveform.ndim == 1
    assert out_clone.waveform.shape[0] >= 2 * 64

    # 3. Multi-fragment voice_design chains fragment 0 waveform as prompt_latent for fragment 1
    out_vd = runtime.synthesize(
        "hello world. hello world.",
        task="voice_design",
        style="warm calm voice",
        max_length=2,
        max_decode_steps=3,
        trim_silence=False,
    )
    assert len(out_vd.segments) == 2
    assert out_vd.segments[0].prompt_latent_steps == 0
    assert out_vd.segments[1].prompt_latent_steps > 0
    assert out_vd.segments[1].campplus_speaker_rows == 1

    # 4. Podcast multi-speaker
    ref_wav2 = tmp_path / "ref2.wav"
    sf.write(str(ref_wav2), np.cos(np.linspace(0, 20, 4410, dtype=np.float32)) * 0.2, 44100)
    out_pod = adapter.generate(
        "speaker_1: hello\nspeaker_2: world",
        reference_audio=[ref_wav, ref_wav2],
        reference_text=["hello", "world"],
        min_generation_frames=8,
        max_generation_frames=10,
        trim_silence=False,
    )
    assert out_pod.waveform.ndim == 1
    assert out_pod.waveform.shape[0] > 0

    # 5. Missing voice/task raises clear error
    with pytest.raises(ValueError, match="requires a voice or control task"):
        adapter.generate("hello world")

    # 6. Adapter task inference covers dialect, emotion, basic, voice_design, freeform, multilingual
    out_dia = adapter.generate(
        "hello", reference_audio=ref_wav, dialect="cantonese", max_new_tokens=2, trim_silence=False
    )
    assert out_dia.waveform.shape[0] > 0
    out_emo = adapter.generate(
        "hello", reference_audio=ref_wav, emotion="happy", max_new_tokens=2, trim_silence=False
    )
    assert out_emo.waveform.shape[0] > 0
    out_basic = adapter.generate(
        "hello",
        reference_audio=ref_wav,
        speed="中速",
        pitch="中",
        volume="中",
        max_new_tokens=2,
        trim_silence=False,
    )
    assert out_basic.waveform.shape[0] > 0
    out_style = adapter.generate("hello", style="warm voice", max_new_tokens=2, trim_silence=False)
    assert out_style.waveform.shape[0] > 0
    out_ff = adapter.generate("hello", instruction="calmly", max_new_tokens=2, trim_silence=False)
    assert out_ff.waveform.shape[0] > 0
    out_ml = adapter.generate(
        "hello",
        reference_audio=ref_wav,
        reference_text="hello",
        language="ja",
        max_new_tokens=2,
        trim_silence=False,
    )
    assert out_ml.waveform.shape[0] > 0

    with pytest.raises(ValueError, match="min_generation_frames"):
        adapter.generate(
            "speaker_1: hello\nspeaker_2: world",
            reference_audio=[ref_wav, ref_wav2],
            reference_text=["hello", "world"],
            max_new_tokens=10,
        )

    # 7. Regression tests for review findings:
    # (a) In-memory reference array without reference_sample_rate must fail loudly.
    with pytest.raises(ValueError, match="reference_sample_rate"):
        adapter.generate(
            "hello",
            reference_audio=np.zeros(4410, dtype=np.float32),
            reference_text="hello",
            language="English",
            max_new_tokens=2,
        )

    # (b) Direct model.generate_speech aligns unaligned prompt_waveform identically to pre-padded.
    unaligned = mx.array(np.sin(np.linspace(0, 10, 70, dtype=np.float32)))
    aligned = mx.pad(unaligned, [(0, 128 - 70)])
    spk = mx.ones((1, 16), dtype=mx.float32) * 0.25
    res_unaligned = model.generate_speech(
        model.tokenizer,
        "hello",
        spk,
        prompt_waveform=unaligned,
        prompt_text="world",
        target_language="English",
        max_decode_steps=2,
        seed=42,
    )
    res_aligned = model.generate_speech(
        model.tokenizer,
        "hello",
        spk,
        prompt_waveform=aligned,
        prompt_text="world",
        target_language="English",
        max_decode_steps=2,
        seed=42,
    )
    np.testing.assert_allclose(
        np.asarray(res_unaligned.latents), np.asarray(res_aligned.latents), atol=1e-5
    )

    # (c) Exceeding max_position_embeddings fails up front before prefill.
    with pytest.raises(ValueError, match="max_position_embeddings"):
        model.generate_speech(
            model.tokenizer, "hello", spk, max_decode_steps=300, min_decode_steps=2
        )

    # (d) Podcast without task_decode_alignment.podcast in config fails closed.
    orig_align = model.config.tts.task_decode_alignment.pop("podcast")
    try:
        with pytest.raises(RuntimeError, match="task_decode_alignment.podcast"):
            adapter.generate(
                "speaker_1: hello\nspeaker_2: world",
                reference_audio=[ref_wav, ref_wav2],
                reference_text=["hello", "world"],
                min_generation_frames=8,
                max_generation_frames=10,
            )
    finally:
        model.config.tts.task_decode_alignment["podcast"] = orig_align


@pytest.mark.parametrize("alignment", ["old_shift", "unshifted"])
@pytest.mark.parametrize("temperature", [0.0, 0.3])
def test_batched_generate_speech_parity_and_compaction(
    tmp_path: Path, alignment: str, temperature: float
) -> None:
    """generate_speech_batch matches B=1 generate_speech across budgets, seeds, and compaction."""
    bundle_dir = tmp_path / f"ming_{alignment}_{temperature}"
    _build_synthetic_sharded_bundle(bundle_dir)

    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model = MingTTSModel.from_dir(bundle_dir, load_speaker_encoder=False)
        # Initialize distinct non-zero MoE router and expert weights so routing is deterministic.
        rng = np.random.default_rng(101)
        for layer in model.backbone.layers:
            if hasattr(layer.mlp, "gate"):
                layer.mlp.gate.weight = mx.array(
                    rng.standard_normal(layer.mlp.gate.weight.shape).astype(np.float32) * 0.3
                )
                layer.mlp.gate.expert_bias = mx.array(
                    np.linspace(-0.2, 0.2, layer.mlp.gate.expert_bias.shape[0], dtype=np.float32)
                )
        # Cast model to float32 on CPU for tight single-vs-batched numerical parity.
        model.set_dtype(mx.float32)
        mx.eval(model.parameters())

        spk = mx.ones((1, 16), dtype=mx.float32) * 0.25
        prompt_wav = mx.array(np.sin(np.linspace(0, 12, 128, dtype=np.float32)) * 0.2)
        _, vae_key = mx.random.split(mx.random.key(1234))
        p_lat, p_hid, p_hist = model.encode_prompt_audio(prompt_wav, rng_key=vae_key)
        ref = MingReference(
            speaker_embedding=spk,
            prompt_text="world",
            prompt_latent=p_lat,
            prompt_hidden=p_hid,
            latent_history=p_hist,
            speaker_count=1,
        )

        texts = ["hello", "hello world Please generate speech", "world hello"]
        budgets = [2, 5, 3]
        seeds = [11, 22, 33]

        singles = [
            model.generate_speech(
                model.tokenizer,
                text,
                None,
                prepared_reference=ref,
                target_language="English",
                decode_alignment_override=alignment,
                seed=s,
                temperature=temperature,
                max_decode_steps=b,
                min_decode_steps=2,
                stop_threshold=0.99,  # force per-item budget termination & compaction
                flow_steps=4,
            )
            for text, b, s in zip(texts, budgets, seeds, strict=True)
        ]

        batched = model.generate_speech_batch(
            model.tokenizer,
            texts,
            None,
            prepared_reference=ref,
            target_language="English",
            decode_alignment_override=alignment,
            seeds=seeds,
            temperature=temperature,
            max_decode_steps=budgets,
            min_decode_steps=2,
            stop_threshold=0.99,
            flow_steps=4,
        )

        assert len(batched) == len(singles)
        for i, (single, item) in enumerate(zip(singles, batched, strict=True)):
            assert item.num_frames == single.num_frames == budgets[i]
            assert item.stopped == single.stopped
            assert item.finish_reason == single.finish_reason == "length"
            assert item.prompt_token_count == single.prompt_token_count
            np.testing.assert_allclose(
                np.asarray(item.latents), np.asarray(single.latents), atol=1e-4, rtol=1e-4
            )
            np.testing.assert_allclose(
                np.asarray(item.waveform), np.asarray(single.waveform), atol=1e-4, rtol=1e-4
            )
            np.testing.assert_allclose(
                item.stop_probabilities, single.stop_probabilities, atol=1e-4, rtol=1e-4
            )
    finally:
        mx.set_default_device(prev_device)


def test_prepare_reference_and_adapter_generate_batch(tmp_path: Path) -> None:
    """Verify prepare_reference caching, generate_batch splitting and bucketing, and warnings."""
    bundle_dir = tmp_path / "ming_batch"
    _build_synthetic_sharded_bundle(bundle_dir)

    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model = MingTTSModel.from_dir(bundle_dir, load_speaker_encoder=False)
        model.set_dtype(mx.float32)
        mx.eval(model.parameters())

        encode_calls = {"count": 0}

        class _CountingSpeaker:
            def __call__(self, audio, *, sample_rate: int) -> mx.array:
                encode_calls["count"] += 1
                return mx.ones((1, 16), dtype=mx.float32) * 0.25

        object.__setattr__(model, "speaker_encoder", _CountingSpeaker())
        runtime = MingTTSRuntime(model)
        adapter = MingTTSAdapter(runtime)

        ref_wav = tmp_path / "ref.wav"
        ref_wav2 = tmp_path / "ref2.wav"
        sf.write(str(ref_wav), np.sin(np.linspace(0, 12, 4410, dtype=np.float32)) * 0.2, 44100)
        sf.write(str(ref_wav2), np.cos(np.linspace(0, 12, 4410, dtype=np.float32)) * 0.2, 44100)

        # 1. prepare_reference encodes once and matches raw generate/generate_batch identically.
        ref = adapter.prepare_reference(ref_wav, reference_text="hello", seed=1234)
        assert isinstance(ref, MingReference)
        assert encode_calls["count"] == 1
        assert adapter.prepare_reference(ref) is ref

        raw_single = adapter.generate(
            "hello world",
            reference_audio=ref_wav,
            reference_text="hello",
            language="English",
            seed=1234,
            max_new_tokens=3,
            stop_threshold=0.99,
            flow_steps=4,
            trim_silence=False,
        )
        encode_after_raw = encode_calls["count"]
        prep_single = adapter.generate(
            "hello world",
            reference_audio=ref,
            language="English",
            seed=1234,
            max_new_tokens=3,
            stop_threshold=0.99,
            flow_steps=4,
            trim_silence=False,
        )
        # Reusing prepared reference does not call speaker encoder again.
        assert encode_calls["count"] == encode_after_raw
        np.testing.assert_allclose(
            np.asarray(prep_single.waveform), np.asarray(raw_single.waveform), atol=1e-4, rtol=1e-4
        )

        # 2. generate_batch with bucketing (batch_size=2 over 4 texts), order preservation,
        # RuntimeWarning on frame-budget cap, and exact match against standalone generate.
        batch_texts = [
            "hello world Please generate speech",
            "hello world",
            "world",
            "Please generate",
        ]
        with pytest.warns(RuntimeWarning, match="frame budget"):
            batch_outs = adapter.generate_batch(
                batch_texts,
                reference_audio=ref,
                language="English",
                seed=1234,
                max_new_tokens=3,
                stop_threshold=0.99,
                flow_steps=4,
                batch_size=2,
                trim_silence=False,
            )
        assert encode_calls["count"] == encode_after_raw
        assert len(batch_outs) == 4
        assert [out.waveform.shape[0] for out in batch_outs] == [3 * 64] * 4
        np.testing.assert_allclose(
            np.asarray(batch_outs[1].waveform), np.asarray(prep_single.waveform), atol=1e-4, rtol=1e-4
        )

        # 3. Prepared reference with text also works seamlessly on speaker-only emotion task.
        emo_outs = runtime.synthesize_batch(
            ["hello", "world"],
            task="emotion",
            reference_audio=ref,
            emotion="happy",
            max_decode_steps=2,
            flow_steps=4,
            trim_silence=False,
        )
        assert len(emo_outs) == 2
        assert all(out.prompt_latent_steps == 0 for out in emo_outs)

        # Prepared reference without text fails loudly on seed.
        ref_spk_only = adapter.prepare_reference(ref_wav)
        with pytest.raises(ValueError, match="reference_text"):
            adapter.generate("hello", reference_audio=ref_spk_only, language="English")

        # Passing reference_text alongside a prepared MingReference fails loudly.
        with pytest.raises(ValueError, match="already a prepared MingReference"):
            adapter.generate(
                "hello", reference_audio=ref, reference_text="hello", language="English"
            )

        # 4. voice_design follows upstream reference_first per text: a text that splits
        # references its own first fragment; single-fragment texts stay reference-free.
        vd_texts = ["hello", "hello world. hello world."]
        vd_outs = runtime.synthesize_batch(
            vd_texts,
            task="voice_design",
            style="warm calm voice",
            max_length=2,
            max_decode_steps=2,
            flow_steps=4,
            trim_silence=False,
        )
        assert [len(out.segments) for out in vd_outs] == [1, 2]
        assert vd_outs[0].prompt_latent_steps == 0
        assert vd_outs[1].segments[0].prompt_latent_steps == 0
        assert vd_outs[1].segments[1].prompt_latent_steps > 0
        vd_single = runtime.synthesize(
            vd_texts[1],
            task="voice_design",
            style="warm calm voice",
            max_length=2,
            max_decode_steps=2,
            flow_steps=4,
            trim_silence=False,
        )
        np.testing.assert_allclose(
            np.asarray(vd_outs[1].waveform), np.asarray(vd_single.waveform), atol=1e-4, rtol=1e-4
        )

        # 5. Multi-speaker podcast prepare_reference + generate_batch.
        pod_ref = adapter.prepare_reference([ref_wav, ref_wav2], reference_text=["hello", "world"])
        assert pod_ref.speaker_count == 2
        pod_outs = adapter.generate_batch(
            [
                "speaker_1: hello\nspeaker_2: world",
                "speaker_1: world\nspeaker_2: hello",
            ],
            reference_audio=pod_ref,
            min_generation_frames=8,
            max_generation_frames=10,
            flow_steps=4,
            trim_silence=False,
        )
        assert len(pod_outs) == 2

        # 6. Multi-fragment synthesize() auto-batches fragments for seed.
        long_out = runtime.synthesize(
            "hello world. hello world. hello world.",
            task="seed",
            reference_audio=ref,
            target_language="English",
            max_length=2,
            max_decode_steps=2,
            flow_steps=4,
            trim_silence=False,
        )
        assert len(long_out.segments) == 3
        assert long_out.finish_reason in {"eos", "length"}

        # 7. Validation guards.
        with pytest.raises(TypeError, match="sequence of strings"):
            adapter.generate_batch("hello", ip="UK_George")
        assert adapter.generate_batch([], ip="UK_George") == []
        # A per-text budget has no meaning once a text splits; upstream caps each fragment.
        with pytest.raises(TypeError, match="caps every fragment"):
            adapter.generate_batch(
                ["hello", "world"],
                reference_audio=ref,
                language="English",
                max_new_tokens=[2, 3],
            )
    finally:
        mx.set_default_device(prev_device)


def test_generate_batch_splits_each_text_like_generate(tmp_path: Path) -> None:
    """A long text in a batch splits into the same fragments, and audio, as generate alone."""
    bundle_dir = tmp_path / "ming_split"
    _build_synthetic_sharded_bundle(bundle_dir)

    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model = MingTTSModel.from_dir(bundle_dir, load_speaker_encoder=False)
        model.set_dtype(mx.float32)
        mx.eval(model.parameters())

        class _ConstantSpeaker:
            def __call__(self, audio, *, sample_rate: int) -> mx.array:
                return mx.ones((1, 16), dtype=mx.float32) * 0.25

        object.__setattr__(model, "speaker_encoder", _ConstantSpeaker())
        runtime = MingTTSRuntime(model)
        adapter = MingTTSAdapter(runtime)
        ref_wav = tmp_path / "ref.wav"
        sf.write(str(ref_wav), np.sin(np.linspace(0, 12, 4410, dtype=np.float32)) * 0.2, 44100)
        ref = adapter.prepare_reference(ref_wav, reference_text="hello", seed=1234)

        long_text = "hello world. hello world. hello world."
        options = dict(
            reference_audio=ref,
            language="English",
            max_length=2,
            max_new_tokens=2,
            stop_threshold=0.99,
            flow_steps=4,
            trim_silence=False,
        )
        single = runtime.synthesize(
            long_text,
            task="seed",
            reference_audio=ref,
            target_language="English",
            max_length=2,
            max_decode_steps=2,
            stop_threshold=0.99,
            flow_steps=4,
            trim_silence=False,
        )
        assert len(single.segments) == 3

        batch = runtime.synthesize_batch(
            ["world", long_text],
            task="seed",
            reference_audio=ref,
            target_language="English",
            max_length=2,
            max_decode_steps=2,
            stop_threshold=0.99,
            flow_steps=4,
            trim_silence=False,
        )
        assert [len(out.segments) for out in batch] == [1, 3]
        assert batch[1].num_frames == single.num_frames == 3 * 2
        np.testing.assert_allclose(
            np.asarray(batch[1].waveform), np.asarray(single.waveform), atol=1e-4, rtol=1e-4
        )

        with pytest.warns(RuntimeWarning, match="frame budget"):
            adapter_out = adapter.generate_batch(["world", long_text], **options)
        np.testing.assert_allclose(
            np.asarray(adapter_out[1].waveform), np.asarray(single.waveform), atol=1e-4, rtol=1e-4
        )

        # raw_text bypasses splitting, as upstream does.
        raw = runtime.synthesize_batch(
            [long_text],
            task="seed",
            reference_audio=ref,
            target_language="English",
            max_length=2,
            max_decode_steps=2,
            flow_steps=4,
            raw_text=True,
            trim_silence=False,
        )
        assert len(raw[0].segments) == 1
    finally:
        mx.set_default_device(prev_device)


def test_freeform_with_reference_uses_its_first_fragment_as_reference(tmp_path: Path) -> None:
    """Upstream reference_first applies to freeform whether or not a reference is given."""
    bundle_dir = tmp_path / "ming_freeform"
    _build_synthetic_sharded_bundle(bundle_dir)

    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model = MingTTSModel.from_dir(bundle_dir, load_speaker_encoder=False)
        model.set_dtype(mx.float32)
        mx.eval(model.parameters())

        class _ConstantSpeaker:
            def __call__(self, audio, *, sample_rate: int) -> mx.array:
                return mx.ones((1, 16), dtype=mx.float32) * 0.25

        object.__setattr__(model, "speaker_encoder", _ConstantSpeaker())
        runtime = MingTTSRuntime(model)
        ref_wav = tmp_path / "ref.wav"
        sf.write(str(ref_wav), np.sin(np.linspace(0, 12, 4410, dtype=np.float32)) * 0.2, 44100)

        out = runtime.synthesize(
            "hello world. hello world.",
            task="freeform",
            reference_audio=ref_wav,
            instruction="calmly",
            max_length=2,
            max_decode_steps=2,
            flow_steps=4,
            trim_silence=False,
        )
        assert len(out.segments) == 2
        assert out.segments[0].prompt_latent_steps == 0
        assert out.segments[1].prompt_latent_steps > 0
    finally:
        mx.set_default_device(prev_device)


def test_split_text_keeps_spaces_and_absorbs_short_fragments() -> None:
    """Two departures from upstream: no glued "month,fifty", no lone "Cornered," fragment."""
    glued = (
        "Within a single month, fifty-seven banks had moved their dollar books to London, "
        "and the regulators in Washington could not see a single one of those new accounts."
    )
    frags = split_text(glued, 24)
    assert len(frags) > 1
    assert " ".join(frags).split() == glued.split(), frags
    assert _join("He said,", '"No one') == 'He said, "No one'
    assert _join("Wait,", "[Sigh] the") == "Wait, [Sigh] the"
    assert _join("En effet,", "économie") == "En effet, économie"
    assert _join("他说，", "[Sigh]这") == "他说，[Sigh]这"

    orphan = (
        "Cornered, the bank had no choice but to sell every dollar asset it still held at "
        "whatever price the market would pay that afternoon in New York."
    )
    frags = split_text(orphan, 24)
    assert all(get_semantic_length(f) >= 5 for f in frags), frags
    assert frags[0].startswith("Cornered, the bank")
    assert " ".join(frags).split() == orphan.split()

