"""Unit tests for Cohere Transcribe 2 (cohere_asr_v2) pure-MLX implementation."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers

from mlx_speech.align._adapters.cohere_v2 import CohereV2AlignAdapter
from mlx_speech.align._registry import _resolve_align_family
from mlx_speech.asr._adapters.cohere_v2 import CohereV2ASRAdapter
from mlx_speech.asr._registry import _resolve_asr_family
from mlx_speech.generation.cohere_asr_v2 import CohereAsrV2Runtime
from mlx_speech.models.cohere_asr_v2 import (
    CohereAsrV2AlignmentHeadConfig,
    CohereAsrV2Config,
    CohereAsrV2DecoderCache,
    CohereAsrV2DecoderConfig,
    CohereAsrV2EncoderConfig,
    CohereAsrV2FeatureExtractor,
    CohereAsrV2ForConditionalGeneration,
    CohereAsrV2Tokenizer,
    align_chunk_timestamps,
    align_text_across_chunks,
    ctc_forced_align,
    join_chunk_texts,
    load_checkpoint_into_model,
    load_cohere_asr_v2_checkpoint,
    place_word_boundaries,
    sanitize_state_dict,
    validate_checkpoint_against_model,
)
from mlx_speech.models.cohere_asr_v2.checkpoint import CohereAsrV2Checkpoint
from mlx_speech.models.cohere_asr_v2.encoder import CohereAsrV2BatchNorm
from mlx_speech.models.cohere_asr_v2.tokenizer import (
    is_chinese_or_japanese_script,
    split_no_space_units,
)


def _tiny_config(
    *,
    num_mel_bins: int = 16,
    max_position_embeddings: int = 128,
    qk_norm: bool = True,
) -> CohereAsrV2Config:
    return CohereAsrV2Config(
        encoder=CohereAsrV2EncoderConfig(
            hidden_size=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=64,
            subsampling_conv_channels=8,
            num_mel_bins=num_mel_bins,
            conv_kernel_size=3,
            qk_norm=qk_norm,
        ),
        decoder=CohereAsrV2DecoderConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=64,
            max_position_embeddings=max_position_embeddings,
            encoder_hidden_size=32,
        ),
        alignment_head=CohereAsrV2AlignmentHeadConfig(
            word_timestamp_layer=1,
            vocab_size=32,
            word_boundary_layer=2,
            hidden_size=16,
            kernel_size=3,
            word_boundary_dilations=(1, 2),
        ),
        vocab_size=64,
        decoder_start_token_id=10,
    )


def _build_synthetic_tokenizers() -> CohereAsrV2Tokenizer:
    main_vocab = {
        "<unk>": 0,
        "<pad>": 2,
        "<|endoftext|>": 3,
        "<|startoftranscript|>": 4,
        "<|pnc|>": 5,
        "<|startofcontext|>": 7,
        "▁": 10,
        "<|unklang|>": 11,
        "<|en|>": 12,
        "<|zh|>": 13,
        "<|ja|>": 14,
        "<|verbatim|>": 15,
        "<|clean|>": 16,
        "▁hello": 20,
        "▁world": 21,
        "你": 22,
        "好": 23,
        "银": 24,
        "行": 25,
        "が": 26,
    }
    main_tok = Tokenizer(models.WordLevel(vocab=main_vocab, unk_token="<unk>"))
    main_tok.normalizer = normalizers.Sequence(
        [normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")]
    )
    main_tok.pre_tokenizer = pre_tokenizers.Metaspace(
        replacement="▁", prepend_scheme="never", split=True
    )
    main_tok.decoder = decoders.Metaspace(replacement="▁")
    main_tok.add_special_tokens(
        [
            "<|endoftext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|startofcontext|>",
            "<|unklang|>",
            "<|en|>",
            "<|zh|>",
            "<|ja|>",
            "<|verbatim|>",
            "<|clean|>",
        ]
    )

    align_vocab = {
        "<unk>": 0,
        "hello": 1,
        "world": 2,
        "你": 3,
        "好": 4,
        "银": 5,
        "行": 6,
        "が": 7,
        "▁": 31,  # blank_id = vocab_size - 1
    }
    align_tok = Tokenizer(models.WordLevel(vocab=align_vocab, unk_token="<unk>"))
    align_tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return CohereAsrV2Tokenizer(main_tok, align_tok)


def _tiny_runtime(
    *, max_position_embeddings: int = 128, compile_decode: bool = True
) -> CohereAsrV2Runtime:
    mx.random.seed(11)
    cfg = _tiny_config(num_mel_bins=128, max_position_embeddings=max_position_embeddings)
    model = CohereAsrV2ForConditionalGeneration(cfg)
    model.set_dtype(mx.float32)
    model.eval()
    fe = CohereAsrV2FeatureExtractor(dither=0.0, max_audio_clip_s=2.0, overlap_chunk_second=0.5)
    tok = _build_synthetic_tokenizers()
    return CohereAsrV2Runtime(
        model=model,
        feature_extractor=fe,
        tokenizer=tok,
        config=cfg,
        dtype=mx.float32,
        compile_decode=compile_decode,
    )


def test_config_round_trip_and_validation() -> None:
    cfg = _tiny_config()
    restored = CohereAsrV2Config.from_dict(cfg.to_dict())
    assert restored == cfg

    enc_override = CohereAsrV2EncoderConfig.from_dict(
        {"hidden_size": 32, "num_attention_heads": 4, "head_dim": 16}
    )
    assert enc_override.head_dim == 16
    assert enc_override.to_dict()["head_dim"] == 16

    with pytest.raises(ValueError, match="cohere_asr_v2"):
        CohereAsrV2Config.from_dict({"model_type": "cohere_asr"})
    with pytest.raises(ValueError, match="power of two"):
        CohereAsrV2EncoderConfig(subsampling_factor=9)
    with pytest.raises(ValueError, match="odd"):
        CohereAsrV2AlignmentHeadConfig(kernel_size=4)
    with pytest.raises(ValueError, match="word_timestamp_layer"):
        CohereAsrV2Config(
            encoder=CohereAsrV2EncoderConfig(num_hidden_layers=4, hidden_size=32, num_attention_heads=4),
            decoder=CohereAsrV2DecoderConfig(vocab_size=64, hidden_size=32, num_attention_heads=4, num_key_value_heads=2),
            alignment_head=CohereAsrV2AlignmentHeadConfig(word_timestamp_layer=4, word_boundary_layer=2),
            vocab_size=64,
        )
    with pytest.raises(ValueError, match="vocab_size"):
        CohereAsrV2Config(
            encoder=CohereAsrV2EncoderConfig(num_hidden_layers=4, hidden_size=32, num_attention_heads=4),
            decoder=CohereAsrV2DecoderConfig(vocab_size=32, hidden_size=32, num_attention_heads=4, num_key_value_heads=2),
            alignment_head=CohereAsrV2AlignmentHeadConfig(word_timestamp_layer=1, word_boundary_layer=2),
            vocab_size=64,
        )


def test_registry_dispatches_cohere_asr_v2(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "cohere_asr_v2"}), encoding="utf-8"
    )
    assert _resolve_asr_family(tmp_path) == "cohere_v2"
    assert _resolve_align_family(tmp_path) == "cohere_v2"


def test_sanitize_state_dict_nemo_and_hf_layouts() -> None:
    nemo_weights = {
        "preprocessor.featurizer.fb": mx.zeros((1, 128, 257)),
        "encoder.layers.0.conv.batch_norm.num_batches_tracked": mx.array(0, dtype=mx.int64),
        "encoder.pre_encode.conv.0.weight": mx.zeros((8, 1, 3, 3)),
        "encoder.pre_encode.conv.2.weight": mx.zeros((8, 1, 3, 3)),
        "encoder.layers.0.self_attn.linear_q.weight": mx.zeros((32, 32)),
        "encoder.layers.0.conv.pointwise_conv1.weight": mx.zeros((64, 32, 1)),
        "encoder.layers.0.conv.depthwise_conv.weight": mx.zeros((32, 1, 3)),
        "encoder.final_norm.weight": mx.ones((32,)),
        "transf_decoder._decoder.embedding.token_embedding.weight": mx.zeros((64, 32)),
        "transf_decoder._decoder.encoder_bridge.weight": mx.zeros((32, 32)),
        "transf_decoder._decoder.layers.0.self_attention.k_proj.weight": mx.zeros((16, 32)),
        "transf_decoder._decoder.layers.0.cross_attention.q_norm.weight": mx.ones((8,)),
        "aux_ctc.heads.8.net.1.weight": mx.zeros((32, 32, 1)),
        "aux_ctc.heads.16.net.1.weight": mx.zeros((32, 32, 1)),  # extra head skipped
        "aux_ctc.boundary_head.sub": mx.zeros((8, 16)),
        "aux_ctc.boundary_head.mel_proj.weight": mx.zeros((16, 16, 5)),
        "aux_ctc.boundary_head.blocks.0.pw.weight": mx.zeros((16, 16, 1)),
        "aux_ctc.boundary_head.out.weight": mx.zeros((2, 16, 1)),
    }
    sanitized, skipped, renamed = sanitize_state_dict(nemo_weights, word_timestamp_layer=8)
    assert set(skipped) == {
        "preprocessor.featurizer.fb",
        "encoder.layers.0.conv.batch_norm.num_batches_tracked",
        "aux_ctc.heads.16.net.1.weight",
    }
    assert len(sanitized) == 15
    assert len(renamed) == 14
    assert sanitized["encoder.subsampling.conv0.weight"].shape == (8, 3, 3, 1)
    assert sanitized["encoder.subsampling.dw_weight_0"].shape == (8, 3, 3, 1)
    assert sanitized["encoder.layers.0.conv.pointwise_conv1.weight"].shape == (64, 32)
    assert sanitized["encoder.layers.0.conv.dw_weight"].shape == (32, 3, 1)
    assert sanitized["alignment_head.ctc_head.weight"].shape == (32, 32)
    assert sanitized["alignment_head.mel_proj.weight"].shape == (16, 5, 16)
    assert sanitized["alignment_head.blocks.0.pw.weight"].shape == (16, 16)
    assert sanitized["alignment_head.classifier.weight"].shape == (2, 16)

    # HF transformers save_pretrained() layout remapping
    hf_weights = {
        "proj_out.weight": mx.zeros((64, 32)),
        "model.encoder.subsampler.layers.0.weight": mx.zeros((8, 1, 3, 3)),
        "model.encoder.subsampler.layers.2.weight": mx.zeros((8, 1, 3, 3)),
        "model.encoder.subsampler.linear.weight": mx.zeros((32, 16)),
        "model.encoder.layers.0.conv.depthwise_conv.weight": mx.zeros((32, 1, 3)),
        "model.encoder.out_norm.weight": mx.ones((32,)),
        "model.multi_modal_projector.linear.weight": mx.zeros((32, 32)),
        "model.decoder.embed_tokens.weight": mx.zeros((64, 32)),
        "alignment_head.word_timestamp_head.8.weight": mx.zeros((32, 32, 1)),
        "alignment_head.projector.encoder_projection.weight": mx.zeros((16, 32)),
        "alignment_head.projector.subframe_embeddings": mx.zeros((8, 16)),
        "alignment_head.projector.mel_projection.weight": mx.zeros((16, 16, 5)),
        "alignment_head.word_boundary_head.blocks.0.pointwise_conv.weight": mx.zeros((16, 16, 1)),
        "alignment_head.word_boundary_head.classifier.weight": mx.zeros((2, 16, 1)),
    }
    hf_san, hf_skip, _ = sanitize_state_dict(hf_weights, word_timestamp_layer=8)
    assert "proj_out.weight" in hf_skip
    assert "decoder.encoder_bridge.weight" in hf_san
    assert "alignment_head.ctc_head.weight" in hf_san
    assert hf_san["alignment_head.blocks.0.pw.weight"].shape == (16, 16)
    assert hf_san["alignment_head.classifier.weight"].shape == (2, 16)


def test_load_cohere_asr_v2_checkpoint_mlx_format_and_fp8_exclusion(tmp_path: Path) -> None:
    cfg = _tiny_config()
    model = CohereAsrV2ForConditionalGeneration(cfg)
    params = tree_flatten(model.parameters(), destination={})
    mx.eval(list(params.values()))

    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    mx.save_safetensors(str(tmp_path / "model.safetensors"), params, metadata={"format": "mlx"})
    # Auxiliary fp8_scales.safetensors must be ignored
    mx.save_safetensors(str(tmp_path / "fp8_scales.safetensors"), {"dummy": mx.ones((1,))})

    ckpt = load_cohere_asr_v2_checkpoint(tmp_path)
    assert ckpt.source_files == (tmp_path / "model.safetensors",)
    model2 = CohereAsrV2ForConditionalGeneration(cfg)
    report = load_checkpoint_into_model(model2, ckpt, strict=True)
    assert report.is_exact_match

    # Strict load raises on missing keys
    bad_ckpt = CohereAsrV2Checkpoint(
        model_dir=tmp_path,
        config=cfg,
        state_dict={},
        source_files=(),
        skipped_keys=(),
        renamed_keys=(),
    )
    with pytest.raises(ValueError, match="Checkpoint alignment failed"):
        load_checkpoint_into_model(model2, bad_ckpt, strict=True)


def test_batch_norm_fp32_inference_safe_at_t1() -> None:
    bn = CohereAsrV2BatchNorm(4, eps=1e-5)
    bn.running_mean = mx.array([0.5, -0.5, 0.0, 1.0], dtype=mx.bfloat16)
    bn.running_var = mx.array([1.68e-5, 1e-4, 1.0, 4.0], dtype=mx.bfloat16)
    bn.weight = mx.ones((4,), dtype=mx.bfloat16)
    bn.bias = mx.zeros((4,), dtype=mx.bfloat16)
    # Must work at T=1 even without calling bn.eval()
    x = mx.array([[[0.5, 0.0, 2.0, 3.0]]], dtype=mx.bfloat16)
    out = bn(x)
    mx.eval(out)
    assert out.dtype == mx.bfloat16
    assert mx.all(mx.isfinite(out))


def test_tiny_model_kv_cache_matches_uncached_decode() -> None:
    mx.random.seed(7)
    cfg = _tiny_config()
    model = CohereAsrV2ForConditionalGeneration(cfg)
    model.eval()

    mel = mx.random.normal((1, 33, cfg.encoder.num_mel_bins))
    mask = mx.array([[True] * 32 + [False]], dtype=mx.bool_)
    enc_states, enc_mask, align_logits = model.encode(mel, mask, return_alignment_logits=True)
    assert enc_mask is not None
    assert align_logits is not None
    assert align_logits.word_timestamp_logits is not None
    assert align_logits.word_boundary_logits is not None

    # Early-exit alignment_only must match full-encode alignment logits identically
    _, _, align_only = model.encode(
        mel, mask, return_alignment_logits=True, alignment_only=True
    )
    assert align_only is not None
    mx.eval(
        align_logits.word_timestamp_logits,
        align_logits.word_boundary_logits,
        align_only.word_timestamp_logits,
        align_only.word_boundary_logits,
    )
    assert mx.allclose(
        align_logits.word_timestamp_logits, align_only.word_timestamp_logits, atol=1e-6
    )
    assert mx.allclose(
        align_logits.word_boundary_logits, align_only.word_boundary_logits, atol=1e-6
    )

    valid_enc = int(enc_mask[0].sum().item())
    enc_valid = enc_states[:, :valid_enc, :]

    tokens = [5, 12, 3, 21, 9, 17, 44, 2, 19]
    seq_mx = mx.array([tokens], dtype=mx.int32)
    uncached = model.decode(seq_mx, encoder_states=enc_valid)

    cache_dyn = model.prepare_decoder_cache(enc_valid, capacity=16)
    prefill_dyn = model.decode(seq_mx[:, :4], cache=cache_dyn)
    dyn_steps = [prefill_dyn]
    for idx in range(4, len(tokens)):
        dyn_steps.append(model.decode(seq_mx[:, idx : idx + 1], cache=cache_dyn))
    cached_dyn = mx.concatenate(dyn_steps, axis=1)

    cache_static = model.prepare_decoder_cache(enc_valid, capacity=16)
    prefill_st = model.decode(seq_mx[:, :4], cache=cache_static)
    st_steps = [prefill_st]
    sk, sv = cache_static.self_keys, cache_static.self_values
    for idx in range(4, len(tokens)):
        # Also exercise int and 1-D mx.array pos normalization in step_static
        pos_arg = idx if idx % 2 == 0 else mx.array([idx], dtype=mx.int32)
        lg, sk, sv = model.decoder.step_static(
            seq_mx[:, idx : idx + 1],
            pos_arg,
            sk,
            sv,
            cache_static.cross_keys,
            cache_static.cross_values,
        )
        st_steps.append(lg)
    cached_static = mx.concatenate(st_steps, axis=1)

    enc_padded = mx.pad(enc_valid, [(0, 0), (0, 4), (0, 0)])
    enc_pad_mask = mx.array([[True] * valid_enc + [False] * 4], dtype=mx.bool_)
    cache_masked = model.prepare_decoder_cache(enc_padded, capacity=16)
    prefill_m = model.decode(seq_mx[:, :4], encoder_mask=enc_pad_mask, cache=cache_masked)
    m_steps = [prefill_m]
    skm, svm = cache_masked.self_keys, cache_masked.self_values
    for idx in range(4, len(tokens)):
        lg, skm, svm = model.decoder.step_static(
            seq_mx[:, idx : idx + 1],
            mx.array(idx, dtype=mx.int32),
            skm,
            svm,
            cache_masked.cross_keys,
            cache_masked.cross_values,
            encoder_mask=enc_pad_mask,
        )
        m_steps.append(lg)
    cached_masked = mx.concatenate(m_steps, axis=1)

    mx.eval(uncached, cached_dyn, cached_static, cached_masked)
    assert mx.allclose(cached_dyn, cached_static, atol=1e-4, rtol=1e-4)
    assert mx.allclose(cached_dyn, cached_masked, atol=1e-4, rtol=1e-4)
    assert mx.all(uncached.argmax(-1) == cached_dyn.argmax(-1))
    with mx.stream(mx.cpu):
        uncached_cpu = model.decode(seq_mx, encoder_states=enc_valid)
        cache_cpu = model.prepare_decoder_cache(enc_valid, capacity=16)
        pref_cpu = model.decode(seq_mx[:, :4], cache=cache_cpu)
        cpu_steps = [pref_cpu] + [
            model.decode(seq_mx[:, i : i + 1], cache=cache_cpu) for i in range(4, len(tokens))
        ]
        cached_cpu = mx.concatenate(cpu_steps, axis=1)
        mx.eval(uncached_cpu, cached_cpu)
    assert mx.allclose(uncached_cpu, cached_cpu, atol=1e-4, rtol=1e-4)


def test_decoder_cache_growth_and_overflow() -> None:
    cache = CohereAsrV2DecoderCache.allocate(
        num_layers=2,
        batch_size=1,
        num_kv_heads=2,
        capacity=8,
        head_dim=4,
        dtype=mx.float32,
        cross_keys=[],
        cross_values=[],
    )
    cache.self_keys[0][:, :, :3, :] = 1.0
    cache.ensure_capacity(10, step=8, max_capacity=32)
    assert cache.capacity == 16
    assert cache.self_keys[0].shape == (1, 2, 16, 4)
    assert float(cache.self_keys[0][:, :, :3, :].min().item()) == 1.0

    with pytest.raises(ValueError, match="exceeds max_position_embeddings"):
        cache.ensure_capacity(33, step=8, max_capacity=32)


def test_validate_checkpoint_exact_match() -> None:
    cfg = _tiny_config()
    model = CohereAsrV2ForConditionalGeneration(cfg)
    params = tree_flatten(model.parameters(), destination={})
    ckpt = CohereAsrV2Checkpoint(
        model_dir=Path("."),
        config=cfg,
        state_dict=params,
        source_files=(),
        skipped_keys=(),
        renamed_keys=(),
    )
    report = validate_checkpoint_against_model(model, ckpt)
    assert report.is_exact_match


def test_feature_extractor_shapes_chunking_and_2d_rejection() -> None:
    fe = CohereAsrV2FeatureExtractor(dither=0.0)
    rng = np.random.default_rng(0)
    wav = rng.standard_normal(16000).astype(np.float32) * 0.1
    feat, mask = fe(wav)
    assert feat.shape == (101, 128)
    assert mask.shape == (101,)
    assert int(mask.sum()) == 100
    assert np.all(feat[100] == 0.0)

    # Channel-first (2, T) and channel-last (T, 2) must raise instead of silently collapsing time
    with pytest.raises(ValueError, match="1D mono waveform"):
        fe(np.zeros((2, 16000), dtype=np.float32))
    with pytest.raises(ValueError, match="1D mono waveform"):
        fe.process_audio(np.zeros((16000, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="non-empty"):
        fe(np.zeros((0,), dtype=np.float32))

    # Long audio (> 35 - 5 = 30s) splits into chunks
    long_wav = rng.standard_normal(40 * 16000).astype(np.float32) * 0.1
    chunks = fe.process_audio(long_wav)
    assert len(chunks) >= 2


def test_ctc_forced_align_neg_inf_and_boundary_dp() -> None:
    blank = 3
    logits = np.full((8, 4), -5.0, dtype=np.float32)
    path_tokens = [3, 0, 1, 3, 1, 2, 2, 3]
    for t, tok in enumerate(path_tokens):
        logits[t, tok] = 5.0
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))

    frame_labels, spans = ctc_forced_align(log_probs, [0, 1, 1, 2], blank=blank)
    assert frame_labels.tolist() == path_tokens
    assert spans == [(1, 2), (2, 3), (4, 5), (5, 7)]

    # Verify -np.inf entries in log_probs don't lose to unreachable states
    lp_inf = log_probs.copy()
    lp_inf[0, 1] = -np.inf
    _, spans_inf = ctc_forced_align(lp_inf, [0, 1, 1, 2], blank=blank)
    assert spans_inf == [(1, 2), (2, 3), (4, 5), (5, 7)]

    # All-(-inf) terminal scores raise instead of returning (-1, -1) spans
    with pytest.raises(ValueError, match="non-finite"):
        ctc_forced_align(np.full((2, 4), -np.inf, dtype=np.float32), [0], blank=blank)

    with pytest.raises(ValueError, match="Too few frames"):
        ctc_forced_align(log_probs[:3], [0, 1, 1, 2], blank=blank)

    start_scores = np.full((50,), -5.0, dtype=np.float64)
    end_scores = np.full((50,), -5.0, dtype=np.float64)
    start_scores[10] = 0.0
    end_scores[20] = 0.0
    start_scores[25] = 0.0
    end_scores[38] = 0.0
    placed = place_word_boundaries(
        start_scores, end_scores, [(8.0, 22.0), (24.0, 40.0)], window=10.0, penalty=0.01, min_duration=5
    )
    assert placed == [(10, 20), (25, 38)]

    infeasible = place_word_boundaries(
        start_scores[:8], end_scores[:8], [(0.0, 4.0), (4.0, 7.0)], window=5.0, penalty=0.05, min_duration=6
    )
    assert infeasible is None


def test_align_chunk_gpu_vs_numpy_and_across_chunks_mx_arrays() -> None:
    tok = _build_synthetic_tokenizers()
    # 10 encoder frames (80 mel frames), vocab 32 (blank=31), targets: "hello world" -> [1, 2]
    rng = np.random.default_rng(42)
    ts_np = rng.normal(size=(10, 32)).astype(np.float32)
    ts_np[2:4, 1] = 8.0
    ts_np[6:8, 2] = 8.0
    ts_np[[0, 1, 4, 5, 8, 9], 31] = 8.0
    wb_np = np.full((80, 2), -2.0, dtype=np.float32)
    wb_np[18, 0] = 4.0
    wb_np[30, 1] = 4.0
    wb_np[50, 0] = 4.0
    wb_np[64, 1] = 4.0

    res_np = align_chunk_timestamps("hello world", ts_np, wb_np, 80, tokenizer=tok, language="en")
    res_mx = align_chunk_timestamps(
        "hello world", mx.array(ts_np), mx.array(wb_np), 80, tokenizer=tok, language="en"
    )
    assert res_np == res_mx
    assert [w.text for w in res_mx.words] == ["hello", "world"]

    # Too-few-frames path returns unaligned_words + alignment_error
    res_short = align_chunk_timestamps(
        "hello world hello world", ts_np[:1], wb_np[:8], 8, tokenizer=tok, language="en"
    )
    assert res_short.words == []
    assert len(res_short.unaligned_words) == 4
    assert res_short.alignment_error is not None

    # Multi-chunk align_text_across_chunks with bfloat16 mx.array logits (H1 regression)
    ts_c1 = ts_np.copy()
    ts_c1[6:8, 2] = -2.0
    ts_c1[6:10, 31] = 8.0
    ts_c2 = ts_np.copy()
    ts_c2[0:4, 1] = -2.0
    ts_c2[0:4, 31] = 8.0
    res_multi = align_text_across_chunks(
        "hello world",
        [mx.array(ts_c1, dtype=mx.bfloat16), mx.array(ts_c2, dtype=mx.bfloat16)],
        [mx.array(wb_np, dtype=mx.bfloat16), mx.array(wb_np, dtype=mx.bfloat16)],
        [80, 80],
        tokenizer=tok,
        language="en",
    )
    assert [w.text for w in res_multi.words] == ["hello", "world"]
    assert res_multi.words[0].end_s < res_multi.words[1].start_s
    assert res_multi.unaligned_words == []


def test_tokenizer_validation_and_unicode_edge_cases() -> None:
    tok = _build_synthetic_tokenizers()
    assert tok.get_decoder_prompt_ids("en", "verbatim") == [10, 7, 4, 5, 15, 12]
    assert tok.get_decoder_prompt_ids(None, "clean") == [10, 7, 4, 5, 16, 11]

    with pytest.raises(ValueError, match="Unsupported language"):
        tok.get_decoder_prompt_ids("Chinese")
    with pytest.raises(ValueError, match="Unsupported transcript_mode"):
        tok.get_decoder_prompt_ids("en", "raw")
    with pytest.raises(ValueError, match="Unsupported language"):
        tok.map_to_ctc_labels("你好", language="Chinese")

    assert is_chinese_or_japanese_script("今天天气很好。")
    assert not is_chinese_or_japanese_script("Hello world today.")
    assert join_chunk_texts(["Hello", "world"], language="en") == "Hello world"
    assert join_chunk_texts(["你好", "世界"], language="zh") == "你好世界"
    assert join_chunk_texts(["你好", "世界"], language=None) == "你好世界"

    # Byte-fallback CJK chars, NFD Japanese dakuten, katakana middle dot, 〇 / 々, decimals
    assert split_no_space_units("去银行开户，收款地址。") == [
        "去", "银", "行", "开", "户", "收", "款", "地", "址",
    ]
    assert split_no_space_units("29岁的玛拉·巴拉斯穿T恤衫") == [
        "29", "岁", "的", "玛", "拉", "巴", "拉", "斯", "穿", "T", "恤", "衫",
    ]
    assert split_no_space_units("只剩3.14%，比SHA-256和BC1快。") == [
        "只", "剩", "3.14", "比", "SHA-256", "和", "BC1", "快",
    ]
    # NFD Japanese "か\u3099" -> single NFC "が", U+30FB middle dot excluded, 〇 / 々 split singly
    assert split_no_space_units("か\u3099マリア・カラス二〇〇八年人々") == [
        "が", "マ", "リ", "ア", "カ", "ラ", "ス", "二", "〇", "〇", "八", "年", "人", "々",
    ]
    # NFD accented Latin stays intact, orphan Mn after kana does not become bare unit (M1)
    assert split_no_space_units("在cafe\u0301里") == ["在", "café", "里"]
    assert split_no_space_units("あ\u3099い\u3099") == ["あ", "い"]


def test_tiny_runtime_decode_bounds_chunks_and_adapters() -> None:
    rt = _tiny_runtime(max_position_embeddings=16, compile_decode=True)
    rng = np.random.default_rng(1)
    wav_1s = rng.standard_normal(16000).astype(np.float32) * 0.1

    # max_new_tokens=0 skips decode cleanly without crashing
    res0 = rt.transcribe(wav_1s, language="en", max_new_tokens=0, return_timestamps=True)
    assert res0.tokens == []
    assert res0.text == ""
    assert res0.words == []

    # max_new_tokens > max_position_embeddings - prompt_len clamps instead of overflowing KV cache
    res_clamp = rt.transcribe(wav_1s, language="en", max_new_tokens=500)
    assert len(res_clamp.tokens) <= 16 - 6

    # Multi-chunk (> 2.0 - 0.5 = 1.5s) transcribe with timestamps and standalone align
    wav_3s = rng.standard_normal(3 * 16000).astype(np.float32) * 0.1
    res_multi = rt.transcribe(wav_3s, language="en", max_new_tokens=3, return_timestamps=True)
    assert isinstance(res_multi.text, str)

    al_multi = rt.align(wav_3s, "hello world", language="en")
    assert [w.text for w in al_multi.words] == ["hello", "world"]

    # bfloat16 mx.array waveform and bfloat16 multi-chunk alignment work without PEP 3118 error (H1)
    rt.model.alignment_head.set_dtype(mx.bfloat16)
    res_bf16 = rt.transcribe(mx.array(wav_1s, dtype=mx.bfloat16), language="en", max_new_tokens=2)
    assert isinstance(res_bf16.text, str)
    al_bf16 = rt.align(wav_3s, "hello world", language="en")
    assert [w.text for w in al_bf16.words] == ["hello", "world"]

    # Non-finite waveform raises cleanly (L4)
    bad_wav = wav_1s.copy()
    bad_wav[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        rt.transcribe(bad_wav, language="en")

    # Invalid language fails fast in align()
    with pytest.raises(ValueError, match="Unsupported language"):
        rt.align(wav_1s, "你好", language="Chinese")

    # Public adapters: ASR + Align happy path and Align failure paths
    asr_adapter = CohereV2ASRAdapter(rt)
    out = asr_adapter.generate(wav_1s, language=None, max_new_tokens=2)
    assert out.language == "auto"

    align_adapter = CohereV2AlignAdapter(rt)
    items = align_adapter.generate(wav_1s, "hello world", language="en")
    assert [it.text for it in items] == ["hello", "world"]

    # Punctuation-only text raises ValueError in AlignAdapter
    with pytest.raises(ValueError, match="no alignable"):
        align_adapter.generate(wav_1s, "。。。", language="zh")

    # Too-short audio raises ValueError instead of silently returning []
    tiny_wav = rng.standard_normal(400).astype(np.float32) * 0.1
    with pytest.raises(ValueError, match="Forced alignment failed"):
        align_adapter.generate(tiny_wav, "hello world hello world hello world", language="en")


def test_mixed_precision_quantization_save_reload_roundtrip(tmp_path: Path) -> None:
    import mlx.nn as nn

    from mlx_speech.models.cohere_asr_v2 import (
        CohereAsrV2ForConditionalGeneration,
        CohereAsrV2QuantizationConfig,
        get_cohere_asr_v2_quantization,
        load_checkpoint_into_model,
        load_cohere_asr_v2_checkpoint,
        quantize_cohere_asr_v2_model,
        save_cohere_asr_v2_model,
    )

    cfg = _tiny_config()

    model = CohereAsrV2ForConditionalGeneration(cfg)
    model.set_dtype(mx.bfloat16)
    model.alignment_head.set_dtype(mx.float32)
    model.eval()

    qcfg = CohereAsrV2QuantizationConfig(
        bits=6,
        group_size=32,
        mode="affine",
        high_precision_encoder_layers=(0, 3),
        high_precision_bits=8,
        high_precision_group_size=32,
        quantize_decoder=False,
        quantize_embeddings=False,
        recipe="mix6-test",
    )
    quantize_cohere_asr_v2_model(model, qcfg)
    mx.eval(model.parameters())

    # Verify mixed precision placement
    assert isinstance(model.encoder.layers[0].self_attn.q_proj, nn.QuantizedLinear)
    assert model.encoder.layers[0].self_attn.q_proj.bits == 8
    assert model.encoder.layers[0].self_attn.q_proj.group_size == 32
    assert isinstance(model.encoder.layers[1].self_attn.q_proj, nn.QuantizedLinear)
    assert model.encoder.layers[1].self_attn.q_proj.bits == 6
    assert model.encoder.layers[1].self_attn.q_proj.group_size == 32
    assert isinstance(model.encoder.layers[3].feed_forward1.down_proj, nn.QuantizedLinear)
    assert model.encoder.layers[3].feed_forward1.down_proj.bits == 8
    assert isinstance(model.decoder.layers[0].self_attn.q_proj, nn.Linear)
    assert isinstance(model.decoder.embed_tokens, nn.Embedding)
    assert isinstance(model.encoder.subsampling.linear, nn.Linear)
    assert isinstance(model.alignment_head.ctc_head, nn.Linear)
    assert model.alignment_head.ctc_head.weight.dtype == mx.float32

    # Stage a fake source directory with supporting files + alignment_tokenizer/
    src_dir = tmp_path / "src"
    (src_dir / "alignment_tokenizer").mkdir(parents=True)
    (src_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src_dir / "alignment_tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src_dir / "fp8_scales.safetensors").write_bytes(b"ignored")

    out_dir = tmp_path / "mlx-6bit"
    save_cohere_asr_v2_model(
        model,
        out_dir,
        config=cfg,
        quantization=qcfg,
        copy_supporting_from=src_dir,
    )
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "tokenizer.json").is_file()
    assert (out_dir / "alignment_tokenizer" / "tokenizer.json").is_file()
    assert not (out_dir / "fp8_scales.safetensors").exists()

    # Reload strictly into a fresh model and verify bit-exact forward parity
    reloaded_ckpt = load_cohere_asr_v2_checkpoint(out_dir)
    loaded_qcfg = get_cohere_asr_v2_quantization(reloaded_ckpt.config)
    assert loaded_qcfg == qcfg

    reloaded = CohereAsrV2ForConditionalGeneration(reloaded_ckpt.config)
    report = load_checkpoint_into_model(reloaded, reloaded_ckpt, strict=True)
    assert report.is_exact_match
    reloaded.eval()

    assert isinstance(reloaded.encoder.layers[0].self_attn.q_proj, nn.QuantizedLinear)
    assert reloaded.encoder.layers[0].self_attn.q_proj.bits == 8
    assert isinstance(reloaded.encoder.layers[1].self_attn.q_proj, nn.QuantizedLinear)
    assert reloaded.encoder.layers[1].self_attn.q_proj.bits == 6
    assert isinstance(reloaded.decoder.layers[0].self_attn.q_proj, nn.Linear)
    assert reloaded.alignment_head.ctc_head.weight.dtype == mx.float32

    feats = mx.random.normal((1, 24, 16)).astype(mx.bfloat16)
    mask = mx.ones((1, 24), dtype=mx.bool_)
    enc_a, _, al_a = model.encode(feats, mask, return_alignment_logits=True, has_padding=False)
    enc_b, _, al_b = reloaded.encode(feats, mask, return_alignment_logits=True, has_padding=False)
    toks = mx.array([[1, 2, 3]], dtype=mx.int32)
    dec_a = model.decode(toks, encoder_states=enc_a)
    dec_b = reloaded.decode(toks, encoder_states=enc_b)
    mx.eval(enc_a, enc_b, dec_a, dec_b, al_a.word_timestamp_logits, al_b.word_timestamp_logits)

    assert np.array_equal(np.asarray(enc_a.astype(mx.float32)), np.asarray(enc_b.astype(mx.float32)))
    assert np.array_equal(np.asarray(dec_a.astype(mx.float32)), np.asarray(dec_b.astype(mx.float32)))
    assert np.array_equal(
        np.asarray(al_a.word_timestamp_logits), np.asarray(al_b.word_timestamp_logits)
    )


def test_quantization_config_validation(tmp_path: Path) -> None:
    from mlx_speech.models.cohere_asr_v2 import (
        CohereAsrV2ForConditionalGeneration,
        CohereAsrV2QuantizationConfig,
        save_cohere_asr_v2_model,
    )

    with pytest.raises(ValueError, match="Unsupported quantization mode"):
        CohereAsrV2QuantizationConfig(mode="int4")
    with pytest.raises(ValueError, match="Unsupported affine bits"):
        CohereAsrV2QuantizationConfig(bits=5)
    with pytest.raises(ValueError, match="Unsupported group_size"):
        CohereAsrV2QuantizationConfig(group_size=16)
    with pytest.raises(ValueError, match="mxfp8 requires"):
        CohereAsrV2QuantizationConfig(mode="mxfp8", bits=6, group_size=32)
    with pytest.raises(ValueError, match="non-negative"):
        CohereAsrV2QuantizationConfig(high_precision_encoder_layers=(-1,))

    cfg = _tiny_config()
    model = CohereAsrV2ForConditionalGeneration(cfg)
    with pytest.raises(ValueError, match="must differ"):
        save_cohere_asr_v2_model(model, tmp_path, config=cfg, copy_supporting_from=tmp_path)
