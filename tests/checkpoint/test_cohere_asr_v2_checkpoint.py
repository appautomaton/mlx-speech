"""Checkpoint loading tests for upstream Cohere Transcribe 2 (2B and Nano)."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import pytest

from mlx_speech.models.cohere_asr_v2 import (
    CohereAsrV2ForConditionalGeneration,
    load_checkpoint_into_model,
    load_cohere_asr_v2_checkpoint,
)

pytestmark = pytest.mark.checkpoint

CHECKPOINTS = (
    ("nano", Path("models/cohere/cohere_transcribe_2_nano/original"), 24, 4, 768, 18),
    ("2b", Path("models/cohere/cohere_transcribe_2/original"), 48, 8, 1280, 24),
)


@pytest.mark.parametrize(
    ("name", "model_dir", "enc_layers", "dec_layers", "enc_dim", "wb_layer"),
    CHECKPOINTS,
)
def test_upstream_checkpoint_loads_strictly(
    name: str,
    model_dir: Path,
    enc_layers: int,
    dec_layers: int,
    enc_dim: int,
    wb_layer: int,
) -> None:
    if not (model_dir / "model.safetensors").is_file():
        pytest.skip(f"Cohere Transcribe 2 ({name}) checkpoint not present: {model_dir}")

    ckpt = load_cohere_asr_v2_checkpoint(model_dir)
    assert ckpt.config.encoder.num_hidden_layers == enc_layers
    assert ckpt.config.encoder.hidden_size == enc_dim
    assert ckpt.config.decoder.num_hidden_layers == dec_layers
    assert ckpt.config.alignment_head.word_boundary_layer == wb_layer
    assert ckpt.config.alignment_head.word_timestamp_layer == 8

    model = CohereAsrV2ForConditionalGeneration(ckpt.config)
    report = load_checkpoint_into_model(model, ckpt, strict=True)
    assert report.is_exact_match
    assert model.encoder.out_norm.weight.dtype == mx.bfloat16


def test_mixed_6bit_checkpoint_loads_strictly() -> None:
    import mlx.nn as nn

    from mlx_speech.models.cohere_asr_v2 import get_cohere_asr_v2_quantization

    model_dir = Path("models/cohere/cohere_transcribe_2/mlx-6bit")
    if not (model_dir / "model.safetensors").is_file():
        pytest.skip(f"Cohere Transcribe 2 mixed 6-bit checkpoint not present: {model_dir}")

    ckpt = load_cohere_asr_v2_checkpoint(model_dir)
    qcfg = get_cohere_asr_v2_quantization(ckpt.config)
    assert qcfg is not None
    assert qcfg.bits == 6
    assert qcfg.group_size == 32
    assert qcfg.high_precision_bits == 8

    model = CohereAsrV2ForConditionalGeneration(ckpt.config)
    report = load_checkpoint_into_model(model, ckpt, strict=True)
    assert report.is_exact_match
    assert isinstance(model.encoder.layers[0].self_attn.q_proj, nn.QuantizedLinear)
    assert model.encoder.layers[0].self_attn.q_proj.bits == 8
    assert isinstance(model.encoder.layers[9].self_attn.q_proj, nn.QuantizedLinear)
    assert model.encoder.layers[9].self_attn.q_proj.bits == 6
    assert isinstance(model.decoder.layers[0].self_attn.q_proj, nn.Linear)
    assert model.decoder.embed_tokens.weight.dtype == mx.bfloat16
    assert model.alignment_head.ctc_head.weight.dtype == mx.float32
