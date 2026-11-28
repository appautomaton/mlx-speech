"""Unit and float64 oracle tests for pure-Python ONNX reader and MingCampPlus speaker encoder."""

from __future__ import annotations

import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_speech.models.ming_tts.onnx_reader import ONNXGraph, ONNXNode, load_onnx_graph
from mlx_speech.models.ming_tts.speaker import (
    MingCampPlus,
    MingSpeakerEncoder,
    extract_campplus_weights,
)


def _varint(value: int) -> bytes:
    if value < 0:
        value = (1 << 64) + value
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _field_varint(field_no: int, value: int) -> bytes:
    return _varint((field_no << 3) | 0) + _varint(value)


def _field_bytes(field_no: int, payload: bytes) -> bytes:
    return _varint((field_no << 3) | 2) + _varint(len(payload)) + payload


def _field_float(field_no: int, value: float) -> bytes:
    return _varint((field_no << 3) | 5) + struct.pack("<f", value)


def _encode_tensor(name: str, arr: np.ndarray, *, use_raw: bool = True) -> bytes:
    dtype_map = {
        np.dtype("<f4"): 1,
        np.dtype("<i4"): 6,
        np.dtype("<i8"): 7,
        np.dtype("<f8"): 11,
    }
    code = dtype_map[np.dtype(arr.dtype).newbyteorder("<")]
    parts = [_field_varint(1, d) for d in arr.shape]
    parts.append(_field_varint(2, code))
    parts.append(_field_bytes(8, name.encode("utf-8")))
    if use_raw:
        parts.append(_field_bytes(9, arr.astype(arr.dtype.newbyteorder("<")).tobytes()))
    elif code == 1:
        parts.append(_field_bytes(4, arr.astype("<f4").tobytes()))
    elif code == 7:
        packed = b"".join(_varint(int(v)) for v in arr.reshape(-1))
        parts.append(_field_bytes(7, packed))
    return b"".join(parts)


def _encode_attr(name: str, value: object) -> bytes:
    parts = [_field_bytes(1, name.encode("utf-8"))]
    if isinstance(value, float):
        parts.append(_field_float(2, value))
    elif isinstance(value, int):
        parts.append(_field_varint(3, value))
    elif isinstance(value, str):
        parts.append(_field_bytes(4, value.encode("utf-8")))
    elif isinstance(value, (list, tuple)):
        for v in value:
            parts.append(_field_varint(8, int(v)))
    return b"".join(parts)


def _encode_node(
    op_type: str,
    name: str,
    inputs: list[str],
    outputs: list[str],
    attrs: dict[str, object] | None = None,
) -> bytes:
    parts = [_field_bytes(1, x.encode("utf-8")) for x in inputs]
    parts.extend(_field_bytes(2, y.encode("utf-8")) for y in outputs)
    parts.append(_field_bytes(3, name.encode("utf-8")))
    parts.append(_field_bytes(4, op_type.encode("utf-8")))
    for k, v in (attrs or {}).items():
        parts.append(_field_bytes(5, _encode_attr(k, v)))
    return b"".join(parts)


def test_onnx_reader_parses_nodes_attrs_and_initializers(tmp_path: Path) -> None:
    w = np.arange(12, dtype=np.float32).reshape(3, 4)
    b = np.array([-1.5, 0.25, 2.0], dtype=np.float32)
    idx = np.array([-3, 0, 7], dtype=np.int64)

    node = _encode_node(
        "AveragePool",
        "/pool/AveragePool",
        ["in0"],
        ["out0"],
        {"kernel_shape": [100], "strides": [100], "ceil_mode": 1, "epsilon": 1e-5},
    )
    graph = b"".join(
        [
            _field_bytes(1, node),
            _field_bytes(5, _encode_tensor("w", w, use_raw=True)),
            _field_bytes(5, _encode_tensor("b", b, use_raw=False)),
            _field_bytes(5, _encode_tensor("idx", idx, use_raw=False)),
        ]
    )
    model_bytes = _field_varint(1, 9) + _field_bytes(7, graph)
    path = tmp_path / "mini.onnx"
    path.write_bytes(model_bytes)

    parsed = load_onnx_graph(path)
    assert len(parsed.nodes) == 1
    n = parsed.nodes[0]
    assert n.op_type == "AveragePool"
    assert n.name == "/pool/AveragePool"
    assert n.attrs["kernel_shape"] == (100,)
    assert n.attrs["strides"] == (100,)
    assert n.attrs["ceil_mode"] == 1
    assert n.attrs["epsilon"] == pytest.approx(1e-5, rel=1e-6)
    np.testing.assert_array_equal(parsed.initializers["w"], w)
    np.testing.assert_allclose(parsed.initializers["b"], b)
    np.testing.assert_array_equal(parsed.initializers["idx"], idx)


def test_onnx_reader_rejects_missing_graph_and_external_data(tmp_path: Path) -> None:
    bad = tmp_path / "empty.onnx"
    bad.write_bytes(_field_varint(1, 9))
    with pytest.raises(ValueError, match="no GraphProto"):
        load_onnx_graph(bad)

    # External data tensor (field 14 = 1) must raise explicitly.
    ext_tensor = (
        _field_varint(1, 4)
        + _field_varint(2, 1)
        + _field_bytes(8, b"ext_w")
        + _field_varint(14, 1)
    )
    ext_path = tmp_path / "ext.onnx"
    ext_path.write_bytes(_field_bytes(7, _field_bytes(5, ext_tensor)))
    with pytest.raises(ValueError, match="external data"):
        load_onnx_graph(ext_path)

    # FLOAT16 stored in int32_data (field 5) decodes cleanly as float16.
    f16_vals = np.array([1.5, -0.25], dtype=np.float16)
    f16_bits = f16_vals.view(np.uint16).tolist()
    f16_tensor = (
        _field_varint(1, 2)
        + _field_varint(2, 10)
        + _field_bytes(8, b"half_w")
        + b"".join(_field_varint(5, bits) for bits in f16_bits)
    )
    f16_path = tmp_path / "f16.onnx"
    f16_path.write_bytes(_field_bytes(7, _field_bytes(5, f16_tensor)))
    parsed = load_onnx_graph(f16_path)
    np.testing.assert_array_equal(parsed.initializers["half_w"], f16_vals)


def test_ming_campplus_forward_and_speaker_encoder_contract() -> None:
    # Small CAM++ with exact Ming folded-BN structure and 192-dim output.
    model = MingCampPlus(
        feature_dim=16,
        embedding_size=12,
        growth_rate=4,
        bottleneck_size=2,
        initial_channels=8,
        block_layers=(1, 1, 1),
    )
    mx.eval(model.parameters())

    rng = np.random.default_rng(13)
    # 215 frames tests segment_pool across 3 segments (100, 100, 15) after stride-2 tdnn (108 frames -> 100 + 8).
    feats = mx.array(rng.standard_normal((1, 215, 16)).astype(np.float32))
    emb = model(feats)
    mx.eval(emb)
    assert emb.shape == (1, 12)
    assert bool(mx.all(mx.isfinite(emb)).item())

    # Reject wrong feature dimension.
    with pytest.raises(ValueError, match="expects"):
        model(mx.zeros((1, 50, 80), dtype=mx.float32))

    # Speaker encoder must NOT truncate >10s audio (unlike dots.tts SpeakerFrontend).
    full_model = MingCampPlus(
        feature_dim=80,
        embedding_size=16,
        growth_rate=4,
        bottleneck_size=2,
        initial_channels=8,
        block_layers=(1, 1, 1),
    )
    mx.eval(full_model.parameters())
    encoder = MingSpeakerEncoder(full_model)
    long_wav_a = rng.standard_normal(16000 * 12).astype(np.float32) * 0.1
    long_wav_b = long_wav_a.copy()
    long_wav_b[16000 * 10 :] *= -3.0  # change strictly after 10 s
    emb_a = encoder(long_wav_a, sample_rate=16000)
    emb_b = encoder(long_wav_b, sample_rate=16000)
    mx.eval(emb_a, emb_b)
    assert emb_a.shape == (1, 16)
    assert not np.allclose(np.asarray(emb_a), np.asarray(emb_b), rtol=1e-3, atol=0.0)

    with pytest.raises(ValueError, match="empty"):
        encoder(np.zeros((0,), dtype=np.float32), sample_rate=16000)
    with pytest.raises(ValueError, match="non-finite"):
        encoder(np.array([0.0, np.nan], dtype=np.float32), sample_rate=16000)


def test_extract_campplus_weights_maps_complete_synthetic_onnx_graph() -> None:
    """Verify every ONNX node binding and Conv layout transpose without the 18 GB bundle."""
    nodes: list[ONNXNode] = []
    inits: dict[str, np.ndarray] = {}

    def add_conv(name: str, shape: tuple[int, ...], *, bias: bool) -> None:
        w_key = f"{name}.w"
        inits[w_key] = np.zeros(shape, dtype=np.float32)
        inputs = ["x", w_key]
        if bias:
            b_key = f"{name}.b"
            inits[b_key] = np.zeros((shape[0],), dtype=np.float32)
            inputs.append(b_key)
        nodes.append(ONNXNode("Conv", name, tuple(inputs), ("y",), {}))

    def add_bn(name: str, channels: int) -> None:
        keys = [f"{name}.{suffix}" for suffix in ("s", "b", "m", "v")]
        for k in keys:
            inits[k] = np.ones((channels,), dtype=np.float32) if k.endswith((".s", ".v")) else np.zeros((channels,), dtype=np.float32)
        nodes.append(ONNXNode("BatchNormalization", name, ("x", *keys), ("y",), {}))

    add_conv("/head/conv1/Conv", (32, 1, 3, 3), bias=True)
    for layer_no in (1, 2):
        for blk in (0, 1):
            src = f"/head/layer{layer_no}/layer{layer_no}.{blk}"
            add_conv(f"{src}/conv1/Conv", (32, 32, 3, 3), bias=True)
            add_conv(f"{src}/conv2/Conv", (32, 32, 3, 3), bias=True)
            if blk == 0:
                add_conv(f"{src}/shortcut/shortcut.0/Conv", (32, 32, 1, 1), bias=True)
    add_conv("/head/conv2/Conv", (32, 32, 3, 3), bias=True)
    add_conv("/xvector/tdnn/linear/Conv", (128, 320, 5), bias=True)

    channels = 128
    for b_idx, count in enumerate((12, 24, 16)):
        b_no = b_idx + 1
        for d_idx in range(count):
            d_no = d_idx + 1
            src = f"/xvector/block{b_no}/tdnnd{d_no}"
            in_ch = channels + d_idx * 32
            add_bn(f"{src}/nonlinear1/batchnorm/BatchNormalization", in_ch)
            add_conv(f"{src}/linear1/Conv", (128, in_ch, 1), bias=True)
            add_conv(f"{src}/cam_layer/linear_local/Conv", (32, 128, 3), bias=False)
            add_conv(f"{src}/cam_layer/linear1/Conv", (64, 128, 1), bias=True)
            add_conv(f"{src}/cam_layer/linear2/Conv", (32, 64, 1), bias=True)
        channels += count * 32
        t_src = f"/xvector/transit{b_no}"
        add_bn(f"{t_src}/nonlinear/batchnorm/BatchNormalization", channels)
        add_conv(f"{t_src}/linear/Conv", (channels // 2, channels, 1), bias=(b_idx == 2))
        channels //= 2
    add_conv("/xvector/dense/linear/Conv", (192, channels * 2, 1), bias=False)
    add_bn("/xvector/dense/nonlinear/batchnorm/BatchNormalization", 192)

    weights = extract_campplus_weights(ONNXGraph(nodes=tuple(nodes), initializers=inits))
    model = MingCampPlus()
    model.load_weights(list(weights.items()), strict=True)
    assert model.head.conv1.weight.shape == (32, 3, 3, 1)
    assert model.tdnn.weight.shape == (128, 5, 320)
    assert model.dense_norm.weight is None

    # Missing required Conv node fails loudly.
    with pytest.raises(ValueError, match="missing ONNX Conv"):
        extract_campplus_weights(ONNXGraph(nodes=(), initializers={}))
