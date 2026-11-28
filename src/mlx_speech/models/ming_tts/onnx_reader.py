"""Minimal pure-Python ONNX protobuf reader for loading ``campplus.onnx``.

Reads ONNX ``ModelProto -> GraphProto`` initializers and node input bindings
directly from bytes without requiring ``onnx`` or ``onnxruntime``.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ONNX TensorProto.DataType enum values supported here.
_ONNX_DTYPES: dict[int, np.dtype] = {
    1: np.dtype("<f4"),  # FLOAT
    6: np.dtype("<i4"),  # INT32
    7: np.dtype("<i8"),  # INT64
    10: np.dtype("<f2"),  # FLOAT16
    11: np.dtype("<f8"),  # DOUBLE
}


@dataclass(frozen=True)
class ONNXNode:
    op_type: str
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: dict[str, object]


@dataclass(frozen=True)
class ONNXGraph:
    nodes: tuple[ONNXNode, ...]
    initializers: dict[str, np.ndarray]


def _read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < end:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("corrupted protobuf varint")
    raise ValueError("truncated protobuf varint")


def _iter_fields(
    buf: memoryview, start: int = 0, end: int | None = None
) -> Iterator[tuple[int, int, int | memoryview]]:
    pos = start
    limit = len(buf) if end is None else end
    while pos < limit:
        tag, pos = _read_varint(buf, pos, limit)
        field_no = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos, limit)
            yield field_no, wire_type, val
        elif wire_type == 1:
            if pos + 8 > limit:
                raise ValueError("truncated 64-bit protobuf field")
            yield field_no, wire_type, buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos, limit)
            if pos + length > limit:
                raise ValueError("truncated length-delimited protobuf field")
            yield field_no, wire_type, buf[pos : pos + length]
            pos += length
        elif wire_type == 5:
            if pos + 4 > limit:
                raise ValueError("truncated 32-bit protobuf field")
            yield field_no, wire_type, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")


def _decode_packed_varints(buf: memoryview) -> list[int]:
    values: list[int] = []
    pos = 0
    end = len(buf)
    while pos < end:
        val, pos = _read_varint(buf, pos, end)
        values.append(val)
    return values


def _parse_tensor(buf: memoryview) -> tuple[str, np.ndarray]:
    dims: list[int] = []
    data_type = 0
    name = ""
    raw_data: memoryview | None = None
    float_chunks: list[memoryview] = []
    int32_vals: list[int] = []
    int64_vals: list[int] = []
    double_chunks: list[memoryview] = []
    data_location = 0

    for field_no, wire, val in _iter_fields(buf):
        if field_no == 1:  # dims (repeated int64)
            if wire == 0:
                dims.append(int(val))  # type: ignore[arg-type]
            elif wire == 2:
                dims.extend(_decode_packed_varints(val))  # type: ignore[arg-type]
        elif field_no == 2 and wire == 0:  # data_type
            data_type = int(val)  # type: ignore[arg-type]
        elif field_no == 4:  # float_data
            if wire == 5:
                float_chunks.append(val)  # type: ignore[arg-type]
            elif wire == 2:
                float_chunks.append(val)  # type: ignore[arg-type]
        elif field_no == 5:  # int32_data
            if wire == 0:
                int32_vals.append(int(val))  # type: ignore[arg-type]
            elif wire == 2:
                int32_vals.extend(_decode_packed_varints(val))  # type: ignore[arg-type]
        elif field_no == 7:  # int64_data
            if wire == 0:
                int64_vals.append(int(val))  # type: ignore[arg-type]
            elif wire == 2:
                int64_vals.extend(_decode_packed_varints(val))  # type: ignore[arg-type]
        elif field_no == 8 and wire == 2:  # name
            name = bytes(val).decode("utf-8")  # type: ignore[arg-type]
        elif field_no == 9 and wire == 2:  # raw_data
            raw_data = val  # type: ignore[assignment]
        elif field_no == 10 and wire in (1, 2):  # double_data
            double_chunks.append(val)  # type: ignore[arg-type]
        elif field_no == 14 and wire == 0:  # data_location (1 = EXTERNAL)
            data_location = int(val)  # type: ignore[arg-type]

    if data_location == 1:
        raise ValueError(f"ONNX tensor {name!r} uses external data, which is unsupported")
    if data_type not in _ONNX_DTYPES:
        raise ValueError(f"ONNX tensor {name!r} uses unsupported data_type={data_type}")
    dtype = _ONNX_DTYPES[data_type]
    shape = tuple(dims)
    expected_size = int(np.prod(shape)) if shape else 1

    if raw_data is not None:
        array = np.frombuffer(raw_data, dtype=dtype).copy()
    elif data_type == 1 and float_chunks:
        array = np.frombuffer(b"".join(bytes(c) for c in float_chunks), dtype=dtype).copy()
    elif data_type == 6 and int32_vals:
        array = np.asarray(int32_vals, dtype=dtype)
    elif data_type == 7 and int64_vals:
        # Handle two's complement 64-bit signed values encoded as unsigned varints.
        signed = [v - (1 << 64) if v >= (1 << 63) else v for v in int64_vals]
        array = np.asarray(signed, dtype=dtype)
    elif data_type == 10 and int32_vals:
        # ONNX stores FLOAT16 in int32_data as low-16-bit IEEE 754 half payloads.
        array = np.asarray(int32_vals, dtype=np.uint16).view(np.float16)
    elif data_type == 11 and double_chunks:
        array = np.frombuffer(b"".join(bytes(c) for c in double_chunks), dtype=dtype).copy()
    elif expected_size == 0:
        array = np.empty(0, dtype=dtype)
    else:
        raise ValueError(
            f"ONNX tensor {name!r} (data_type={data_type}, shape={shape}) has no inline payload"
        )

    return name, array.reshape(shape)


def _parse_attribute(buf: memoryview) -> tuple[str, object]:
    name = ""
    float_val: float | None = None
    int_val: int | None = None
    str_val: str | None = None
    ints: list[int] = []
    for field_no, wire, val in _iter_fields(buf):
        if field_no == 1 and wire == 2:
            name = bytes(val).decode("utf-8")  # type: ignore[arg-type]
        elif field_no == 2 and wire == 5:
            float_val = struct.unpack("<f", bytes(val))[0]  # type: ignore[arg-type]
        elif field_no == 3 and wire == 0:
            raw = int(val)  # type: ignore[arg-type]
            int_val = raw - (1 << 64) if raw >= (1 << 63) else raw
        elif field_no == 4 and wire == 2:
            str_val = bytes(val).decode("utf-8", errors="replace")  # type: ignore[arg-type]
        elif field_no == 8:
            if wire == 0:
                raw = int(val)  # type: ignore[arg-type]
                ints.append(raw - (1 << 64) if raw >= (1 << 63) else raw)
            elif wire == 2:
                for raw in _decode_packed_varints(val):  # type: ignore[arg-type]
                    ints.append(raw - (1 << 64) if raw >= (1 << 63) else raw)
    if ints:
        return name, tuple(ints)
    if str_val is not None:
        return name, str_val
    if float_val is not None:
        return name, float_val
    if int_val is not None:
        return name, int_val
    return name, None


def _parse_node(buf: memoryview) -> ONNXNode:
    inputs: list[str] = []
    outputs: list[str] = []
    name = ""
    op_type = ""
    attrs: dict[str, object] = {}
    for field_no, wire, val in _iter_fields(buf):
        if field_no == 1 and wire == 2:
            inputs.append(bytes(val).decode("utf-8"))  # type: ignore[arg-type]
        elif field_no == 2 and wire == 2:
            outputs.append(bytes(val).decode("utf-8"))  # type: ignore[arg-type]
        elif field_no == 3 and wire == 2:
            name = bytes(val).decode("utf-8")  # type: ignore[arg-type]
        elif field_no == 4 and wire == 2:
            op_type = bytes(val).decode("utf-8")  # type: ignore[arg-type]
        elif field_no == 5 and wire == 2:
            attr_name, attr_val = _parse_attribute(val)  # type: ignore[arg-type]
            if attr_name:
                attrs[attr_name] = attr_val
    return ONNXNode(
        op_type=op_type,
        name=name,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        attrs=attrs,
    )


def load_onnx_graph(path: str | Path) -> ONNXGraph:
    """Parse an ONNX model file and return its graph nodes and initializers."""
    raw = Path(path).read_bytes()
    view = memoryview(raw)
    graph_buf: memoryview | None = None
    for field_no, wire, val in _iter_fields(view):
        if field_no == 7 and wire == 2:  # ModelProto.graph
            graph_buf = val  # type: ignore[assignment]
            break
    if graph_buf is None:
        raise ValueError(f"ONNX file {path} contains no GraphProto")

    nodes: list[ONNXNode] = []
    initializers: dict[str, np.ndarray] = {}
    for field_no, wire, val in _iter_fields(graph_buf):
        if field_no == 1 and wire == 2:  # GraphProto.node
            nodes.append(_parse_node(val))  # type: ignore[arg-type]
        elif field_no == 5 and wire == 2:  # GraphProto.initializer
            tensor_name, array = _parse_tensor(val)  # type: ignore[arg-type]
            if tensor_name:
                initializers[tensor_name] = array
    return ONNXGraph(nodes=tuple(nodes), initializers=initializers)


__all__ = ["ONNXGraph", "ONNXNode", "load_onnx_graph"]
