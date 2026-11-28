"""Pure-MLX CAM++ speaker embedding encoder loaded directly from ``campplus.onnx``."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..dots_tts.speaker import (
    SPEAKER_FEATURES,
    SPEAKER_SAMPLE_RATE,
    FrozenBatchNorm,
    SpeakerFrontend,
    _Conv1d,
    _Conv2d,
    _segment_pool,
    _sinc_resample,
    kaldi_fbank,
)
from .onnx_reader import ONNXGraph, load_onnx_graph


class _FoldedResBlock(nn.Module):
    """Residual block matching ONNX-exported FCM where BatchNorm is folded into Conv."""

    def __init__(self, channels: int, *, stride: int):
        super().__init__()
        self.conv1 = _Conv2d(
            channels, channels, (3, 3), stride=(stride, 1), padding=(1, 1), bias=True
        )
        self.conv2 = _Conv2d(
            channels, channels, (3, 3), padding=(1, 1), bias=True
        )
        self.shortcut = (
            _Conv2d(channels, channels, (1, 1), stride=(stride, 1), bias=True)
            if stride != 1
            else None
        )

    def __call__(self, value: mx.array) -> mx.array:
        out = nn.relu(self.conv1(value))
        out = self.conv2(out)
        shortcut = value if self.shortcut is None else self.shortcut(value)
        return nn.relu(out + shortcut)


class _FoldedFCM(nn.Module):
    def __init__(self, feature_dim: int, channels: int):
        super().__init__()
        if feature_dim % 8:
            raise ValueError("CAM++ feature dimension must be divisible by 8")
        self.conv1 = _Conv2d(1, channels, (3, 3), padding=(1, 1), bias=True)
        self.layer1 = [_FoldedResBlock(channels, stride=2), _FoldedResBlock(channels, stride=1)]
        self.layer2 = [_FoldedResBlock(channels, stride=2), _FoldedResBlock(channels, stride=1)]
        self.conv2 = _Conv2d(
            channels, channels, (3, 3), stride=(2, 1), padding=(1, 1), bias=True
        )
        self.output_channels = channels * (feature_dim // 8)

    def __call__(self, value: mx.array) -> mx.array:
        # [B, T, F] -> [B, F, T, 1]
        value = value.transpose(0, 2, 1)[..., None]
        out = nn.relu(self.conv1(value))
        for block in (*self.layer1, *self.layer2):
            out = block(out)
        out = nn.relu(self.conv2(out))
        batch, height, time, channels = out.shape
        return out.transpose(0, 2, 3, 1).reshape(batch, time, channels * height)


class _CAMLayer(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, *, dilation: int):
        super().__init__()
        self.linear_local = _Conv1d(
            input_channels, output_channels, 3, padding=dilation, dilation=dilation, bias=False
        )
        self.linear1 = _Conv1d(input_channels, input_channels // 2, 1, bias=True)
        self.linear2 = _Conv1d(input_channels // 2, output_channels, 1, bias=True)

    def __call__(self, value: mx.array) -> mx.array:
        local = self.linear_local(value)
        context = value.mean(axis=1, keepdims=True) + _segment_pool(value, length=100)
        gate = mx.sigmoid(self.linear2(nn.relu(self.linear1(context))))
        return local * gate


class _FoldedDenseTDNNLayer(nn.Module):
    """TDNN layer where nonlinear2 BatchNorm is folded into linear1 bias."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        bottleneck_channels: int,
        *,
        dilation: int,
    ):
        super().__init__()
        self.nonlinear1 = FrozenBatchNorm(input_channels)
        self.linear1 = _Conv1d(input_channels, bottleneck_channels, 1, bias=True)
        self.cam_layer = _CAMLayer(
            bottleneck_channels, output_channels, dilation=dilation
        )

    def __call__(self, value: mx.array) -> mx.array:
        value = self.linear1(nn.relu(self.nonlinear1(value)))
        return self.cam_layer(nn.relu(value))


class _FoldedDenseBlock(nn.Module):
    def __init__(
        self,
        layers: int,
        input_channels: int,
        growth_rate: int,
        bottleneck_channels: int,
        *,
        dilation: int,
    ):
        super().__init__()
        self.layers = [
            _FoldedDenseTDNNLayer(
                input_channels + index * growth_rate,
                growth_rate,
                bottleneck_channels,
                dilation=dilation,
            )
            for index in range(layers)
        ]

    def __call__(self, value: mx.array) -> mx.array:
        for layer in self.layers:
            value = mx.concatenate((value, layer(value)), axis=-1)
        return value


class _Transit(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, *, bias: bool):
        super().__init__()
        self.nonlinear = FrozenBatchNorm(input_channels)
        self.linear = _Conv1d(input_channels, output_channels, 1, bias=bias)

    def __call__(self, value: mx.array) -> mx.array:
        return self.linear(nn.relu(self.nonlinear(value)))


class MingCampPlus(nn.Module):
    """192-dim CAM++ matching the ONNX-exported Ming-3.0-tts ``campplus.onnx`` graph."""

    def __init__(
        self,
        *,
        feature_dim: int = SPEAKER_FEATURES,
        embedding_size: int = 192,
        growth_rate: int = 32,
        bottleneck_size: int = 4,
        initial_channels: int = 128,
        block_layers: tuple[int, int, int] = (12, 24, 16),
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.embedding_size = embedding_size
        self.block_layers = block_layers

        self.head = _FoldedFCM(feature_dim, growth_rate)
        self.tdnn = _Conv1d(
            self.head.output_channels, initial_channels, 5, stride=2, padding=2, bias=True
        )
        channels = initial_channels
        self.blocks: list[_FoldedDenseBlock] = []
        self.transits: list[_Transit] = []
        for idx, (layers, dilation) in enumerate(zip(block_layers, (1, 2, 2), strict=True)):
            self.blocks.append(
                _FoldedDenseBlock(
                    layers, channels, growth_rate, bottleneck_size * growth_rate, dilation=dilation
                )
            )
            channels += layers * growth_rate
            # transit3 folds out_nonlinear BatchNorm into its conv bias.
            is_last = idx == len(block_layers) - 1
            self.transits.append(_Transit(channels, channels // 2, bias=is_last))
            channels //= 2
        self.dense = _Conv1d(channels * 2, embedding_size, 1, bias=False)
        self.dense_norm = FrozenBatchNorm(embedding_size, affine=False)

    def __call__(self, features: mx.array) -> mx.array:
        if features.ndim != 3 or int(features.shape[-1]) != self.feature_dim:
            raise ValueError(
                f"MingCampPlus expects [batch, time, {self.feature_dim}], got {features.shape}"
            )
        value = nn.relu(self.tdnn(self.head(features)))
        for block, transit in zip(self.blocks, self.transits, strict=True):
            value = transit(block(value))
        value = nn.relu(value)
        mean = value.mean(axis=1)
        centered = value - mean[:, None]
        denom = max(int(value.shape[1]) - 1, 1)
        std = mx.sqrt(mx.sum(centered * centered, axis=1) / denom)
        pooled = mx.concatenate((mean, std), axis=-1)[:, None, :]
        return self.dense_norm(self.dense(pooled))[:, 0]


def _transpose_conv(weight: np.ndarray) -> mx.array:
    if weight.ndim == 4:
        # ONNX [out, in, kH, kW] -> MLX [out, kH, kW, in]
        return mx.array(np.transpose(weight, (0, 2, 3, 1)), dtype=mx.float32)
    if weight.ndim == 3:
        # ONNX [out, in, k] -> MLX [out, k, in]
        return mx.array(np.transpose(weight, (0, 2, 1)), dtype=mx.float32)
    raise ValueError(f"unexpected conv weight ndim={weight.ndim}")


def extract_campplus_weights(graph: ONNXGraph) -> dict[str, mx.array]:
    """Map ``campplus.onnx`` Conv and BatchNormalization nodes to MingCampPlus keys."""
    by_name = {node.name: node for node in graph.nodes}
    inits = graph.initializers
    weights: dict[str, mx.array] = {}

    def bind_conv(onnx_node_name: str, target_prefix: str, *, expect_bias: bool) -> None:
        node = by_name.get(onnx_node_name)
        if node is None or node.op_type != "Conv":
            raise ValueError(f"missing ONNX Conv node {onnx_node_name!r}")
        if len(node.inputs) < 2:
            raise ValueError(f"ONNX Conv node {onnx_node_name!r} missing weight input")
        w = inits[node.inputs[1]]
        weights[f"{target_prefix}.weight"] = _transpose_conv(w)
        if expect_bias:
            if len(node.inputs) < 3:
                raise ValueError(f"ONNX Conv node {onnx_node_name!r} missing folded bias")
            weights[f"{target_prefix}.bias"] = mx.array(inits[node.inputs[2]], dtype=mx.float32)
        elif len(node.inputs) >= 3:
            raise ValueError(f"ONNX Conv node {onnx_node_name!r} has unexpected bias")

    def bind_bn(onnx_node_name: str, target_prefix: str, *, affine: bool = True) -> None:
        node = by_name.get(onnx_node_name)
        if node is None or node.op_type != "BatchNormalization":
            raise ValueError(f"missing ONNX BatchNormalization node {onnx_node_name!r}")
        if len(node.inputs) != 5:
            raise ValueError(f"ONNX BN node {onnx_node_name!r} expected 5 inputs")
        if affine:
            weights[f"{target_prefix}.weight"] = mx.array(inits[node.inputs[1]], dtype=mx.float32)
            weights[f"{target_prefix}.bias"] = mx.array(inits[node.inputs[2]], dtype=mx.float32)
        weights[f"{target_prefix}.running_mean"] = mx.array(inits[node.inputs[3]], dtype=mx.float32)
        weights[f"{target_prefix}.running_var"] = mx.array(inits[node.inputs[4]], dtype=mx.float32)

    bind_conv("/head/conv1/Conv", "head.conv1", expect_bias=True)
    for layer_no in (1, 2):
        for blk in (0, 1):
            src = f"/head/layer{layer_no}/layer{layer_no}.{blk}"
            dst = f"head.layer{layer_no}.{blk}"
            bind_conv(f"{src}/conv1/Conv", f"{dst}.conv1", expect_bias=True)
            bind_conv(f"{src}/conv2/Conv", f"{dst}.conv2", expect_bias=True)
            if blk == 0:
                bind_conv(
                    f"{src}/shortcut/shortcut.0/Conv", f"{dst}.shortcut", expect_bias=True
                )
    bind_conv("/head/conv2/Conv", "head.conv2", expect_bias=True)
    bind_conv("/xvector/tdnn/linear/Conv", "tdnn", expect_bias=True)

    block_layers = (12, 24, 16)
    for b_idx, count in enumerate(block_layers):
        b_no = b_idx + 1
        for d_idx in range(count):
            d_no = d_idx + 1
            src = f"/xvector/block{b_no}/tdnnd{d_no}"
            dst = f"blocks.{b_idx}.layers.{d_idx}"
            bind_bn(f"{src}/nonlinear1/batchnorm/BatchNormalization", f"{dst}.nonlinear1")
            bind_conv(f"{src}/linear1/Conv", f"{dst}.linear1", expect_bias=True)
            bind_conv(
                f"{src}/cam_layer/linear_local/Conv",
                f"{dst}.cam_layer.linear_local",
                expect_bias=False,
            )
            bind_conv(
                f"{src}/cam_layer/linear1/Conv",
                f"{dst}.cam_layer.linear1",
                expect_bias=True,
            )
            bind_conv(
                f"{src}/cam_layer/linear2/Conv",
                f"{dst}.cam_layer.linear2",
                expect_bias=True,
            )
        t_src = f"/xvector/transit{b_no}"
        t_dst = f"transits.{b_idx}"
        bind_bn(f"{t_src}/nonlinear/batchnorm/BatchNormalization", f"{t_dst}.nonlinear")
        bind_conv(
            f"{t_src}/linear/Conv",
            f"{t_dst}.linear",
            expect_bias=(b_idx == len(block_layers) - 1),
        )

    bind_conv("/xvector/dense/linear/Conv", "dense", expect_bias=False)
    bind_bn(
        "/xvector/dense/nonlinear/batchnorm/BatchNormalization",
        "dense_norm",
        affine=False,
    )
    return weights


class MingSpeakerEncoder:
    """Extracts 192-dim speaker embeddings from arbitrary waveforms in pure MLX."""

    def __init__(self, model: MingCampPlus):
        self.model = model

    @classmethod
    def from_onnx(cls, onnx_path: str | Path) -> MingSpeakerEncoder:
        graph = load_onnx_graph(onnx_path)
        model = MingCampPlus()
        weights = extract_campplus_weights(graph)
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        return cls(model)

    def __call__(
        self, audio: np.ndarray | mx.array, *, sample_rate: int
    ) -> mx.array:
        waveform = SpeakerFrontend._mono(audio)
        if waveform.size == 0:
            raise ValueError("Ming speaker reference audio must not be empty")
        if not np.isfinite(waveform).all():
            raise ValueError("Ming speaker reference audio contains non-finite values")
        if sample_rate != SPEAKER_SAMPLE_RATE:
            waveform = _sinc_resample(waveform, sample_rate, SPEAKER_SAMPLE_RATE)
        features = kaldi_fbank(waveform, sample_rate=SPEAKER_SAMPLE_RATE)
        return self.model(mx.array(features[None], dtype=mx.float32))


__all__ = ["MingCampPlus", "MingSpeakerEncoder", "extract_campplus_weights"]
