#!/usr/bin/env python3
"""Convert Cohere Transcribe 2 (cohere_asr_v2) upstream BF16 weights to mixed-precision MLX.

Pure-MLX conversion (no torch, no transformers). Defaults to the calibrated
`mix6-early8-rest32-dec16` recipe:
  - FP32:  alignment_head (80 ms CTC head + 10 ms boundary head)
  - BF16:  decoder, tied embed_tokens/lm_head, encoder_bridge, subsampling, norms, dw-convs
  - INT8:  affine 8-bit (g=32) on sensitive encoder layers (0..8, 24, 47)
  - INT6:  affine 6-bit (g=32) on remaining encoder linear layers (9..23, 25..46)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mlx_speech.models.cohere_asr_v2 import (
    CohereAsrV2ForConditionalGeneration,
    CohereAsrV2QuantizationConfig,
    get_cohere_asr_v2_quantization,
    load_checkpoint_into_model,
    load_cohere_asr_v2_checkpoint,
    quantize_cohere_asr_v2_model,
    save_cohere_asr_v2_model,
)

_DEFAULT_INPUT = "models/cohere/cohere_transcribe_2/original"
_DEFAULT_OUTPUT = "models/cohere/cohere_transcribe_2/mlx-6bit"
_DEFAULT_HI_LAYERS = "0,1,2,3,4,5,6,7,8,24,47"


def _parse_layers(raw: str) -> tuple[int, ...]:
    raw = raw.strip()
    if not raw:
        return ()
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=_DEFAULT_INPUT)
    parser.add_argument("--output-dir", default=_DEFAULT_OUTPUT)
    parser.add_argument("--bits", type=int, default=6)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--mode", default="affine", choices=("affine", "mxfp8"))
    parser.add_argument(
        "--high-precision-encoder-layers",
        default=_DEFAULT_HI_LAYERS,
        help="Comma-separated encoder layer indices kept at --high-precision-bits.",
    )
    parser.add_argument("--high-precision-bits", type=int, default=8)
    parser.add_argument("--high-precision-group-size", type=int, default=32)
    parser.add_argument("--quantize-decoder", action="store_true")
    parser.add_argument("--quantize-embeddings", action="store_true")
    parser.add_argument("--recipe", default="mix6-early8-rest32-dec16")
    parser.add_argument(
        "--skip-supporting-files",
        action="store_true",
        help="Do not copy tokenizer, preprocessor, and license files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")

    ckpt = load_cohere_asr_v2_checkpoint(input_dir)
    if get_cohere_asr_v2_quantization(ckpt.config) is not None:
        raise ValueError("Source checkpoint is already quantized; pass an unquantized BF16 checkpoint.")

    num_enc_layers = ckpt.config.encoder.num_hidden_layers
    hi_layers = tuple(
        idx for idx in _parse_layers(args.high_precision_encoder_layers) if idx < num_enc_layers
    )
    quantization = CohereAsrV2QuantizationConfig(
        bits=args.bits,
        group_size=args.group_size,
        mode=args.mode,
        high_precision_encoder_layers=hi_layers,
        high_precision_bits=args.high_precision_bits,
        high_precision_group_size=args.high_precision_group_size,
        quantize_decoder=args.quantize_decoder,
        quantize_embeddings=args.quantize_embeddings,
        recipe=args.recipe,
    )

    print(f"Recipe: {quantization.recipe}")
    print(
        f"  encoder bulk: {quantization.bits}-bit {quantization.mode} g={quantization.group_size}\n"
        f"  encoder high-precision layers {list(quantization.high_precision_encoder_layers)}: "
        f"{quantization.high_precision_bits}-bit g={quantization.high_precision_group_size}\n"
        f"  decoder quantized: {quantization.quantize_decoder} | "
        f"embeddings quantized: {quantization.quantize_embeddings}\n"
        f"  alignment_head: FP32 | subsampling/bridge/norms/dw-conv: BF16"
    )

    model = CohereAsrV2ForConditionalGeneration(ckpt.config)
    report = load_checkpoint_into_model(model, ckpt, strict=True)
    print(f"Loaded {len(ckpt.state_dict)} tensors (exact match: {report.is_exact_match})")

    model.set_dtype(mx.bfloat16)
    model.alignment_head.set_dtype(mx.float32)
    model.eval()

    quantize_cohere_asr_v2_model(model, quantization)
    mx.eval(model.parameters())

    params = tree_flatten(model.parameters(), destination={})
    total_bytes = sum(arr.nbytes for arr in params.values())
    n_quant = sum(1 for k in params if k.endswith(".scales"))
    print(
        f"Quantized {n_quant} linear/embedding modules -> "
        f"{total_bytes / (1024**3):.3f} GiB ({len(params)} tensors)"
    )

    weights_file = save_cohere_asr_v2_model(
        model,
        output_dir,
        config=ckpt.config,
        quantization=quantization,
        copy_supporting_from=None if args.skip_supporting_files else input_dir,
    )
    print(f"Saved {weights_file} ({weights_file.stat().st_size / (1024**3):.3f} GiB)")


if __name__ == "__main__":
    main()
