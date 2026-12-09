---
language:
- ar
- de
- el
- en
- es
- fr
- it
- ja
- ko
- nl
- pl
- pt
- vi
- zh
license: apache-2.0
library_name: mlx
pipeline_tag: automatic-speech-recognition
base_model: CohereLabs/cohere-transcribe-2.0
base_model_relation: quantized
tags:
- mlx
- apple-silicon
- automatic-speech-recognition
- forced-alignment
- word-timestamps
- speech-recognition
- transcription
- quantized
- 6bit
- mixed-precision
---

# Cohere Transcribe 2.0 (Mixed 6-bit MLX)

<p>
  <a href="https://github.com/appautomaton/mlx-speech"><img src="https://img.shields.io/badge/GitHub-mlx--speech-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub mlx-speech"></a>
  <a href="https://appautomaton.com/mlx-speech/"><img src="https://img.shields.io/badge/App%20Automaton-mlx--speech-1f6feb?style=flat-square" alt="App Automaton"></a>
  <a href="https://huggingface.co/appautomaton"><img src="https://img.shields.io/badge/%F0%9F%A4%97-appautomaton-FFD21E?style=flat-square" alt="Hugging Face appautomaton"></a>
  <a href="https://huggingface.co/CohereLabs/cohere-transcribe-2.0"><img src="https://img.shields.io/badge/Base-CohereLabs%2Fcohere--transcribe--2.0-2563EB?style=flat-square" alt="Base Model"></a>
  <img src="https://img.shields.io/badge/Precision-Mixed%206--bit%20(2.08%20GiB)-0D9488?style=flat-square" alt="Mixed 6-bit Precision">
  <img src="https://img.shields.io/badge/License-Apache%202.0-4B5563?style=flat-square" alt="Apache 2.0">
</p>

Calibrated **mixed-precision 6-bit MLX** build of Cohere's [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B) for Apple Silicon. Runs end-to-end multilingual transcription, 10 ms word-level timestamps, and standalone forced alignment in pure MLX via [`mlx-speech`](https://github.com/appautomaton/mlx-speech), with zero PyTorch or Transformers runtime dependencies.

<p align="center">
  <img src="./assets/precision-map-light.svg#hf-light-mode-only" width="100%" alt="Cohere Transcribe 2.0 Mixed 6-Bit MLX Precision Map (Light)">
  <img src="./assets/precision-map-dark.svg#hf-dark-mode-only" width="100%" alt="Cohere Transcribe 2.0 Mixed 6-Bit MLX Precision Map (Dark)">
</p>

## Why mixed 6-bit?

In Cohere Transcribe 2.0, **92% of parameters live inside the 48-layer FastConformer v2 encoder**, while the entire 8-layer GQA decoder, tied 16K token embedding / LM head, acoustic subsampler, and dual alignment heads together take less than 10% of the model.

A layer-wise KLD sensitivity sweep on real English and Chinese audio showed two clear boundaries:
1. Early encoder layers (`L0..L8`, which feed the Layer 8 CTC alignment head) and alignment tap / exit layers (`L24`, `L47`) carry the bulk of alignment sensitivity.
2. Quantization quality holds tight down to **affine 6-bit (`group_size=32`)**, then drops sharply at 4-bit.

Keeping the sensitive components at full FP32 / BF16 / INT8 while compressing the remaining 37 encoder layers to affine 6-bit cuts the checkpoint in half (**4.04 GiB → 2.08 GiB**, peak MLX memory **4.46 GiB → 3.01 GiB**) while matching uniform 8-bit CTC alignment KLD and keeping **0.000% word/character drift against BF16** on our 50-clip validation gate.

## Precision policy (`mix6-early8-rest32-dec16`)

| Tier | Format | Modules | On-disk size | Share |
| --- | --- | --- | ---: | ---: |
| Alignment heads | **FP32** | 80 ms CTC head (Layer 8 tap) + 10 ms dilated-conv boundary head (Layer 24 + Mel) | 81.0 MiB | 3.8% |
| Decoder & front-end | **BF16** | 8L GQA decoder, tied `embed_tokens` / LM head, `encoder_bridge`, 8x Conv2d subsampler, all norms & depthwise convs | 303.0 MiB | 14.2% |
| Sensitive encoder layers | **INT8 affine (`g=32`)** | 132 linear projections across `encoder.layers.{0..8, 24, 47}` | 483.9 MiB | 22.7% |
| Bulk encoder layers | **INT6 affine (`g=32`)** | 444 linear projections across `encoder.layers.{9..23, 25..46}` | 1.24 GiB | 59.3% |
| **Total** | **Mixed 6-bit MLX** | **2,929 tensors (`model.safetensors`, 576 quantized linears)** | **2.084 GiB** | **100%** |

## Calibration & release validation

Measured on 50 single-chunk studio speech clips (25 English + 25 Mandarin Chinese, 9.73 minutes across 10 scripts and 4 voices) on Apple M5 Max (`batch_size=1`). All KL divergences are exact forward KL $D_{\mathrm{KL}}(P_{\mathrm{bf16}} \,\|\, P_q)$ in nats computed in FP64 on FP32 log-probabilities (teacher-forced decoder tokens, 80 ms CTC frames, and 10 ms Bernoulli boundary probabilities):

| Build | Weight size | `dec_KLD` | `ctc_KLD` | `bnd_KLD` | EN WER / ZH CER (GT) | vs BF16 drift | 10 ms align identical (p95 / max) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 + FP32 align (upstream) | 4.039 GiB | 0 | 0 | 0 | 1.61% / 2.47% | 0.000% (50/50) | 100.0% (0 / 0 ms) |
| Uniform `int8` (`g=64`) | 2.185 GiB | `4.3e-5` | `3.45e-3` | `3e-6` | 1.61% / 2.38% | 0.053% (46/50) | 99.5% (0 / 240 ms) |
| Uniform `mxfp8` (`g=32`) | 2.123 GiB | `2.57e-4` | `1.42e-2` | `1.4e-5` | 1.61% / 2.47% | 0.053% (49/50) | 99.0% (0 / 240 ms) |
| **Mixed 6-bit (this repo)** | **2.084 GiB** | **`9.4e-5`** | **`2.82e-3`** | **`8e-6`** | **1.61% / 2.47%** | **0.000% (49/50)** | **99.7% (0 / 80 ms)** |
| Encoder `int4` (`g=32`) + BF16 dec | 1.521 GiB | `2.01e-3` | `7.67e-2` | `6.7e-4` | 1.61% / 2.56% | 0.212% (41/50) | 94.7% (10 / 400 ms) |

Throughput on Apple M5 Max (`batch_size=1`): **42.6x real time** for full ASR and **169.4x real time** for standalone forced alignment (early-exits at encoder Layer 24 and skips the decoder).

> **Note on scope:** The KLD and WER/CER numbers above were measured on clean English and Mandarin narration. Noisier acoustics, heavy accents, or other supported languages have higher base entropy and may show larger absolute KLD.

## Usage

Install [`mlx-speech`](https://github.com/appautomaton/mlx-speech) on an Apple Silicon Mac:

```bash
pip install mlx-speech
```

### Automatic speech recognition

```python
import mlx_speech

asr = mlx_speech.asr.load("appautomaton/cohere-transcribe-2.0-6bit-mlx")
result = asr.generate("speech.wav", language="en")  # or language=None for auto-detect
print(result.text)
```

### Standalone 10 ms forced alignment

```python
import mlx_speech

aligner = mlx_speech.align.load("appautomaton/cohere-transcribe-2.0-6bit-mlx")
items = aligner.generate(
    "speech.wav",
    "To open a bank account, you register with the bank first.",
    language="en",
)
for item in items:
    print(f"{item.start_s:5.2f}s - {item.end_s:5.2f}s  {item.text}")
```

`mlx-speech` also keeps CJK and kana characters intact during CTC alignment (preserving characters that decompose into UTF-8 byte tokens in Cohere's 16K vocabulary).

### ASR with inline word timestamps & verbatim / clean modes

```python
from mlx_speech.generation.cohere_asr_v2 import CohereAsrV2Runtime

rt = CohereAsrV2Runtime.from_dir("/path/to/local/cohere-transcribe-2.0-6bit-mlx")
res = rt.transcribe(
    "speech.wav",
    language="zh",
    transcript_mode="clean",  # "verbatim" or "clean"
    return_timestamps=True,
)
print(res.text)
for w in res.words or []:
    print(f"{w.start_s:5.2f}s - {w.end_s:5.2f}s  {w.text}")
```

## Model details

- **Upstream model:** [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) by Cohere and Cohere Labs
- **MLX conversion & runtime:** [App Automaton](https://github.com/appautomaton/mlx-speech)
- **Architecture:** 48-layer FastConformer v2 encoder (`d=1280`) + 8-layer GQA Transformer v2 decoder (`d=1024`, 8Q / 4KV, tied 16K embeddings) + dual FP32 CTC & 10 ms boundary alignment head
- **Supported languages (14):** Arabic (`ar`), German (`de`), Greek (`el`), English (`en`), Spanish (`es`), French (`fr`), Italian (`it`), Japanese (`ja`), Korean (`ko`), Dutch (`nl`), Polish (`pl`), Portuguese (`pt`), Vietnamese (`vi`), Chinese (`zh`)
- **Audio input:** Mono 16 kHz (file inputs are resampled automatically by `mlx_speech`)
- **Reproducibility:** Built with pure MLX via `scripts/convert/cohere_asr_v2.py` in [`mlx-speech`](https://github.com/appautomaton/mlx-speech)

## License

Apache 2.0, matching the upstream [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) release.
