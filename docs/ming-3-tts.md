# Ming-3.0-tts-tiny

## What It Is

Ming-3.0-tts-tiny (`inclusionAI/Ming-3.0-tts-tiny`, `model_type: lingv3_tts`) is an
open-weights 7.9B-total / 1.3B-active Ling V3 MoE speech synthesis model supporting
zero-shot voice cloning, multilingual synthesis (Chinese, English, German, Spanish,
French, Korean, Japanese), 14 inline paralinguistic tags, natural-language voice
design and freeform direction, emotion/dialect/attribute control, built-in voices,
and multi-speaker podcast dialogue. It outputs 44.1 kHz mono audio at 12.5 Hz latent
frame rate (3,528 samples per latent frame).

## Key Properties

| Property | Value |
| --- | --- |
| Backbone | BailingMoE-V3: 24 layers, hidden 1536; layers 3, 7, 11, 15, 19, 23 are MLA (`D_qk=192`, `D_v=128`, interleaved RoPE, head-wise sigmoid gate); the other 18 layers are Kimi-Delta Attention (KDA) |
| Experts | Layer 0 dense SwiGLU (`4608`); layers 1–23 MoE with 128 routed experts (`512`, group-limited top-8 across 8 groups / top-4 groups, FP32 sigmoid + `expert_bias`, scale `2.5`) plus 1 ungated shared expert |
| Flow head & aggregator | 16-layer bidirectional DiT head (EPSS 10-step + sway `-1.0` Euler solver, CFG `2.0`) and 8-layer per-frame bidirectional Aggregator |
| AudioVAE | 44.1 kHz causal sliding-window (64) Qwen2 encoder (24 layers + 4-layer full-sequence CLS aggregator, `patch_size=4`) and decoder (24 layers + 4x `align_corners=False` linear upsample + same-padded ISTFT `n_fft=3528`, `hop=882`) |
| Speaker encoder | 192-dim CAM++ loaded directly from the bundled `campplus.onnx` via a pure-Python protobuf reader (no `onnxruntime`) |
| Weights in memory | Unmodified upstream 16-bit snapshot (BF16 weights + 59 FP32 KDA/MoE state tensors); zero conversion written to disk |
| Memory & load | ~17.5 GB peak RAM; ~1 s load from warm OS page cache directly from the 30-shard snapshot |

## Weights

The upstream Hugging Face snapshot loads directly in RAM without conversion or
PyTorch:

```bash
hf download inclusionAI/Ming-3.0-tts-tiny \
  --local-dir models/inclusionai/ming_3_0_tts_tiny/original
```

Loading pops tensors incrementally from the 30 safetensors shards, drops the 6
unused tensors (`model.lm_head.weight`, dummy AudioVAE `embed_tokens`, and unused
`audio.encoder.norm`), stacks each MoE layer's 128 BF16 experts per projection into
`[128, out, in]` for `mx.gather_mm`, transposes KDA depthwise conv kernels to
`[2048, 4, 1]`, preserves all 59 FP32 KDA/MoE state tensors, and loads `campplus.onnx`
into pure-MLX CAM++. Nothing is written to disk.

## Quick Start

```python
import mlx_speech
from mlx_speech.audio import write_wav

model = mlx_speech.tts.load("models/inclusionai/ming_3_0_tts_tiny/original")

# Zero-shot voice cloning (seed / multilingual / paralinguistic)
result = model.generate(
    "傍晚的风从山口吹过来，远处的云慢慢染成了金色。",
    reference_audio="voice.wav",
    reference_text="参考音频对应的文本。",
    language="Chinese",
)
write_wav("cloned.wav", result.waveform, sample_rate=result.sample_rate)

# Built-in voice (UK_George, US_Emma, 灵小柔, 灵楷, ...)
result = model.generate(
    "The garden will remain open until sunset.",
    ip="UK_George",
)

# Voice design (no reference audio)
result = model.generate(
    "冰川在漫长岁月中缓缓移动。",
    style="成熟沉稳的男性纪录片旁白，吐字清晰，节奏舒缓。",
)

# Multi-speaker podcast dialogue
result = model.generate(
    "speaker_1: 你最近去那家面馆了吗？\nspeaker_2: 去了，真的很好吃。",
    reference_audio=["speaker1.wav", "speaker2.wav"],
    reference_text=["Speaker 1 transcript.", "Speaker 2 transcript."],
)

# Several texts in one voice: each is split and trimmed as generate() does it,
# and the fragments of all texts decode together
ref = model.prepare_reference("voice.wav", reference_text="参考音频对应的文本。")
results = model.generate_batch(
    [
        "第一句旁白，保持相同的声线与录音空间感。",
        "第二句旁白，和第一句共用同一份参考音频。",
    ],
    reference_audio=ref,
    language="Chinese",
)
```

## Long Text and Batching

This follows upstream `MingTinyTTS.generate` (`ming_tiny/api.py`).

- **Splitting.** `generate()` cleans the text and closes its punctuation, then
  splits it at punctuation into fragments of about `max_length=24` semantic
  units: one per CJK character or Latin word. A clause without punctuation is
  never cut. Each fragment decodes with the same request and seed, loses its
  trailing silence (0.3 s is kept), and the fragments are joined in order.
  Upstream uses only `max_length=24`; keep it. `raw_text=True` skips both
  preparation and splitting.
- **Budget.** `max_new_tokens` caps each fragment, not the whole text. The
  default is the checkpoint's 250 frames (20 s at 12.5 Hz); the stop head
  normally ends a fragment well before that.
- **Batching.** Fragments never read one another, so they decode together,
  `batch_size` (default 32) at a time, with left-padded prefill and finished
  rows dropped from the batch. `generate_batch(texts)` returns one clip per
  text and handles each text exactly as `generate()` would; with a shared
  `seed`, `generate_batch(texts)[i]` matches `generate(texts[i])`. `seeds`
  gives each text its own seed.
- **Voice design and freeform.** As upstream (`reference_first`), a text in
  these tasks that splits into several fragments uses its own first fragment,
  trimmed, as the voice reference for the rest. Each text therefore gets its
  own voice. To keep one designed voice across many texts, generate one
  sample, then clone it with `prepare_reference` and the `seed` task.
- **Prepared references.** `prepare_reference(audio, reference_text=...)`
  computes the CAM++ speaker embedding, AudioVAE prompt latents, and 8-layer
  Aggregator hidden states once. Passing the returned `MingReference` as
  `reference_audio=` skips re-encoding and removes VAE posterior jitter across
  texts and re-rolls.

## Supported Tasks

Each call selects one task explicitly (`task=...`) or infers it from the supplied
controls:

| Task | Reference audio | Reference text | Language | Controls |
| --- | --- | --- | --- | --- |
| `seed` (`clone`, `tts`) | one | required | `Chinese` / `English` (required) | — |
| `multilingual` | one | required | `German` / `Spanish` / `French` / `Korean` / `Japanese` | — |
| `paralinguistic` | one | required | `Chinese` / `English` | 14 inline tags (`[Breathing]`, `[Laughter]`, `[Sigh]`, ...) |
| `podcast` | list (2+) | list (2+, same order) | inferred from dialogue | `speaker_N:` per line |
| `basic` | one | not accepted | — | `speed`, `pitch`, `volume` (all three) |
| `emotion` | one | not accepted | — | `emotion` (`高兴`/`悲伤`/`愤怒`/`恐惧`/`厌恶`/`惊讶`/`中性` or English aliases) |
| `dialect` | one | not accepted | — | `dialect` (`广粤话`/`川渝话` or `cantonese`/`sichuan`) |
| `voice_design` | none | — | — | `style` |
| `ip` | none | — | — | `ip` |
| `freeform` | none (recommended) or one | not accepted | — | `instruction` |

## Generation Defaults

| Parameter | Default | Notes |
| --- | --- | --- |
| `cfg_scale` | `2.0` | DiT classifier-free guidance (`uncond + cfg * (cond - uncond)`) |
| `flow_steps` | `10` | EPSS schedule with `sway_sampling_coef=-1.0` |
| `sigma` | `0.25` | Euler step perturbation scale (no-op at `temperature=0.0`) |
| `temperature` | `0.0` | Official Ming-3.0-tts-tiny release default |
| `seed` | `1234` (`1235` for `podcast`) | Deterministic per-fragment key stream |
| `stop_threshold` | `0.5` | Checked with `old_shift` alignment after `min_decode_steps=13` (up to `250`) |
| `max_length` | `24` | Semantic-length target for splitting at punctuation; a split `voice_design`/`freeform` text references its first fragment |
| `trim_silence` | `True` | Trims trailing silence while keeping a 0.3 s tail |

## Validation and Performance

- **Pure MLX, no PyTorch parity**: KDA (overflow-free `BT=16` chunked WY prefill and
  compiled `T=1` decode), MLA (interleaved RoPE, asymmetric `D_qk=192` / `D_v=128`),
  group-limited MoE routing, DiT/Aggregator (`x_transformers` traditional RoPE, EPSS
  Euler solver), AudioVAE (sliding-window Qwen2, `align_corners=False` 4x upsample,
  same-padded ISTFT), and the pure-Python ONNX reader are verified against
  independent float64 NumPy oracles in `tests/unit/test_ming_tts_*.py`.
- **Real-weight verification** (Apple Silicon, revision `4eda056`, BF16 direct load):
  - Load time (warm OS page cache): ~0.9 s, peak memory: 17.51 GB; `prepare_reference`: ~0.29 s.
  - Chinese voice cloning (`seed`, `lingguang.wav`): single-utterance RTF ~0.38–0.46, CAM++ speaker cosine
    similarity `0.8267`, 0% CER under local `qwen3-asr-1.7b`.
  - Batched `generate_batch` (`seed`, baked `MingReference`, ~4.3 s lines):
    `B=4` RTF `0.135` (7.4× RT, 18.4 GB), `B=8` RTF `0.087` (11.5× RT, 19.1 GB),
    `B=16` RTF `0.063` (15.8× RT, 20.2 GB), `B=32` (default) RTF `0.043` (23.5× RT, 21.6 GB),
    `B=64` RTF `0.033` (30.4× RT, 25.2 GB).
  - Built-in English (`ip="UK_George"`): RTF ~0.44, 0% WER under `qwen3-asr-1.7b`.
  - Voice design and 2-speaker `podcast`: exact transcripts under `qwen3-asr-1.7b`.

## Known Limits

- FST text normalization (`pynini`/`inflect`, enabled by default in upstream
  `TalkerTN`) is intentionally omitted to keep the runtime pure Python/MLX.
  Digits, dates, currency, units, and `%` reach the model raw; pre-normalize
  numbers and units before calling `generate()`.
- Streaming waveform emission is not yet wired; calls return the full utterance.
