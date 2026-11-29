# Model Behavior Guides

This directory documents the current runtime behavior of each major model family
in `mlx-speech`.

These guides are intentionally short and operational. They are meant to answer:

- what the model is for
- how to call it
- what defaults the repo uses
- what is currently reliable
- what is still limited or missing

Current guides:

- [FireRedTTS3 Base](./fireredtts3.md)
- [Step-Audio-EditX](./step-audio-editx.md)
- [VibeVoice](./vibevoice.md)
- [MOSS-TTSD](./moss-ttsd.md)
- [MossTTSLocal](./moss-local.md)
- [MOSS-SoundEffect](./moss-sound-effect.md)
- [CohereASR](./cohere-asr.md)
- [Granite Speech ASR](./granite-speech-asr.md)
- [Qwen3-ASR](./qwen3-asr.md)
- [Confucius4-R2T2](./confucius4-r2t2.md)
- [Nemotron 3.5 ASR Streaming](./nemotron-asr.md)
- [Audio8-ASR-Infinite](./audio8-asr-infinite.md)
- [Qwen3-ForcedAligner](./qwen3-forced-aligner.md)
- [Fish S2 Pro](./fish-s2-pro.md)
- [Fish Audio Drama 3](./fish-drama-3.md)
- [Breeze TTS 2](./breeze-tts-2.md)
- [Ming-3.0-tts-tiny](./ming-3-tts.md)
- [dots.tts](./dots-tts.md)
- [DramaBox](./dramabox.md)
- [LongCat AudioDiT](./longcat-audiodit.md)

Benchmarks:

- [Granite Speech long-audio benchmark, 2026-05-29](./benchmarks/granite-speech-long-audio-2026-05-29.md)
- [Granite Speech int8 quantization gate, 2026-08-03](./benchmarks/granite-speech-int8-quant-gate-2026-08-03.md)
- [Cohere ASR long-audio benchmark, 2026-05-29](./benchmarks/cohere-asr-long-audio-2026-05-29.md)
- [Nemotron 3.5 ASR streaming benchmark, 2026-07-27](./benchmarks/nemotron-asr-streaming-2026-07-27.md)
- [dots.tts quantization gate, 2026-07-30](./benchmarks/dots-tts-quant-gate-2026-07-30.md)

Guide scope:

- guides describe runtime behavior plus CLI or module entry points
- not every guide implies a top-level re-export from `mlx_speech.generation`
- tokenizer/runtime support code lives under `src/mlx_speech/models/` even when it
  does not have a dedicated guide here

General rule:

- prefer the model-family guide over scattered assumptions in tests or scripts
- if behavior changes, update the corresponding guide in this directory
