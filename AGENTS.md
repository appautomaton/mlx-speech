# mlx-speech

MLX-native speech library for Apple Silicon: TTS, ASR, and alignment model
families behind one small, consistent API, without a heavy dependency footprint.

> GPT-based or Codex agent? Also read `CODEX.md`.

## Hard rules

- Keep the runtime pure MLX. `torch` may appear only in conversion, audit, and
  `dev/parity/` scripts, never in anything `src/mlx_speech/` imports.
- Ship end-to-end inference: a waveform for TTS, a transcript for ASR, and
  timestamps for alignment. A token-only path is unfinished work.
- Read upstream code in `.references/` as a reference before implementing, and
  never import or vendor it.
- Keep checkpoints as `.safetensors` (or local upstream snapshots) under
  `models/`. Weights never go in git.
- Treat the public API as long-lived OSS surface. Raise any change to it, to
  packaging, or to dependencies before making it.

## Design

- Design around model adapters rather than one upstream repo's layout, and keep
  PyTorch-shaped abstractions out of the runtime.
- Load upstream snapshots directly in memory when lossless, and keep offline
  conversion or quantization scripts under `scripts/convert/` separate from
  runtime inference. Remap weights explicitly in both paths.
- Load local paths first. A local path must never import or reach the Hub.
- Gate every `mx.fast.metal_kernel` path on `MLX_SPEECH_DISABLE_CUSTOM_METAL=1`
  with a pure-MLX fallback. CI sets it because GitHub's macOS runner reports
  Metal but aborts custom kernels. Pattern: `models/dots_tts/vocoder.py`.

## Dependencies

Add a dependency only when the implementation proves it necessary.

| Package | Stance |
| --- | --- |
| `mlx`, `numpy`, `safetensors`, `soundfile`, `tokenizers` | Runtime |
| `huggingface_hub` | Runtime, imported only inside `_hub.py` download functions |
| `torch`, `torchaudio` | Conversion, audit, and parity scripts only |
| `hf` CLI | Release workflow only. Library code never shells out to it |
| `mlx-audio` | Reference only |

## Layout

```
src/mlx_speech/
  tts/ asr/ align/           # Public API: one adapter and registry entry per family
  generation/<family>.py     # Inference loops
  models/<family>/           # Architecture, config, checkpoint loading and remapping
  _hub.py                    # Model catalog and lazy download
scripts/convert/<family>.py  # Offline checkpoint conversion and quantization
scripts/                     # Also generate, eval, audit, release, hugging_face
dev/parity/                  # Golden-tensor capture from upstream (dev only)
tests/                       # Tiered suites (rules in tests/README.md)
docs/<family>.md             # Model guides, indexed in docs/README.md
models/  .references/        # Local only, gitignored
.local-dev/                  # Optional local MLX overlay, gitignored
```

A new family usually touches every layer above plus `README.md`. Commit
`210e418` (Qwen3-ForcedAligner) is a complete example.

## Testing

Run tools through `uv`. Keep root `pyproject.toml` and `uv.lock` PyPI-only, and
never add local `[tool.uv.sources]` paths to root `pyproject.toml`. When a
gitignored `.local-dev/` overlay exists (pointing `mlx` editable at our local
MLX checkout), use `uv run --project .local-dev ...` (or
`export UV_PROJECT=.local-dev`) for local work, and verify PyPI compatibility
with plain `uv run pytest` before releases.

Default `uv run pytest` runs only `tests/unit/`. The other tiers run only when
named, and unit tests must pass before any work is reported complete.

| Changed | Also run |
| --- | --- |
| Loading, weight remapping, config | `tests/checkpoint/` |
| Forward pass, inference, DSP, kernels | `tests/checkpoint/ tests/runtime/` |
| End-to-end output (manual smoke) | `RUN_LOCAL_INTEGRATION=1 uv run pytest tests/integration/` |

Opt-in tiers skip when local checkpoints are missing, and a skipped run is not a
pass. When a tier is your gate, set `MLX_SPEECH_REQUIRE_CHECKPOINTS=1` so skips
fail, and report what did not run.

Every bug fix adds the smallest test that fails before the fix. Never lower the
coverage floor in `pyproject.toml`, and keep `uv run ruff check` clean. See
`tests/README.md` for test placement, doubles, fixtures, and tolerances.

## Working rules

- Stay inside the requested change. Finish one slice and validate it before
  moving on.
- Keep comments and docs short, explicit, and high-signal.
- Omit `Co-Authored-By` lines in commits.
- Put parallel agent sessions in git worktrees under `.worktrees/` (gitignored).

## Records

`.agents/` and `plans/` hold finished history. Nothing there is active, so do
not execute, extend, or add to them.

## Website

The public site lives in `sites/mlx-speech/` of
`appautomaton/appautomaton.github.io` (see `WEBSITE.md`). Do not recreate it
here, and keep model guides in `docs/`.
