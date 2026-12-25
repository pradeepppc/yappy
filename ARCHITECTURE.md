# Architecture

This document lays out how `yappy` is designed, the tradeoffs we made on purpose, and how the codebase is structured so it stays small, fast on CPU, and easy to embed in other tools.

## Goals and hard constraints

1. **Zero GPU requirement.** Works on a basic laptop with no discrete GPU (Apple Silicon, Intel Mac, Linux, Windows).
2. **Low footprint.** ~26 MB quantized `tiny` model (~57 MB `base`), ~24 MB stripped release binary, ~250 MB RSS on short commands (Apple Silicon CPU-only benchmark).
3. **Zero runtime dependencies for the CLI.** End users do not need Python, FFmpeg, or external audio servers installed. One binary, plus cached models downloaded on first run.
4. **Composable by default.** `stdout` is strictly the transcript (plain text or JSONL). All logs, live previews, and download progress go to `stderr`.
5. **No OS key-injection hacks.** We do not simulate global keystrokes or ask for macOS Accessibility / Linux `xdotool` permissions. Tools integrate with `yappy` over pipes, CLI flags, or the Node/Python/Web SDKs.

Non-goals for v0.1–v0.2:
- Multilingual transcription (English-only first so models stay tiny and accurate).
- System-wide GUI overlay / menu-bar app.
- Cloud fallback APIs.

---

## High-level pipeline

Everything flows through a simple linear audio pipeline:

```text
  [ Microphone (cpal) ]  or  [ Audio File (WAV/MP3/OGG/FLAC via symphonia) ]
            |
            v
  [ Lock-free Ring Buffer (ringbuf) ]  --> whole-frame SPSC transfer
            |
            v
  [ Downmix + Stateful Resampler ]     --> 16 kHz, f32 mono PCM
            |
            v
  [ Silero VAD v5 + EndpointDetector ] --> 64-sample context + 512-sample frames
            |
            v
  [ Moonshine ONNX (ort, CPU) ]        --> encoder -> KV-cached greedy decoder
            |
            v
  [ Output Formatter ]                 --> stdout (text | jsonl | srt)
```

In live mic mode (`yappy`), the real-time `cpal` audio callback is allocation-free and lock-free: it pushes only complete interleaved frames into a bounded `ringbuf` SPSC ring buffer. The consumer thread downmixes to mono, runs a stateful linear resampler (preserving fractional phase across chunks), feeds 32 ms frames (512 samples + 64-sample v5 context) into Silero VAD, and triggers Moonshine once trailing silence crosses `--silence-ms` (default 700 ms).

To minimize perceived cold start, `yappy` opens the microphone first and loads Moonshine on a background thread so you can start speaking immediately while the ONNX sessions initialize.

---

## Key technical choices

### Why Rust

One codebase compiles to self-contained binaries for macOS, Linux, and Windows, and wraps cleanly from Node (`packages/node`) and Python (`packages/python`).

- `cpal` + `ringbuf` handle cross-platform native mic capture (CoreAudio, ALSA/PulseAudio, WASAPI) without blocking the audio callback.
- `ort` (ONNX Runtime bindings for Rust) runs both Silero VAD v5 and Moonshine on CPU with SIMD (AVX2 / NEON) enabled out of the box.

### Why Moonshine instead of Whisper

Whisper pads every input window to 30 seconds of mel-spectrogram compute. For a 2-second CLI command ("fix the failing test in auth"), Moonshine's compute scales with the actual audio length:
- `moonshine-tiny` (~27M params): ~26 MB quantized ONNX.
- `moonshine-base` (~61M params): ~57 MB quantized ONNX.
- English models and core runtime are MIT-licensed.

Measured on Apple Silicon (`--release`, CPU-only, `moonshine-tiny`):
- 1.7s command: **221 ms** inference (~7.8x real-time), ~243 MiB peak RSS
- 6.1s sentence: **383 ms** inference (~16.0x real-time), ~399 MiB peak RSS

The inference engine sits behind the `Transcriber` trait in `yappy-core`, so additional backends can be added without touching the CLI or audio layers.

### Why Silero VAD v5

Energy-based silence detection breaks when a laptop fan spins up. Silero VAD v5 is ~2 MB in ONNX, runs in <1 ms per 32 ms frame on CPU inside the same `ort` runtime, and tracks speech boundaries cleanly.

---

## CLI design

```bash
# Listen once, stop on silence, print transcript to stdout
yappy

# Live word-by-word preview on TTY stderr while keeping stdout clean for pipes
yappy --live | claude

# Continuous mode with live partial + final JSONL events
yappy --stream --live --json

# Manual stop (press Enter to finish; interactive terminal required)
yappy --manual --max-seconds 300

# Offline WAV file transcription
yappy file input.wav --json --offline

# Model & cache controls
yappy models list
yappy models download tiny
yappy models path
```

JSONL output formats:
- Standard (`--json`):
  ```json
  {"text": "fix the failing test in auth", "start_ms": 0, "end_ms": 1722, "model": "moonshine-tiny", "inference_ms": 221}
  ```
- Live streaming (`--live --json`):
  ```json
  {"type": "partial", "text": "fix the failing", "start_ms": 0, "end_ms": 960, "model": "moonshine-tiny"}
  {"type": "final", "text": "fix the failing test in auth", "start_ms": 0, "end_ms": 1722, "model": "moonshine-tiny", "inference_ms": 221}
  ```

Exit codes:
- `0` — transcription succeeded (or downstream pipe closed with `EPIPE`)
- `1` — runtime/audio/model error
- `2` — invalid arguments (enforced via `clap`)
- `130` — interrupted (`SIGINT` / `Ctrl+C`)

---

## Model caching & offline behavior

Models are stored in the standard OS cache directory (overridable via `YAPPY_CACHE_DIR`):

- macOS: `~/Library/Caches/yappy/models/`
- Linux: `~/.cache/yappy/models/`
- Windows: `%LOCALAPPDATA%\yappy\models\`

All upstream URLs are pinned to immutable git commits/tags with hardcoded SHA-256 digests. Downloads stream into a unique `NamedTempFile` in the cache directory (with explicit connect/read timeouts and a 200 MiB safety cap), verify SHA-256, `sync_all()`, and atomically persist into place. With `--offline`, `yappy` makes zero network calls.

---

## Embedding in apps and websites

1. **CLIs & scripts:** Pipe `yappy` directly or parse `--json` / `--live --json`.
2. **Node.js / Electron (`packages/node`, `@yappy/node`):** Zero-dependency TypeScript wrapper exposing `listen()`, `stream()` (`AsyncGenerator` + `AbortSignal`), `transcribeFile()`, `downloadModel()`, and `listModels()` over the `yappy` binary.
3. **Python (`packages/python`, `yappy-stt`):** Zero-dependency stdlib wrapper exposing `listen()`, `stream()` (with `threading.Event` cancellation), `transcribe_file()`, `download_model()`, and `list_models()`.
4. **Websites (`packages/web`, `@yappy/web`):** Runs pinned Moonshine ONNX weights 100% client-side in a serialized Web Worker via `@huggingface/transformers` (WASM, cached by the browser), using an `AudioWorklet` + muted `GainNode` sink for mic capture and emitting the same `partial`/`final` event schema.

*Note:* `@yappy/node` and `yappy-stt` currently resolve `yappy` via `binaryPath`, `YAPPY_BIN`, a bundled `bin/` binary, or `PATH`. Automated cross-platform prebuilt binary releases (GitHub Releases + install-time downloaders) are planned for v0.3.

---

## Repository layout

```text
yappy/
├── ARCHITECTURE.md
├── README.md
├── Cargo.toml                  # Rust workspace
├── .github/workflows/ci.yml    # Rust, Node, Python, and Web CI
├── crates/
│   ├── yappy-core/             # Audio capture, resampling, Silero VAD v5, Moonshine ONNX
│   └── yappy-cli/              # CLI flags, live stderr preview, JSONL output, model cache
└── packages/
    ├── node/                   # @yappy/node TypeScript SDK
    ├── python/                 # yappy-stt Python SDK
    └── web/                    # @yappy/web browser WASM SDK + standalone demo
```

---

## Milestones

- **v0.1 (Done):** Core Rust CLI (`yappy`, `yappy file`, `yappy models`), Silero VAD v5, pinned SHA-256 Moonshine `tiny`/`base` ONNX inference.
- **v0.2 (Done):** Live partial streaming (`--live`), `StreamEvent` JSONL schema, Node/Python/Web SDKs, CI workflow.
- **v0.3 (Done):** Pure-Rust MP3/OGG/FLAC/WAV decoding (`symphonia`), VAD-segmented file timestamps (`--segments`), `--srt` subtitle export, cross-platform GitHub Release workflow (`.github/workflows/release.yml`), and SHA-256-verified binary downloaders for `@yappy/node` and `yappy-stt`.
