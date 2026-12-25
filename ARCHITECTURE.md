# Architecture

This document lays out how `yappy` is designed, the tradeoffs we are making on purpose, and how the codebase is structured so it stays small, fast on CPU, and easy to ship inside other tools.

## Goals and hard constraints

1. **Zero GPU requirement.** It has to work on a basic 8 GB laptop with no discrete GPU, including older Intel Macs, Linux machines, and Windows laptops.
2. **Low memory.** Stay under ~150 MB peak RSS during transcription (`tiny` model).
3. **Zero runtime dependencies.** End users should not need Python, FFmpeg, or system audio libraries preinstalled. One binary, plus a cached model file downloaded on first run.
4. **Composable by default.** `stdout` is strictly the transcript (plain text or JSONL). All logs, mic indicators, and download progress go to `stderr`.
5. **No OS key-injection hacks.** We do not simulate global keystrokes or ask for macOS Accessibility / Linux `xdotool` permissions. Tools integrate with `yappy` over pipes, CLI flags, or a library/sidecar interface.

Non-goals for v1:
- Multilingual transcription (English-only first so models stay tiny and accurate).
- System-wide GUI overlay / menu-bar app.
- Cloud fallback APIs.

---

## High-level pipeline

Everything flows through a simple linear audio pipeline:

```text
  [ Microphone (cpal) ]  or  [ Audio File (WAV/MP3/OGG) ]
            |
            v
  [ Resampler + Mono Mixdown ]  --> 16 kHz, f32 mono PCM
            |
            v
  [ Ring Buffer + Silero VAD ]  --> detects speech start / trailing silence
            |
            v
  [ Moonshine ONNX (ort) ]      --> encoder -> autoregressive decoder (CPU)
            |
            v
  [ Output Formatter ]          --> stdout (text | jsonl | srt)
```

In live mic mode (`yappy` / `yappy listen`), the audio callback thread stays lock-free and only pushes raw samples into a bounded ring buffer. A worker thread reads 32 ms frames (512 samples at 16 kHz), runs Silero VAD, accumulates voiced segments, and triggers Moonshine once trailing silence crosses the endpoint threshold (default ~700 ms).

Keeping audio capture isolated from inference prevents buffer underruns on slow CPUs.

---

## Key technical choices

### Why Rust

We need one codebase that compiles to static/self-contained binaries for macOS (arm64/x86_64), Linux (x86_64/arm64), and Windows (x86_64), and can also be wrapped cleanly by Node (`npm`) and Python (`pip`) without shipping a runtime.

- `cpal` handles native audio capture across CoreAudio, ALSA/PulseAudio, and WASAPI.
- `rubato` (or a lightweight linear/sinc resampler) converts whatever sample rate the hardware mic reports (usually 44.1 kHz or 48 kHz) down to 16 kHz mono.
- `ort` (ONNX Runtime bindings for Rust) runs both Silero VAD and Moonshine on CPU with SIMD (AVX2 / NEON) enabled out of the box.

### Why Moonshine instead of Whisper

Whisper is great for long batch files, but it pads every input window to 30 seconds of mel-spectrogram compute. If someone says a 2.5-second CLI command ("fix the failing test in auth.rs"), Whisper still pays for 30 seconds of encoder work.

Moonshine's compute scales with the actual audio length:
- `moonshine-tiny` (~27M params): ~26 MB quantized ONNX.
- `moonshine-base` (~61M params): ~57 MB quantized ONNX.
- English models and core runtime are MIT-licensed.

For short-to-medium voice commands and dictation on CPU-only laptops, Moonshine gives noticeably lower latency and smaller downloads than Whisper `base.en`/`small.en`. We keep the inference engine behind a small Rust trait (`Transcriber`) so adding another backend (e.g., `whisper.cpp` or Parakeet) later does not leak into the CLI or audio layer.

### Why Silero VAD

Energy-based silence detection breaks as soon as a laptop fan spins up or someone sits in a coffee shop. Silero VAD is ~2 MB in ONNX, runs in <1 ms per 32 ms frame on CPU, and runs inside the exact same `ort` runtime we already link for Moonshine.

---

## Resource budget

Rough targets we test against on a standard CPU-only laptop:

| Component | Disk | Peak RAM | Notes |
| --- | --- | --- | --- |
| `yappy` binary (+ ORT) | ~12–18 MB | ~25 MB | Stripped release build |
| Silero VAD (ONNX) | ~2 MB | ~10 MB | Bundled or cached on first run |
| Moonshine `tiny` (int8) | ~26 MB | ~90–110 MB | Default model |
| Moonshine `base` (int8) | ~57 MB | ~160–200 MB | Opt-in via `--model base` |

Total target with default settings: **<50 MB on disk, <150 MB RAM, 0 GPU**.

---

## CLI design

The CLI is intentionally minimal so it feels like `rg` or `jq`:

```bash
# Listen once, stop on silence, print transcript to stdout
yappy

# Continuous mode: emit one line per utterance until Ctrl+C
yappy --stream

# Push-to-talk / manual stop (press Enter to finish)
yappy --manual

# Structured output with timestamps (for captions, agents, video editors)
yappy --json
yappy file input.wav --json

# Model & cache controls
yappy --model base
yappy models download tiny
yappy --offline   # fail instead of downloading if model is missing
```

JSONL output format (`--json`):

```json
{"text": "cut the intro to three seconds", "start_ms": 0, "end_ms": 2140, "model": "moonshine-tiny", "inference_ms": 185}
```

Exit codes:
- `0` — transcription succeeded (even if speech was empty unless `--fail-empty` is passed)
- `1` — runtime/audio/model error
- `2` — invalid arguments
- `130` — interrupted (`SIGINT`)

---

## Model caching & offline behavior

Models are stored in the standard OS cache directory (overridable via `YAPPY_CACHE_DIR`):

- macOS: `~/Library/Caches/yappy/models/`
- Linux: `~/.cache/yappy/models/`
- Windows: `%LOCALAPPDATA%\yappy\models\`

On first run, `yappy` downloads the selected quantized model over HTTPS, verifies its SHA-256 checksum, and writes it atomically (temp file + rename) so interrupted downloads never leave corrupted weights behind. After that, `yappy` makes zero network calls.

---

## Embedding in other apps and websites

The CLI is the first deliverable, but the repo is laid out so other runtimes can reuse the same contract and weights:

1. **CLIs & scripts:** Call `yappy` directly over pipes or `--json`.
2. **Node / Python projects:** Thin wrapper packages (`packages/node`, `packages/python`) download the matching prebuilt binary on install and expose `listen()` / `transcribe(path)` over `stdout` JSON. No native compiler toolchain required on the user's machine.
3. **Desktop apps (Electron / Tauri):** Bundle the binary as a sidecar, or run `yappy serve --port 0` (future milestone) for a local loopback WebSocket.
4. **Websites (future milestone):** `packages/web` runs the exact same 26 MB Moonshine ONNX weights inside a browser Web Worker using `onnxruntime-web` (WASM) + `getUserMedia`, cached in IndexedDB. Same JSON event shape as the CLI.

---

## Planned repository layout

```text
yappy/
├── ARCHITECTURE.md
├── README.md
├── Cargo.toml                  # Rust workspace
├── crates/
│   ├── yappy-core/             # Audio capture, resampling, VAD, Transcriber trait, Moonshine ONNX
│   └── yappy-cli/              # Argument parsing, stderr UI, stdout/JSONL formatting, model cache
├── packages/
│   ├── node/                   # Thin npm wrapper around prebuilt binaries (planned)
│   ├── python/                 # Thin pip wrapper around prebuilt binaries (planned)
│   └── web/                    # Browser WASM + Web Worker runtime (planned)
└── scripts/                    # Release packaging & checksum generation
```

---

## Milestones

- **v0.1 (Core CLI):** `yappy file <wav>` and `yappy` (mic + Silero VAD -> Moonshine `tiny` -> `stdout`), auto-download with SHA-256 check, macOS/Linux/Windows builds.
- **v0.2 (Streaming & Formats):** `--stream`, `--json` with segment timestamps, `--srt`, `--model base`, MP3/OGG decoding via `symphonia`.
- **v0.3 (Drop-in SDKs):** Prebuilt GitHub Release binaries + thin `npm` and `pip` wrappers + browser WASM package.
