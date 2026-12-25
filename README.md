# yappy

Offline, CPU-only English speech-to-text for the terminal, desktop apps, and web apps.

`yappy` ships as a single Rust binary you can pipe into any CLI, plus drop-in SDKs for Node.js, Python, and browsers (WebAssembly). No GPU, no Python runtime, no API keys, and no OS accessibility hacks.

```bash
# Pipe voice straight into any CLI
yappy | claude

# Live word-by-word preview on stderr while keeping stdout clean for pipes
yappy --live | claude

# Continuous streaming with partial + final JSONL events
yappy --stream --live --json

# Dictate a commit message or GitHub issue
git commit -m "$(yappy)"
gh issue create --title "Login bug" --body "$(yappy)"

# Transcribe an audio file (WAV, MP3, OGG, FLAC) offline
yappy file recording.mp3 --json --offline

# Generate SubRip (.srt) subtitles with VAD-segmented timestamps
yappy file podcast.ogg --srt > captions.srt
```

## SDKs (same event contract everywhere)

- **Node.js / Electron (`packages/node`):** `@yappy/node` — zero-dependency TypeScript wrapper (`listen`, `stream`, `transcribeFile`) with `AbortSignal` support.
- **Python (`packages/python`):** `yappy-stt` — zero-dependency stdlib wrapper (`listen`, `stream`, `transcribe_file`).
- **Web / Browser (`packages/web`):** `@yappy/web` — runs Moonshine ONNX 100% client-side in a Web Worker via WebAssembly (cached in the browser after first load).

## Build from source

Requires Rust (`rustup`). On Linux, also install ALSA headers (`sudo apt-get install libasound2-dev pkg-config`). The first build downloads prebuilt ONNX Runtime binaries via `ort`.

```bash
cargo build --release
./target/release/yappy
```

On first run, `yappy` downloads the quantized Moonshine `tiny` model (~26 MB) and Silero VAD v5 (~2 MB), verifies their SHA-256 checksums, and caches them locally.

## Design targets

- **CPU-only:** ~220–380 ms inference on an ordinary laptop CPU (~8–16x faster than real-time).
- **Small footprint:** ~26 MB (`tiny`) or ~57 MB (`base`) quantized model, ~250 MB RSS on short commands, zero GPU required.
- **Cross-platform:** macOS, Linux, and Windows from one Rust codebase, plus WASM in browsers.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full technical design and tradeoffs.

## License

MIT — see [LICENSE](./LICENSE).
