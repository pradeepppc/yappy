# yappy

Offline, CPU-only English speech-to-text for the terminal, AI agents, desktop apps, and web apps.

`yappy` ships as a single Rust binary you can pipe into any CLI, run as a local HTTP server or MCP server, or embed via drop-in SDKs for Node.js, Python, and browsers (WebAssembly). No GPU, no Python runtime, no FFmpeg, no API keys, and no OS accessibility hacks.

```bash
# Pipe voice straight into any CLI
yappy | claude

# Live word-by-word preview on stderr while keeping stdout clean for pipes
yappy --live | claude

# Continuous streaming with partial + final JSONL events
yappy --stream --live --json

# Dictate a commit message or GitHub issue (with filler stripping)
git commit -m "$(yappy --clean)"
gh issue create --title "Login bug" --body "$(yappy --clean)"

# Transcribe audio or video (WAV, MP3, OGG, FLAC, M4A, MP4) offline
yappy file recording.m4a --json --offline

# Generate SubRip (.srt) subtitles with VAD-segmented timestamps
yappy file demo.mp4 --srt > captions.srt
```

## Custom vocabulary & filler cleanup

Strip spoken fillers (`um`, `umm`, `uh`, `uhh`, `er`, `erm`, `hmm`, `ah`) with `--clean`, and fix domain-specific jargon with a simple glossary file (`--vocab vocab.txt`, `YAPPY_VOCAB`, or auto-loaded from your OS config dir at `yappy/vocab.txt`):

```text
# vocab.txt (one rule per line: spoken => replacement)
hyper frames => HyperFrames
cue ber net ees => Kubernetes
post gres => PostgreSQL
```

```bash
yappy --clean --vocab vocab.txt | claude
```

## Built-in MCP server (`yappy mcp`)

Expose `listen` (microphone dictation) and `transcribe_file` directly to Claude Desktop, Cursor, or any MCP-compatible agent over stdio JSON-RPC 2.0:

```json
{
  "mcpServers": {
    "yappy": {
      "command": "yappy",
      "args": ["mcp", "--clean"]
    }
  }
}
```

## Warm local HTTP server (`yappy serve`)

Keep Moonshine and Silero VAD warm in RAM for sub-second repeated transcriptions over loopback HTTP (`127.0.0.1:8787` by default):

```bash
yappy serve --clean
```

```bash
curl -s http://127.0.0.1:8787/health
curl -s -X POST --data-binary @clip.m4a "http://127.0.0.1:8787/transcribe?ext=m4a&srt=1"
```

Query parameters on `POST /transcribe`: `ext` (`wav`, `mp3`, `ogg`, `flac`, `m4a`, `mp4`), `segments=1`, `srt=1`, `clean=1`. Non-loopback binds require `--allow-remote`.

## SDKs (same event contract everywhere)

- **Node.js / Electron (`packages/node`):** `@yappy/node` — zero-dependency TypeScript wrapper (`listen`, `stream`, `transcribeFile`) with `AbortSignal` support and an install-time SHA-256-verified binary downloader (`YAPPY_BIN`, `YAPPY_SKIP_DOWNLOAD`, `YAPPY_VERSION`, `YAPPY_REPO`).
- **Python (`packages/python`):** `yappy-stt` — zero-dependency stdlib wrapper (`listen`, `stream`, `transcribe_file`) with a `yappy-download` SHA-256-verified binary downloader.
- **Web / Browser (`packages/web`):** `@yappy/web` — runs Moonshine ONNX 100% client-side in a Web Worker via WebAssembly with RMS energy VAD (cached in the browser after first load).

## Prebuilt binaries & building from source

GitHub Releases publish SHA-256-verified binaries for:
- macOS Apple Silicon (`aarch64-apple-darwin`, macOS 13.4+)
- Linux x86_64 (`x86_64-unknown-linux-gnu`) and ARM64 (`aarch64-unknown-linux-gnu`)
- Windows x86_64 (`x86_64-pc-windows-msvc`)

*(Intel Macs are not covered by upstream `ort` prebuilt binaries; build from source with a custom `ORT_LIB_LOCATION` if targeting `x86_64-apple-darwin`.)*

To build from source, install Rust 1.92+ (`rustup`). On Linux, also install ALSA headers (`sudo apt-get install libasound2-dev pkg-config`). The first build downloads prebuilt ONNX Runtime libraries via `ort`.

```bash
cargo build --release
./target/release/yappy
```

On first run, `yappy` downloads the quantized Moonshine `tiny` model (~26 MB) and Silero VAD v5 (~2 MB), verifies their SHA-256 checksums, and caches them locally. Run `yappy models download tiny` once to pre-populate the cache for `--offline` use.

## Measured performance (CPU-only, `--release`)

Measured on Apple Silicon (`moonshine-tiny`, zero GPU):
- **1.7 s command:** ~221 ms inference (~7.8x real-time), ~243 MiB peak RSS
- **6.1 s sentence:** ~383 ms inference (~16.0x real-time), ~399 MiB peak RSS
- **Model footprint:** ~26 MB (`tiny`) or ~57 MB (`base`) quantized ONNX + ~2 MB Silero VAD v5

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full technical design and tradeoffs.

## License

MIT — see [LICENSE](./LICENSE).
