# yappy

Offline, CPU-only English speech-to-text for the terminal, AI agents, desktop apps, and web apps.

`yappy` ships as a single Rust binary you can pipe into any CLI, run as a local HTTP server or MCP server, or embed via drop-in SDKs for Node.js, Python, and browsers (WebAssembly). No GPU, no Python runtime, no FFmpeg, no API keys, and no OS accessibility hacks.

## Install

Download a prebuilt binary from [GitHub Releases](https://github.com/pradeepppc/yappy/releases/latest) (SHA-256 checksums in `SHA256SUMS.txt`):

**macOS (Apple Silicon, macOS 13.4+):**
```bash
curl -fsSL https://github.com/pradeepppc/yappy/releases/latest/download/yappy-aarch64-apple-darwin.tar.gz | tar -xz
sudo mkdir -p /usr/local/bin && sudo mv yappy /usr/local/bin/yappy
```

**Linux (x86_64 or ARM64):**
```bash
# x86_64 (glibc 2.35+)
curl -fsSL https://github.com/pradeepppc/yappy/releases/latest/download/yappy-x86_64-unknown-linux-gnu.tar.gz | tar -xz
# or ARM64 (glibc 2.39+): yappy-aarch64-unknown-linux-gnu.tar.gz
sudo mkdir -p /usr/local/bin && sudo mv yappy /usr/local/bin/yappy
```

**Windows (x86_64, PowerShell):**
```powershell
Invoke-WebRequest -Uri https://github.com/pradeepppc/yappy/releases/latest/download/yappy-x86_64-pc-windows-msvc.zip -OutFile yappy.zip
Expand-Archive -Force yappy.zip -DestinationPath .
.\yappy.exe --version
```

> **Unsigned binary note:** Installing via `curl` above avoids macOS Gatekeeper quarantine. If you download the archive in a browser on macOS, remove the quarantine attribute once with `xattr -d com.apple.quarantine ./yappy`. On Windows, click *More info → Run anyway* if SmartScreen prompts.

On first run, `yappy` downloads the quantized Moonshine `tiny` model (~30 MB) and Silero VAD v5 (~2 MB) once (~32 MB total), verifies SHA-256 checksums, and caches them locally. Run `yappy models download tiny` once to pre-populate the cache for `--offline` use.

## Quick start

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

Strip spoken fillers (`um`, `umm`, `uh`, `uhh`, `er`, `erm`, `hmm`, `ah`) with `--clean`, and fix domain-specific jargon with a simple glossary file (`--vocab vocab.txt`, `YAPPY_VOCAB`, or auto-loaded if present at `~/Library/Application Support/yappy/vocab.txt` on macOS, `~/.config/yappy/vocab.txt` on Linux, or `%APPDATA%\yappy\vocab.txt` on Windows):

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

Expose `listen` (microphone dictation) and `transcribe_file` directly to Claude Desktop, Cursor, or any MCP-compatible agent over stdio JSON-RPC 2.0.

Pre-download the model once (`yappy models download tiny`) so the first tool call doesn't wait on a download, and use the full path from `which yappy` (GUI apps on macOS don't always inherit shell `PATH`):

```json
{
  "mcpServers": {
    "yappy": {
      "command": "/usr/local/bin/yappy",
      "args": ["mcp", "--clean"]
    }
  }
}
```

*(On macOS, microphone permission for `listen` is granted to the host app—Claude Desktop / Cursor—under **System Settings → Privacy & Security → Microphone**.)*

## Warm local HTTP server (`yappy serve`)

Keep Moonshine and Silero VAD warm in RAM for sub-second repeated transcriptions over loopback HTTP (`127.0.0.1:8787` by default):

```bash
yappy serve --clean
```

```bash
curl -s http://127.0.0.1:8787/health
curl -s -X POST --data-binary @clip.m4a "http://127.0.0.1:8787/transcribe?ext=m4a&srt=1"
```

- Query parameters on `POST /transcribe`: `ext` (`wav`, `mp3`, `ogg`, `flac`, `m4a`, `mp4`), `segments=1`, `srt=1`, `clean=1`.
- Accepts raw audio/video bytes with `Content-Length` (no `multipart/form-data` or `Transfer-Encoding: chunked`), capped at 25 MiB / 10 minutes decoded audio. Rejects browser `Origin` headers on loopback binds; non-loopback binds require `--allow-remote`.

## SDKs (same event contract everywhere)

The SDK packages live in `packages/` in this repository (publishing to npm and PyPI after `v0.1.0`):

- **Node.js / Electron ([packages/node](./packages/node)):** `@yappy/node` — zero-dependency TypeScript wrapper (`listen`, `stream`, `transcribeFile`) with `AbortSignal` support and an install-time SHA-256-verified binary downloader (`YAPPY_BIN`, `YAPPY_SKIP_DOWNLOAD`, `YAPPY_VERSION`, `YAPPY_REPO`).
- **Python ([packages/python](./packages/python)):** `yappy-stt` — zero-dependency stdlib wrapper (`listen`, `stream`, `transcribe_file`) with a `yappy-download` SHA-256-verified binary downloader.
- **Web / Browser ([packages/web](./packages/web)):** `@yappy/web` — runs Moonshine ONNX 100% client-side in a Web Worker via WebAssembly with RMS energy VAD (cached in the browser after first load).

## Build from source

Requires Rust 1.92+ (`rustup`). On Linux, install ALSA and TLS build headers (`sudo apt-get install libasound2-dev pkg-config libssl-dev`). The first build downloads prebuilt ONNX Runtime libraries via `ort`. *(Intel Macs are not covered by upstream `ort` prebuilt binaries; build with a custom `ORT_LIB_LOCATION` if targeting `x86_64-apple-darwin`.)*

```bash
git clone https://github.com/pradeepppc/yappy.git
cd yappy
cargo build --release
./target/release/yappy
```

## Measured performance (CPU-only, `--release`)

Measured on Apple Silicon (`moonshine-tiny`, zero GPU):
- **1.7 s command:** ~221 ms inference (~7.8x real-time), ~243 MiB peak RSS
- **6.1 s sentence:** ~383 ms inference (~16.0x real-time), ~399 MiB peak RSS
- **Model footprint:** ~30 MB (`tiny`) or ~57 MB (`base`) quantized ONNX + ~2 MB Silero VAD v5

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full technical design and tradeoffs.

## License

MIT — see [LICENSE](./LICENSE).
