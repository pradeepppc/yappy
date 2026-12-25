# yappy

Offline, CPU-only English speech-to-text for the terminal.

`yappy` is a single binary you can pipe into any CLI or bundle inside your own project. No GPU, no Python environment, no API keys, and no OS accessibility hacks. Talk into your mic, pause, and get clean text on `stdout`.

```bash
# Pipe voice straight into any CLI
yappy | claude

# Dictate a commit message or GitHub issue
git commit -m "$(yappy)"
gh issue create --title "Login bug" --body "$(yappy)"

# Transcribe a file with timestamps (useful for captions/video pipelines)
yappy file recording.wav --json
```

## Why this exists

Most local speech-to-text tools today fall into one of three buckets:

- **Desktop dictation apps** that simulate global keystrokes and require OS accessibility permissions (and break across Wayland/X11/macOS updates).
- **Python wrappers** that drag in a venv, `sounddevice`, and 500 MB of dependencies just to transcribe a 4-second prompt.
- **Tool-specific plugins** locked to one editor or coding agent.

`yappy` takes the Unix approach instead: one small Rust binary, a ~26 MB quantized Moonshine model, and standard `stdout` / JSON output. Status messages go to `stderr`; only the transcript touches `stdout`.

## Design targets

- **CPU-only:** Runs faster than real-time on an ordinary laptop CPU (no CUDA, no Metal required).
- **Small footprint:** ~26 MB (`tiny`) or ~57 MB (`base`) quantized model, under ~150 MB peak RAM.
- **Cross-platform:** macOS, Linux, and Windows from one codebase.
- **Embeddable:** Designed to be shipped as a standalone CLI first, with thin Node/Python wrappers and a browser WASM package sharing the same model weights later.

## Status

Early architecture and scaffolding phase. See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full technical design, tradeoffs, and milestone plan.

## License

MIT — see [LICENSE](./LICENSE).
