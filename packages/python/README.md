# yappy-stt

Zero-dependency Python SDK for offline, CPU-only English speech-to-text (wraps the `yappy` binary).

## Install (from repo)

```bash
pip install ./packages/python
# Download and SHA-256-verify the prebuilt yappy binary for your platform:
yappy-download
```

Set `YAPPY_BIN=/path/to/yappy` (or pass `binary_path=...`) if you already have `yappy` installed elsewhere.

## Usage

```python
from yappy_stt import Yappy

client = Yappy(model="tiny")

# 1. Listen for one utterance with live partial updates
seg = client.listen(on_partial=lambda ev: print(f"\r{ev.text}", end="", flush=True))
print("\nFinal:", seg.text)

# 2. Continuous stream
for event in client.stream():
    if event.type == "partial":
        print("...", event.text)
    else:
        print("FINAL:", event.text, f"({event.inference_ms}ms)")

# 3. Transcribe an audio/video file (WAV, MP3, OGG, FLAC, M4A, MP4)
res = client.transcribe_file("recording.m4a")
print(res.text)
```
