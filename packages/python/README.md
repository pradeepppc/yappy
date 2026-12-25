# yappy-stt

Zero-dependency Python SDK for offline, CPU-only English speech-to-text (wraps the `yappy` binary).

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

# 3. Transcribe a WAV file
res = client.transcribe_file("recording.wav")
print(res.text)
```

Set `YAPPY_BIN=/path/to/yappy` (or pass `binary_path=...`) if `yappy` is not on your `PATH`.
