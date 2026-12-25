# @yappy/node

Offline, CPU-only English speech-to-text for Node.js CLIs, Electron apps, and local backends. Zero runtime npm dependencies — wraps the `yappy` binary over JSONL.

## Install (from repo)

```bash
cd packages/node
npm install
npm run build
```

On install, `scripts/install.mjs` downloads and SHA-256-verifies the matching `yappy` binary from GitHub Releases (set `YAPPY_BIN=/path/to/yappy` or `YAPPY_SKIP_DOWNLOAD=1` to use a local binary).

## Usage

```ts
import { Yappy } from "@yappy/node";

const yappy = new Yappy({ model: "tiny" });

// 1. Listen for one utterance with live partial updates
const seg = await yappy.listen({
  onPartial: (ev) => process.stderr.write(`\r${ev.text}`),
});
console.log(seg.text);

// 2. Continuous stream with AbortController
const controller = new AbortController();
for await (const event of yappy.stream({ signal: controller.signal })) {
  if (event.type === "partial") {
    console.log("...", event.text);
  } else {
    console.log("FINAL:", event.text, `(${event.inference_ms}ms)`);
  }
}

// 3. Offline audio/video transcription (WAV, MP3, OGG, FLAC, M4A, MP4)
const result = await yappy.transcribeFile("./clip.m4a");
console.log(result.text);
```

Set `YAPPY_BIN=/path/to/yappy` (or pass `binaryPath`) if `yappy` is not on your `PATH`.
