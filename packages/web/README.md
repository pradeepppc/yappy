# @yappy/web

100% client-side, CPU-only English speech-to-text for any web app. Runs Moonshine ONNX (~26 MB `tiny` or ~57 MB `base`) inside a Web Worker via WebAssembly, cached in the browser after first load — zero backend server, zero API keys, zero GPU required.

## Usage

```ts
import { YappyWeb } from "@yappy/web";

const yappy = new YappyWeb({ model: "tiny", live: true });

await yappy.init((p) => {
  console.log(p.status, p.file, p.progress);
});

yappy.on("partial", (ev) => {
  livePreviewEl.textContent = ev.text;
});

yappy.on("final", (ev) => {
  transcriptEl.textContent += ev.text + "\n";
});

await yappy.start();
// Later:
await yappy.stop();
```

## Notes
- Browsers require `https://` (or `http://localhost`) and a user click/gesture to request microphone access.
- First load downloads ~26 MB (`tiny`) and caches it in the browser automatically.
- See [demo/index.html](./demo/index.html) for a working browser example.
