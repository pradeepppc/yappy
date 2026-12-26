# yappy-web

100% client-side, CPU-only English speech-to-text for any web app. Runs Moonshine ONNX (~30 MB `tiny` or ~57 MB `base`) inside a Web Worker via WebAssembly with RMS energy VAD, cached in the browser after first load — zero backend server, zero API keys, zero GPU required.

## Install

```bash
npm install yappy-web
```

## Run the browser demo locally

```bash
cd packages/web
npm install
npm run build
python3 -m http.server 8080
# Open http://localhost:8080/demo/ in Chrome, Edge, or Safari
```

## Usage (with Vite / webpack / esbuild)

```ts
import { YappyWeb } from "yappy-web";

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
- First load downloads ~30 MB (`tiny`) and caches it in the browser automatically.
- Without a bundler, pass a custom `workerUrl` (see [demo/index.html](./demo/index.html) for a zero-bundler example).
