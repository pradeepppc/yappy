import { pipeline, type AutomaticSpeechRecognitionPipeline } from "@huggingface/transformers";

import type { ModelKind } from "./types.js";

type WorkerRequest =
  | { id: number; type: "init"; model: ModelKind }
  | { id: number; type: "transcribe"; samples: Float32Array };

const MODEL_REPOS: Record<ModelKind, string> = {
  tiny: "onnx-community/moonshine-tiny-ONNX",
  base: "onnx-community/moonshine-base-ONNX",
};

let asr: AutomaticSpeechRecognitionPipeline | null = null;
let loadedModel: ModelKind = "tiny";

// Serialize all ONNX Runtime WASM calls because sessions are not re-entrant.
let queue: Promise<void> = Promise.resolve();

async function handleRequest(msg: WorkerRequest): Promise<void> {
  try {
    if (msg.type === "init") {
      loadedModel = msg.model;
      const repo = MODEL_REPOS[msg.model];
      asr = (await (pipeline as Function)("automatic-speech-recognition", repo, {
        dtype: "q8",
        device: "wasm",
        progress_callback: (info: Record<string, unknown>) => {
          self.postMessage({
            type: "progress",
            status: String(info.status ?? "loading"),
            file: typeof info.file === "string" ? info.file : undefined,
            progress: typeof info.progress === "number" ? info.progress : undefined,
          });
        },
      })) as AutomaticSpeechRecognitionPipeline;

      self.postMessage({ id: msg.id, type: "ready", model: `moonshine-${loadedModel}` });
      return;
    }

    if (msg.type === "transcribe") {
      if (!asr) {
        throw new Error("Worker not initialized — call init() first");
      }
      const start = performance.now();
      const out = await asr(msg.samples);
      const inferenceMs = Math.round(performance.now() - start);
      const text = Array.isArray(out)
        ? out.map((x) => x.text ?? "").join(" ").trim()
        : (out.text ?? "").trim();

      self.postMessage({
        id: msg.id,
        type: "result",
        text,
        inference_ms: inferenceMs,
        model: `moonshine-${loadedModel}`,
      });
    }
  } catch (err) {
    self.postMessage({
      id: msg.id,
      type: "error",
      message: err instanceof Error ? err.message : String(err),
    });
  }
}

self.addEventListener("message", (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  queue = queue.then(() => handleRequest(msg));
});
