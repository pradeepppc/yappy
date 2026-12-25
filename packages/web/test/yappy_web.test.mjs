import assert from "node:assert/strict";
import test from "node:test";

import { YappyWeb } from "../dist/index.js";

class MockWorker {
  static instances = [];

  constructor(url, opts) {
    this.url = url;
    this.opts = opts;
    this.messages = [];
    this.terminated = false;
    this.onmessage = null;
    this.onerror = null;
    MockWorker.instances.push(this);
  }

  postMessage(msg) {
    this.messages.push(msg);
    if (MockWorker.handler) {
      MockWorker.handler(this, msg);
      return;
    }
    queueMicrotask(() => {
      if (this.terminated) return;
      if (msg.type === "init") {
        this.onmessage?.({ data: { id: msg.id, type: "ready", model: `moonshine-${msg.model}` } });
      } else if (msg.type === "transcribe") {
        this.onmessage?.({
          data: {
            id: msg.id,
            type: "result",
            text: "mock transcript",
            inference_ms: 42,
            model: "moonshine-tiny",
          },
        });
      }
    });
  }

  terminate() {
    this.terminated = true;
  }
}

test("YappyWeb deduplicates concurrent init() calls", async () => {
  MockWorker.instances = [];
  MockWorker.handler = null;
  const origWorker = globalThis.Worker;
  globalThis.Worker = MockWorker;
  try {
    const yappy = new YappyWeb({ model: "tiny", workerUrl: "https://example.test/worker.js" });
    await Promise.all([yappy.init(), yappy.init(), yappy.init()]);

    assert.equal(MockWorker.instances.length, 1);
    const initMsgs = MockWorker.instances[0].messages.filter((m) => m.type === "init");
    assert.equal(initMsgs.length, 1);

    const seg = await yappy.transcribe(new Float32Array(16_000));
    assert.equal(seg.text, "mock transcript");
    assert.equal(seg.inference_ms, 42);
    assert.equal(seg.end_ms, 1000);

    await yappy.destroy();
    assert.equal(MockWorker.instances[0].terminated, true);
  } finally {
    globalThis.Worker = origWorker;
  }
});

test("YappyWeb recovers cleanly after worker crash and suppresses errors on destroy()", async () => {
  MockWorker.instances = [];
  MockWorker.handler = null;
  const origWorker = globalThis.Worker;
  globalThis.Worker = MockWorker;
  try {
    const errors = [];
    const yappy = new YappyWeb({ model: "tiny", workerUrl: "https://example.test/worker.js" });
    yappy.on("error", (err) => errors.push(err.message));

    await yappy.init();
    assert.equal(MockWorker.instances.length, 1);

    // Simulate a post-init worker crash while a transcribe call is pending.
    MockWorker.handler = (worker, msg) => {
      if (msg.type === "transcribe") {
        queueMicrotask(() => worker.onerror?.({ message: "WASM OOM" }));
      }
    };
    await assert.rejects(() => yappy.transcribe(new Float32Array(8000)), /WASM OOM/);
    assert.equal(errors.length, 1);
    assert.equal(MockWorker.instances[0].terminated, true);

    // Next call should transparently spawn a fresh worker and recover.
    MockWorker.handler = null;
    const recovered = await yappy.transcribe(new Float32Array(8000));
    assert.equal(MockWorker.instances.length, 2);
    assert.equal(recovered.text, "mock transcript");

    // destroy() must not emit a spurious error event.
    await yappy.destroy();
    assert.equal(errors.length, 1);
  } finally {
    globalThis.Worker = origWorker;
  }
});

test("YappyWeb endpointing ignores short clicks and finalizes speech after silence", async () => {
  MockWorker.instances = [];
  MockWorker.handler = null;
  const origWorker = globalThis.Worker;
  globalThis.Worker = MockWorker;
  try {
    const finals = [];
    const yappy = new YappyWeb({
      model: "tiny",
      live: false,
      silenceMs: 128,
      energyThreshold: 0.05,
      workerUrl: "https://example.test/worker.js",
    });
    yappy.on("final", (ev) => finals.push(ev));
    await yappy.init();

    // Short 64ms click (< 160ms minSpeech) followed by 192ms silence -> ignored.
    const click = new Float32Array(1024).fill(0.5);
    const silence = new Float32Array(1024).fill(0.0);
    yappy.handleAudioChunk(click);
    yappy.handleAudioChunk(silence);
    yappy.handleAudioChunk(silence);
    yappy.handleAudioChunk(silence);
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(finals.length, 0);

    // 256ms of speech (4 * 1024 samples) followed by 192ms silence -> finalized.
    for (let i = 0; i < 4; i++) yappy.handleAudioChunk(click);
    for (let i = 0; i < 3; i++) yappy.handleAudioChunk(silence);
    await yappy.stop();

    assert.equal(finals.length, 1);
    assert.equal(finals[0].text, "mock transcript");
    assert.equal(finals[0].type, "final");

    await yappy.destroy();
  } finally {
    globalThis.Worker = origWorker;
  }
});
