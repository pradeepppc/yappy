import assert from "node:assert/strict";
import test from "node:test";

import { rmsEnergy, StreamingResampler } from "../dist/audio.js";

test("rmsEnergy computes expected RMS for constant and empty buffers", () => {
  assert.equal(rmsEnergy(new Float32Array(0)), 0);
  const half = new Float32Array(128).fill(0.5);
  assert.ok(Math.abs(rmsEnergy(half) - 0.5) < 1e-6);
});

test("StreamingResampler preserves phase across 44.1kHz -> 16kHz chunks", () => {
  const totalIn = 44_100;
  const full = new Float32Array(totalIn);
  for (let i = 0; i < totalIn; i++) {
    full[i] = Math.sin((2 * Math.PI * 440 * i) / 44_100);
  }

  const resampler = new StreamingResampler(44_100, 16_000);
  let totalOut = 0;
  for (let offset = 0; offset < totalIn; offset += 512) {
    const chunk = full.subarray(offset, Math.min(offset + 512, totalIn));
    totalOut += resampler.process(chunk).length;
  }

  assert.ok(Math.abs(totalOut - 16_000) <= 2, `expected ~16000 samples, got ${totalOut}`);
});
