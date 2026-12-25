import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { Yappy } from "../dist/index.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(HERE, "..", "..", "..");

function findRealBinary() {
  const candidates = [
    process.env.YAPPY_BIN,
    join(REPO_ROOT, "target", "release", process.platform === "win32" ? "yappy.exe" : "yappy"),
    join(REPO_ROOT, "target", "debug", process.platform === "win32" ? "yappy.exe" : "yappy"),
  ].filter(Boolean);
  return candidates.find((p) => existsSync(p)) ?? null;
}

test("mid-flight AbortSignal cleanly stops streaming child process", async () => {
  const dir = mkdtempSync(join(tmpdir(), "yappy-node-abort-"));
  try {
    const bin = join(dir, "slow-yappy");
    writeFileSync(
      bin,
      `#!/usr/bin/env node
      console.log(JSON.stringify({ type: "partial", text: "still talking", start_ms: 0, end_ms: 400, model: "moonshine-tiny" }));
      setInterval(() => {}, 1000);
      `,
      "utf8",
    );
    chmodSync(bin, 0o755);

    const ac = new AbortController();
    const client = new Yappy({ binaryPath: bin });
    const received = [];
    for await (const ev of client.stream({ signal: ac.signal })) {
      received.push(ev);
      ac.abort();
    }
    assert.equal(received.length, 1);
    assert.equal(received[0].text, "still talking");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("real yappy binary: listModels and offline missing-model error", async (t) => {
  const bin = findRealBinary();
  if (!bin) {
    t.skip("real yappy binary not built in this environment");
    return;
  }

  const cacheDir = mkdtempSync(join(tmpdir(), "yappy-empty-cache-"));
  try {
    const client = new Yappy({ binaryPath: bin, cacheDir, offline: true });
    const models = await client.listModels();
    assert.equal(models.length, 2);
    assert.deepEqual(
      models.map((m) => m.name),
      ["moonshine-tiny", "moonshine-base"],
    );
    assert.ok(models.every((m) => m.cached === false));

    await assert.rejects(() => client.transcribeFile("nonexistent.wav"), /offline mode|failed/i);
  } finally {
    rmSync(cacheDir, { recursive: true, force: true });
  }
});

test("real yappy binary: end-to-end WAV transcription with cached tiny model", async (t) => {
  const bin = findRealBinary();
  if (!bin) {
    t.skip("real yappy binary not built in this environment");
    return;
  }

  const client = new Yappy({ binaryPath: bin, model: "tiny", offline: true });
  const models = await client.listModels();
  const tiny = models.find((m) => m.name === "moonshine-tiny");
  if (!tiny?.cached) {
    t.skip("moonshine-tiny model is not cached locally");
    return;
  }

  const dir = mkdtempSync(join(tmpdir(), "yappy-e2e-wav-"));
  const wav = join(dir, "hello.wav");
  try {
    try {
      execFileSync("say", ["-o", wav, "--data-format=LEI16@16000", "Node SDK integration test works."]);
    } catch {
      t.skip("macOS `say` not available to synthesize speech WAV");
      return;
    }

    const seg = await client.transcribeFile(wav);
    assert.equal(seg.model, "moonshine-tiny");
    assert.ok(seg.inference_ms > 0);
    assert.match(seg.text.toLowerCase(), /node|integration|test|works/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
