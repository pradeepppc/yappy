import assert from "node:assert/strict";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { Yappy } from "../dist/index.js";
import { parseSha256Sums, resolveTarget } from "../scripts/install.mjs";

function makeMockBin(dir, scriptBody) {
  const binPath = join(dir, "mock-yappy");
  writeFileSync(binPath, `#!/usr/bin/env node\n${scriptBody}\n`, "utf8");
  chmodSync(binPath, 0o755);
  return binPath;
}

test("listen emits partials and resolves final segment", async () => {
  const dir = mkdtempSync(join(tmpdir(), "yappy-node-"));
  try {
    const bin = makeMockBin(
      dir,
      `
      console.log(JSON.stringify({ type: "partial", text: "hello", start_ms: 0, end_ms: 400, model: "moonshine-tiny" }));
      console.log(JSON.stringify({ type: "final", text: "hello world", start_ms: 0, end_ms: 900, model: "moonshine-tiny", inference_ms: 120 }));
      `,
    );

    const partials = [];
    const client = new Yappy({ binaryPath: bin });
    const seg = await client.listen({
      onPartial: (ev) => partials.push(ev.text),
    });

    assert.deepEqual(partials, ["hello"]);
    assert.equal(seg.text, "hello world");
    assert.equal(seg.inference_ms, 120);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("stream yields partial and final events", async () => {
  const dir = mkdtempSync(join(tmpdir(), "yappy-node-"));
  try {
    const bin = makeMockBin(
      dir,
      `
      console.log(JSON.stringify({ type: "partial", text: "fix", start_ms: 0, end_ms: 300, model: "moonshine-tiny" }));
      console.log(JSON.stringify({ type: "final", text: "fix tests", start_ms: 0, end_ms: 800, model: "moonshine-tiny", inference_ms: 110 }));
      `,
    );

    const client = new Yappy({ binaryPath: bin });
    const events = [];
    for await (const ev of client.stream()) {
      events.push(ev);
    }
    assert.equal(events.length, 2);
    assert.equal(events[0].type, "partial");
    assert.equal(events[1].type, "final");
    assert.equal(events[1].text, "fix tests");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("transcribeFile passes -- separator and parses JSON", async () => {
  const dir = mkdtempSync(join(tmpdir(), "yappy-node-"));
  try {
    const bin = makeMockBin(
      dir,
      `
      const args = process.argv.slice(2);
      if (args[0] !== "file" || args[args.length - 2] !== "--" || args[args.length - 1] !== "-dash.wav") process.exit(2);
      console.log(JSON.stringify({ text: "from file", start_ms: 0, end_ms: 1500, model: "moonshine-tiny", inference_ms: 99 }));
      `,
    );

    const client = new Yappy({ binaryPath: bin, offline: true });
    const seg = await client.transcribeFile("-dash.wav");
    assert.equal(seg.text, "from file");
    assert.equal(seg.end_ms, 1500);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("missing binary rejects cleanly without crashing process", async () => {
  const client = new Yappy({ binaryPath: "/nonexistent/path/to/yappy-missing" });
  await assert.rejects(() => client.listen(), /ENOENT/);
  await assert.rejects(async () => {
    for await (const _ev of client.stream()) {
      // unreachable
    }
  }, /ENOENT/);
});

test("pre-aborted signal rejects listen and returns empty stream", async () => {
  const ac = new AbortController();
  ac.abort();
  const client = new Yappy({ binaryPath: "/nonexistent/should-not-spawn" });
  await assert.rejects(() => client.listen({ signal: ac.signal }), /aborted/);
  const events = [];
  for await (const ev of client.stream({ signal: ac.signal })) {
    events.push(ev);
  }
  assert.deepEqual(events, []);
});

test("install script resolves targets and parses SHA256SUMS", () => {
  assert.deepEqual(resolveTarget("darwin", "arm64"), {
    target: "aarch64-apple-darwin",
    ext: "tar.gz",
    exe: "yappy",
  });
  assert.equal(resolveTarget("darwin", "x64"), null);
  assert.deepEqual(resolveTarget("linux", "x64"), {
    target: "x86_64-unknown-linux-gnu",
    ext: "tar.gz",
    exe: "yappy",
  });
  assert.deepEqual(resolveTarget("linux", "arm64"), {
    target: "aarch64-unknown-linux-gnu",
    ext: "tar.gz",
    exe: "yappy",
  });
  assert.deepEqual(resolveTarget("win32", "x64"), {
    target: "x86_64-pc-windows-msvc",
    ext: "zip",
    exe: "yappy.exe",
  });
  assert.equal(resolveTarget("freebsd", "arm64"), null);

  const hash = "A".repeat(64);
  const sums = parseSha256Sums(`${hash} *yappy-aarch64-apple-darwin.tar.gz\n`);
  assert.equal(sums.get("yappy-aarch64-apple-darwin.tar.gz"), hash.toLowerCase());
});
