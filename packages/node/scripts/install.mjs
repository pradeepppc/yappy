import { createHash, randomBytes } from "node:crypto";
import { execFileSync } from "node:child_process";
import {
  chmodSync,
  closeSync,
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const REPO_RE = /^(?!\.\.?\/)[A-Za-z0-9_.-]+\/(?!\.\.?$)[A-Za-z0-9_.-]+$/;
const VERSION_RE = /^v?\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?$/;
const REPO = process.env.YAPPY_REPO || "pradeepppc/yappy";
const HERE = dirname(fileURLToPath(import.meta.url));
const PKG_ROOT = join(HERE, "..");
const BIN_DIR = join(PKG_ROOT, "bin");
const MAX_ARCHIVE_BYTES = 100 * 1024 * 1024;
const FETCH_TIMEOUT_MS = 60_000;

export function resolveTarget(platform = process.platform, arch = process.arch) {
  if (platform === "darwin" && arch === "arm64") {
    return { target: "aarch64-apple-darwin", ext: "tar.gz", exe: "yappy" };
  }
  if (platform === "linux" && arch === "x64") {
    return { target: "x86_64-unknown-linux-gnu", ext: "tar.gz", exe: "yappy" };
  }
  if (platform === "linux" && arch === "arm64") {
    return { target: "aarch64-unknown-linux-gnu", ext: "tar.gz", exe: "yappy" };
  }
  if (platform === "win32" && arch === "x64") {
    return { target: "x86_64-pc-windows-msvc", ext: "zip", exe: "yappy.exe" };
  }
  return null;
}

export function parseSha256Sums(text) {
  const map = new Map();
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    const match = /^([a-fA-F0-9]{64})\s+\*?(.+)$/.exec(line);
    if (match) {
      map.set(match[2].trim(), match[1].toLowerCase());
    }
  }
  return map;
}

async function fetchBuffer(url, maxBytes = MAX_ARCHIVE_BYTES) {
  const res = await fetch(url, {
    redirect: "follow",
    signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${url}`);
  }
  if (res.url && !res.url.startsWith("https://")) {
    throw new Error(`Refusing non-HTTPS redirect target: ${res.url}`);
  }
  const contentLen = Number(res.headers.get("content-length") || 0);
  if (contentLen > maxBytes) {
    throw new Error(`Response exceeded max size (${maxBytes} bytes): ${url}`);
  }
  if (!res.body) {
    return Buffer.alloc(0);
  }
  const reader = res.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel();
        throw new Error(`Response exceeded max size (${maxBytes} bytes): ${url}`);
      }
      chunks.push(Buffer.from(value));
    }
  } finally {
    reader.releaseLock();
  }
  return Buffer.concat(chunks, total);
}

class ChecksumError extends Error {}

async function main() {
  if (process.env.YAPPY_SKIP_DOWNLOAD === "1" || process.env.YAPPY_BIN) {
    return;
  }

  if (!REPO_RE.test(REPO)) {
    console.warn(`[@yappy/node] Ignoring invalid YAPPY_REPO value: ${REPO}`);
    return;
  }

  const info = resolveTarget();
  if (!info) {
    console.warn(
      `[@yappy/node] No prebuilt binary for ${process.platform}/${process.arch}; build from source or set YAPPY_BIN.`,
    );
    return;
  }

  const destBin = join(BIN_DIR, info.exe);
  if (existsSync(destBin) && lstatSync(destBin).isFile()) {
    return;
  }

  const pkg = JSON.parse(readFileSync(join(PKG_ROOT, "package.json"), "utf8"));
  const rawVersion = process.env.YAPPY_VERSION || String(pkg.version);
  if (!VERSION_RE.test(rawVersion)) {
    console.warn(`[@yappy/node] Ignoring invalid YAPPY_VERSION value: ${rawVersion}`);
    return;
  }
  const tag = rawVersion.startsWith("v") ? rawVersion : `v${rawVersion}`;
  const asset = `yappy-${info.target}.${info.ext}`;
  const baseUrl = `https://github.com/${REPO}/releases/download/${tag}`;

  const workDir = mkdtempSync(join(tmpdir(), "yappy-install-"));
  const extractDir = join(workDir, "extracted");
  let stagedBin = null;
  try {
    const sumsBuf = await fetchBuffer(`${baseUrl}/SHA256SUMS.txt`, 1024 * 1024);
    const sums = parseSha256Sums(sumsBuf.toString("utf8"));
    const expected = sums.get(asset);
    if (!expected) {
      throw new Error(`SHA256SUMS.txt missing entry for ${asset}`);
    }

    const archiveBuf = await fetchBuffer(`${baseUrl}/${asset}`);
    const actual = createHash("sha256").update(archiveBuf).digest("hex");
    if (actual !== expected) {
      throw new ChecksumError(`SHA-256 mismatch for ${asset}: expected ${expected}, got ${actual}`);
    }

    mkdirSync(extractDir, { recursive: true });
    mkdirSync(BIN_DIR, { recursive: true });
    const archivePath = join(workDir, asset);
    writeFileSync(archivePath, archiveBuf);

    if (info.ext === "tar.gz") {
      execFileSync("tar", ["-xzf", archivePath, "-C", extractDir, "--", info.exe]);
    } else {
      const psScript = [
        "Add-Type -AssemblyName System.IO.Compression.FileSystem;",
        "$zip = [System.IO.Compression.ZipFile]::OpenRead($env:YAPPY_ZIP);",
        "try {",
        "  $entry = $zip.GetEntry($env:YAPPY_EXE);",
        "  if (-not $entry) { throw 'missing executable in zip' }",
        "  if ($entry.Length -gt [int64]$env:YAPPY_MAX) { throw 'executable exceeds size limit' }",
        "  $dest = Join-Path $env:YAPPY_DEST $env:YAPPY_EXE;",
        "  $in = $entry.Open(); $out = [System.IO.File]::Open($dest, [System.IO.FileMode]::CreateNew);",
        "  try { $in.CopyTo($out) } finally { $out.Dispose(); $in.Dispose() }",
        "} finally { $zip.Dispose() }",
      ].join(" ");
      execFileSync("powershell", ["-NoProfile", "-Command", psScript], {
        env: {
          ...process.env,
          YAPPY_ZIP: archivePath,
          YAPPY_DEST: extractDir,
          YAPPY_EXE: info.exe,
          YAPPY_MAX: String(MAX_ARCHIVE_BYTES),
        },
      });
    }

    const extractedBin = join(extractDir, info.exe);
    const stat = lstatSync(extractedBin);
    if (!stat.isFile()) {
      throw new Error(`Extracted ${info.exe} is not a regular file`);
    }
    if (stat.size > MAX_ARCHIVE_BYTES) {
      throw new Error(`Extracted ${info.exe} exceeds size limit (${MAX_ARCHIVE_BYTES} bytes)`);
    }

    const binBytes = readFileSync(extractedBin);
    stagedBin = join(BIN_DIR, `.${info.exe}.${randomBytes(8).toString("hex")}.tmp`);
    const fd = openSync(stagedBin, "wx", info.ext === "tar.gz" ? 0o755 : 0o644);
    try {
      writeFileSync(fd, binBytes);
    } finally {
      closeSync(fd);
    }
    if (info.ext === "tar.gz") {
      chmodSync(stagedBin, 0o755);
    }
    renameSync(stagedBin, destBin);
  } catch (err) {
    if (err instanceof ChecksumError) {
      console.error(`[@yappy/node] ${err.message}`);
      process.exitCode = 1;
      return;
    }
    // Do not fail `npm install` in offline/dev environments where no release tag exists yet.
    console.warn(
      `[@yappy/node] Could not download prebuilt binary (${err instanceof Error ? err.message : String(err)}). ` +
        `Build from source or set YAPPY_BIN.`,
    );
  } finally {
    if (stagedBin) {
      rmSync(stagedBin, { force: true });
    }
    rmSync(workDir, { recursive: true, force: true });
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  void main();
}
