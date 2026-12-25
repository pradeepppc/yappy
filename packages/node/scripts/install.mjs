import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import {
  chmodSync,
  copyFileSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const REPO_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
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
  if (existsSync(destBin)) {
    return;
  }

  const pkg = JSON.parse(readFileSync(join(PKG_ROOT, "package.json"), "utf8"));
  const rawVersion = process.env.YAPPY_VERSION || String(pkg.version);
  const tag = rawVersion.startsWith("v") ? rawVersion : `v${rawVersion}`;
  const asset = `yappy-${info.target}.${info.ext}`;
  const baseUrl = `https://github.com/${REPO}/releases/download/${tag}`;

  const workDir = join(tmpdir(), `yappy-install-${process.pid}-${Date.now()}`);
  const extractDir = join(workDir, "extracted");
  const stagedBin = join(BIN_DIR, `.${info.exe}.${process.pid}.tmp`);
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
      throw new Error(`SHA-256 mismatch for ${asset}: expected ${expected}, got ${actual}`);
    }

    mkdirSync(extractDir, { recursive: true });
    mkdirSync(BIN_DIR, { recursive: true });
    const archivePath = join(workDir, asset);
    writeFileSync(archivePath, archiveBuf);

    if (info.ext === "tar.gz") {
      execFileSync("tar", ["-xzf", archivePath, "-C", extractDir, info.exe]);
    } else {
      execFileSync(
        "powershell",
        [
          "-NoProfile",
          "-Command",
          "Expand-Archive -Force -LiteralPath $env:YAPPY_ZIP -DestinationPath $env:YAPPY_DEST",
        ],
        {
          env: {
            ...process.env,
            YAPPY_ZIP: archivePath,
            YAPPY_DEST: extractDir,
          },
        },
      );
    }

    const extractedBin = join(extractDir, info.exe);
    const stat = lstatSync(extractedBin);
    if (!stat.isFile()) {
      throw new Error(`Extracted ${info.exe} is not a regular file`);
    }
    if (stat.size > MAX_ARCHIVE_BYTES) {
      throw new Error(`Extracted ${info.exe} exceeds size limit (${MAX_ARCHIVE_BYTES} bytes)`);
    }

    copyFileSync(extractedBin, stagedBin);
    if (info.ext === "tar.gz") {
      chmodSync(stagedBin, 0o755);
    }
    renameSync(stagedBin, destBin);
  } catch (err) {
    // Do not fail `npm install` in offline/dev environments where no release tag exists yet.
    console.warn(
      `[@yappy/node] Could not download prebuilt binary (${err instanceof Error ? err.message : String(err)}). ` +
        `Build from source or set YAPPY_BIN.`,
    );
  } finally {
    rmSync(stagedBin, { force: true });
    rmSync(workDir, { recursive: true, force: true });
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  void main();
}
