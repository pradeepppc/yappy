import { spawn, type ChildProcess } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";

import type {
  FinalEvent,
  ListenOptions,
  ModelInfo,
  ModelKind,
  StreamEvent,
  StreamOptions,
  TranscriptSegment,
  YappyOptions,
} from "./types.js";

export type {
  FinalEvent,
  ListenOptions,
  ModelInfo,
  ModelKind,
  PartialEvent,
  StreamEvent,
  StreamOptions,
  TranscriptSegment,
  YappyOptions,
} from "./types.js";

const MAX_STDERR_BYTES = 16 * 1024;

/**
 * Resolve the `yappy` executable path in order:
 * 1. Explicit `binaryPath` option
 * 2. `YAPPY_BIN` environment variable
 * 3. Bundled `bin/yappy(.exe)` next to this package
 * 4. `yappy` on `PATH`
 */
export function resolveBinary(binaryPath?: string): string {
  if (binaryPath) return binaryPath;
  if (process.env.YAPPY_BIN) return process.env.YAPPY_BIN;

  const exe = process.platform === "win32" ? "yappy.exe" : "yappy";
  const here = dirname(fileURLToPath(import.meta.url));
  const bundled = join(here, "..", "bin", exe);
  if (existsSync(bundled)) return bundled;

  return exe;
}

function buildEnv(opts: YappyOptions): NodeJS.ProcessEnv {
  if (!opts.cacheDir) return process.env;
  return { ...process.env, YAPPY_CACHE_DIR: opts.cacheDir };
}

function buildCommonArgs(opts: YappyOptions): string[] {
  const args: string[] = [];
  if (opts.model) args.push("--model", opts.model);
  if (opts.offline) args.push("--offline");
  if (opts.threads !== undefined) args.push("--threads", String(opts.threads));
  return args;
}

function parseJsonLine(line: string): Record<string, unknown> | null {
  const trimmed = line.trim();
  if (!trimmed) return null;
  try {
    return JSON.parse(trimmed) as Record<string, unknown>;
  } catch {
    return null;
  }
}

function appendBounded(buf: string, chunk: string): string {
  const next = buf + chunk;
  return next.length > MAX_STDERR_BYTES ? next.slice(next.length - MAX_STDERR_BYTES) : next;
}

function terminateChild(child: ChildProcess): void {
  if (!child.pid || child.exitCode !== null || child.signalCode !== null || child.killed) return;
  if (process.platform === "win32") {
    child.kill();
    return;
  }
  child.kill("SIGINT");
  const timer = setTimeout(() => {
    if (child.exitCode === null && child.signalCode === null) {
      child.kill("SIGKILL");
    }
  }, 1500);
  timer.unref();
  child.once("exit", () => clearTimeout(timer));
}

function trackExit(child: ChildProcess, onSpawnError?: () => void): Promise<number | null> {
  if (child.exitCode !== null || child.signalCode !== null) {
    return Promise.resolve(child.exitCode);
  }
  return new Promise((resolve, reject) => {
    child.once("error", (err) => {
      onSpawnError?.();
      reject(err);
    });
    child.once("close", (code) => resolve(code));
  });
}

/**
 * Reusable client for offline CPU speech-to-text in Node.js, Electron, or CLI tools.
 */
export class Yappy {
  private readonly defaults: YappyOptions;

  constructor(options: YappyOptions = {}) {
    this.defaults = options;
  }

  private merge<T extends YappyOptions>(overrides?: T): T {
    return { ...this.defaults, ...overrides } as T;
  }

  /** Listen for a single utterance, auto-stopping on silence. */
  async listen(options?: ListenOptions): Promise<TranscriptSegment> {
    const opts = this.merge(options);
    if (opts.signal?.aborted) {
      throw new Error("yappy: aborted");
    }

    const live = Boolean(opts.onPartial);
    const args = [...buildCommonArgs(opts), "--json"];
    if (live) {
      args.push("--live");
      if (opts.partialMs !== undefined) {
        args.push("--partial-ms", String(opts.partialMs));
      }
    }
    if (opts.silenceMs !== undefined) args.push("--silence-ms", String(opts.silenceMs));
    if (opts.vadThreshold !== undefined) args.push("--vad-threshold", String(opts.vadThreshold));

    const bin = resolveBinary(opts.binaryPath);
    const child = spawn(bin, args, {
      env: buildEnv(opts),
      stdio: ["ignore", "pipe", "pipe"],
    });

    const rl = createInterface({ input: child.stdout, crlfDelay: Infinity });
    const exitPromise = trackExit(child, () => rl.close());
    // Prevent unhandled rejection if `for await` throws before `exitPromise` is awaited.
    exitPromise.catch(() => {});

    const onAbort = () => terminateChild(child);
    opts.signal?.addEventListener("abort", onAbort, { once: true });

    let stderr = "";
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk: string) => {
      stderr = appendBounded(stderr, chunk);
    });

    let finalSeg: TranscriptSegment | null = null;

    try {
      for await (const line of rl) {
        const parsed = parseJsonLine(line);
        if (!parsed) continue;
        if (parsed.type === "partial") {
          opts.onPartial?.(parsed as unknown as StreamEvent & { type: "partial" });
        } else if (parsed.type === "final") {
          const { type: _t, ...seg } = parsed as unknown as FinalEvent;
          finalSeg = seg;
        } else if (parsed.type === undefined && typeof parsed.text === "string") {
          finalSeg = parsed as unknown as TranscriptSegment;
        }
      }

      const code = await exitPromise;
      if (opts.signal?.aborted) {
        throw new Error("yappy: aborted");
      }
      if (code !== 0) {
        throw new Error(stderr.trim() || `yappy exited with code ${code}`);
      }
      return (
        finalSeg ?? {
          text: "",
          start_ms: 0,
          end_ms: 0,
          model: opts.model === "base" ? "moonshine-base" : "moonshine-tiny",
          inference_ms: 0,
        }
      );
    } finally {
      rl.close();
      opts.signal?.removeEventListener("abort", onAbort);
      terminateChild(child);
    }
  }

  /** Continuously stream partial and final transcript events until aborted or stopped. */
  async *stream(options?: StreamOptions): AsyncGenerator<StreamEvent, void, void> {
    const opts = this.merge(options);
    if (opts.signal?.aborted) {
      return;
    }

    const live = opts.live ?? true;
    const args = [...buildCommonArgs(opts), "--stream", "--json"];
    if (live) {
      args.push("--live");
      if (opts.partialMs !== undefined) {
        args.push("--partial-ms", String(opts.partialMs));
      }
    }
    if (opts.silenceMs !== undefined) args.push("--silence-ms", String(opts.silenceMs));
    if (opts.vadThreshold !== undefined) args.push("--vad-threshold", String(opts.vadThreshold));

    const bin = resolveBinary(opts.binaryPath);
    const child = spawn(bin, args, {
      env: buildEnv(opts),
      stdio: ["ignore", "pipe", "pipe"],
    });

    const rl = createInterface({ input: child.stdout, crlfDelay: Infinity });
    const exitPromise = trackExit(child, () => rl.close());
    exitPromise.catch(() => {});

    const onAbort = () => terminateChild(child);
    opts.signal?.addEventListener("abort", onAbort, { once: true });

    let stderr = "";
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk: string) => {
      stderr = appendBounded(stderr, chunk);
    });

    try {
      for await (const line of rl) {
        const parsed = parseJsonLine(line);
        if (!parsed) continue;
        if (parsed.type === "partial" || parsed.type === "final") {
          yield parsed as unknown as StreamEvent;
        } else if (parsed.type === undefined && typeof parsed.text === "string") {
          yield { type: "final", ...(parsed as unknown as TranscriptSegment) };
        }
      }

      const code = await exitPromise;
      if (code !== 0 && code !== 130 && !opts.signal?.aborted) {
        throw new Error(stderr.trim() || `yappy exited with code ${code}`);
      }
    } finally {
      rl.close();
      opts.signal?.removeEventListener("abort", onAbort);
      terminateChild(child);
    }
  }

  /** Transcribe a local WAV file offline. */
  async transcribeFile(filePath: string, options?: YappyOptions): Promise<TranscriptSegment> {
    const opts = this.merge(options);
    const args = ["file", ...buildCommonArgs(opts), "--json", "--", filePath];
    const { stdout, stderr, code } = await runCapture(resolveBinary(opts.binaryPath), args, buildEnv(opts));
    if (code !== 0) {
      throw new Error(stderr.trim() || `yappy file exited with code ${code}`);
    }
    const parsed = parseJsonLine(stdout);
    if (!parsed || typeof parsed.text !== "string") {
      return {
        text: "",
        start_ms: 0,
        end_ms: 0,
        model: opts.model === "base" ? "moonshine-base" : "moonshine-tiny",
        inference_ms: 0,
      };
    }
    return parsed as unknown as TranscriptSegment;
  }

  /** Pre-download a Moonshine model and Silero VAD into the local cache. */
  async downloadModel(model?: ModelKind): Promise<void> {
    const target = model ?? this.defaults.model ?? "tiny";
    const args = ["models", "download", target];
    if (this.defaults.offline) args.push("--offline");
    const { stderr, code } = await runCapture(
      resolveBinary(this.defaults.binaryPath),
      args,
      buildEnv(this.defaults),
    );
    if (code !== 0) {
      throw new Error(stderr.trim() || `yappy models download exited with code ${code}`);
    }
  }

  /** List supported models and whether they are cached locally. */
  async listModels(): Promise<ModelInfo[]> {
    const { stdout, stderr, code } = await runCapture(
      resolveBinary(this.defaults.binaryPath),
      ["models", "list"],
      buildEnv(this.defaults),
    );
    if (code !== 0) {
      throw new Error(stderr.trim() || `yappy models list exited with code ${code}`);
    }
    return stdout
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean)
      .map((line) => {
        const [name, ...rest] = line.split(/\s+/);
        return { name, cached: rest.join(" ") === "cached" };
      });
  }
}

export const listen = (options?: ListenOptions) => new Yappy(options).listen(options);
export const stream = (options?: StreamOptions) => new Yappy(options).stream(options);
export const transcribeFile = (filePath: string, options?: YappyOptions) =>
  new Yappy(options).transcribeFile(filePath, options);

function runCapture(
  bin: string,
  args: string[],
  env: NodeJS.ProcessEnv,
): Promise<{ stdout: string; stderr: string; code: number | null }> {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, { env, stdio: ["ignore", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (d: string) => {
      stdout += d;
    });
    child.stderr.on("data", (d: string) => {
      stderr = appendBounded(stderr, d);
    });
    child.once("error", reject);
    child.once("close", (code) => resolve({ stdout, stderr, code }));
  });
}
