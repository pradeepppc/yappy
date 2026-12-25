import { BrowserMic, rmsEnergy, TARGET_SAMPLE_RATE } from "./audio.js";
import type {
  FinalEvent,
  LoadProgress,
  ModelKind,
  PartialEvent,
  StreamEvent,
  TranscriptSegment,
  YappyWebOptions,
} from "./types.js";

export type {
  FinalEvent,
  LoadProgress,
  ModelKind,
  PartialEvent,
  StreamEvent,
  TranscriptSegment,
  YappyWebOptions,
} from "./types.js";
export { rmsEnergy, StreamingResampler, TARGET_SAMPLE_RATE } from "./audio.js";

type ListenerMap = {
  partial: Set<(ev: PartialEvent) => void>;
  final: Set<(ev: FinalEvent) => void>;
  event: Set<(ev: StreamEvent) => void>;
  progress: Set<(p: LoadProgress) => void>;
  error: Set<(err: Error) => void>;
};

const MAX_UTTERANCE_SAMPLES = TARGET_SAMPLE_RATE * 12;
const MIN_SPEECH_SAMPLES = Math.round(TARGET_SAMPLE_RATE * 0.16); // 160 ms
const PRE_ROLL_MAX_SAMPLES = Math.round(TARGET_SAMPLE_RATE * 0.256); // 256 ms

/**
 * 100% client-side offline English speech-to-text for web apps.
 * Runs Moonshine ONNX inside a Web Worker (CPU WASM) with browser caching.
 */
export class YappyWeb {
  private readonly model: ModelKind;
  private readonly live: boolean;
  private readonly partialMs: number;
  private readonly silenceMs: number;
  private readonly energyThreshold: number;
  private readonly workerUrl?: string | URL;

  private worker: Worker | null = null;
  private initialized = false;
  private initPromise: Promise<void> | null = null;
  private destroyed = false;
  private startSeq = 0;
  private mic: BrowserMic | null = null;
  private nextId = 1;
  private pending = new Map<
    number,
    { resolve: (v: Record<string, unknown>) => void; reject: (e: Error) => void }
  >();

  private listeners: ListenerMap = {
    partial: new Set(),
    final: new Set(),
    event: new Set(),
    progress: new Set(),
    error: new Set(),
  };

  private utteranceId = 0;
  private inSpeech = false;
  private preRollChunks: Float32Array[] = [];
  private preRollSamples = 0;
  private activeChunks: Float32Array[] = [];
  private activeSamples = 0;
  private voicedSamples = 0;
  private silenceSamples = 0;
  private totalSamples = 0;
  private utteranceStartMs = 0;
  private lastPartialAt = 0;
  private lastPartialText = "";
  private partialInFlight = false;
  private inFlightFinals = new Set<Promise<void>>();

  constructor(options: YappyWebOptions = {}) {
    this.model = options.model ?? "tiny";
    this.live = options.live ?? true;
    this.partialMs = options.partialMs ?? 450;
    this.silenceMs = options.silenceMs ?? 700;
    this.energyThreshold = options.energyThreshold ?? 0.015;
    this.workerUrl = options.workerUrl;
  }

  on<K extends keyof ListenerMap>(
    event: K,
    handler: ListenerMap[K] extends Set<infer H> ? H : never,
  ): () => void {
    (this.listeners[event] as Set<unknown>).add(handler);
    return () => {
      (this.listeners[event] as Set<unknown>).delete(handler);
    };
  }

  /** Load the Moonshine ONNX model inside the Web Worker (cached by the browser). */
  async init(onProgress?: (p: LoadProgress) => void): Promise<void> {
    if (this.initialized && this.worker) {
      return;
    }
    this.destroyed = false;
    const unsubProgress = onProgress ? this.on("progress", onProgress) : undefined;

    try {
      if (this.initPromise) {
        await this.initPromise;
        return;
      }

      this.initPromise = (async () => {
        if (!this.worker) {
          const url = this.workerUrl ?? new URL("./worker.js", import.meta.url);
          this.worker = new Worker(url, { type: "module" });
          this.worker.onmessage = (ev: MessageEvent<Record<string, unknown>>) => {
            const msg = ev.data;
            if (msg.type === "progress") {
              const progress: LoadProgress = {
                status: String(msg.status ?? "loading"),
                file: typeof msg.file === "string" ? msg.file : undefined,
                progress: typeof msg.progress === "number" ? msg.progress : undefined,
              };
              this.listeners.progress.forEach((fn) => fn(progress));
              return;
            }
            const id = Number(msg.id);
            const entry = this.pending.get(id);
            if (!entry) return;
            this.pending.delete(id);
            if (msg.type === "error") {
              entry.reject(new Error(String(msg.message ?? "worker error")));
            } else {
              entry.resolve(msg);
            }
          };
          this.worker.onerror = (ev) => {
            const err = new Error(ev.message || "yappy worker crashed");
            this.initialized = false;
            this.initPromise = null;
            this.worker?.terminate();
            this.worker = null;
            this.rejectAllPending(err);
            if (!this.destroyed) {
              this.listeners.error.forEach((fn) => fn(err));
            }
          };
        }

        await this.callWorker({ type: "init", model: this.model });
        this.initialized = true;
      })();

      try {
        await this.initPromise;
      } catch (err) {
        this.initPromise = null;
        throw err;
      }
    } finally {
      unsubProgress?.();
    }
  }

  /** Start listening from the user's microphone and emitting partial/final events. */
  async start(): Promise<void> {
    const mySeq = ++this.startSeq;
    if (!this.initialized || !this.worker) {
      await this.init();
    }
    if (mySeq !== this.startSeq || this.destroyed) {
      return;
    }
    if (this.mic) {
      await this.mic.stop();
      this.mic = null;
    }
    this.totalSamples = 0;
    this.resetBuffer();
    const mic = new BrowserMic();
    await mic.start((chunk) => this.handleAudioChunk(chunk));
    if (mySeq !== this.startSeq || this.destroyed) {
      await mic.stop();
      return;
    }
    this.mic = mic;
  }

  /** Stop microphone capture and wait for any in-flight utterance finalizations. */
  async stop(): Promise<void> {
    this.startSeq++;
    if (this.mic) {
      await this.mic.stop();
      this.mic = null;
    }
    if (this.inSpeech && this.voicedSamples >= MIN_SPEECH_SAMPLES) {
      await this.finalizeUtterance();
    } else {
      this.resetBuffer();
    }
    if (this.inFlightFinals.size > 0) {
      await Promise.allSettled([...this.inFlightFinals]);
    }
  }

  /** One-shot offline transcription of a 16 kHz mono Float32 PCM buffer. */
  async transcribe(samples16k: Float32Array): Promise<TranscriptSegment> {
    if (!this.initialized || !this.worker) {
      await this.init();
    }
    const copy = new Float32Array(samples16k);
    const res = await this.callWorker({ type: "transcribe", samples: copy }, [copy.buffer]);
    return {
      text: String(res.text ?? ""),
      start_ms: 0,
      end_ms: Math.round((samples16k.length * 1000) / TARGET_SAMPLE_RATE),
      model: String(res.model ?? `moonshine-${this.model}`),
      inference_ms: Number(res.inference_ms ?? 0),
    };
  }

  /** Release microphone and terminate the Web Worker cleanly. */
  async destroy(): Promise<void> {
    this.destroyed = true;
    await this.stop();
    this.worker?.terminate();
    this.worker = null;
    this.initialized = false;
    this.initPromise = null;
    this.rejectAllPending(new Error("YappyWeb destroyed"));
  }

  private handleAudioChunk(chunk: Float32Array): void {
    const energy = rmsEnergy(chunk);
    const isSpeech = energy >= this.energyThreshold;
    const chunkStartMs = Math.round((this.totalSamples * 1000) / TARGET_SAMPLE_RATE);
    this.totalSamples += chunk.length;

    const silenceLimitSamples = Math.round((this.silenceMs * TARGET_SAMPLE_RATE) / 1000);

    if (!this.inSpeech) {
      if (isSpeech) {
        this.utteranceId += 1;
        this.inSpeech = true;
        const preRollMs = Math.round((this.preRollSamples * 1000) / TARGET_SAMPLE_RATE);
        this.utteranceStartMs = Math.max(0, chunkStartMs - preRollMs);
        this.activeChunks = [...this.preRollChunks, chunk];
        this.activeSamples = this.preRollSamples + chunk.length;
        this.preRollChunks = [];
        this.preRollSamples = 0;
        this.voicedSamples = chunk.length;
        this.silenceSamples = 0;
        this.lastPartialAt = performance.now();
        this.lastPartialText = "";
      } else {
        this.preRollChunks.push(chunk);
        this.preRollSamples += chunk.length;
        while (this.preRollSamples > PRE_ROLL_MAX_SAMPLES && this.preRollChunks.length > 1) {
          const dropped = this.preRollChunks.shift()!;
          this.preRollSamples -= dropped.length;
        }
      }
      return;
    }

    this.activeChunks.push(chunk);
    this.activeSamples += chunk.length;

    if (isSpeech) {
      this.voicedSamples += chunk.length;
      this.silenceSamples = 0;
    } else {
      this.silenceSamples += chunk.length;
    }

    if (this.silenceSamples >= silenceLimitSamples || this.activeSamples >= MAX_UTTERANCE_SAMPLES) {
      if (this.voicedSamples >= MIN_SPEECH_SAMPLES) {
        void this.finalizeUtterance();
      } else {
        this.resetBuffer();
      }
      return;
    }

    if (
      this.live &&
      !this.partialInFlight &&
      this.voicedSamples >= MIN_SPEECH_SAMPLES &&
      this.activeSamples >= TARGET_SAMPLE_RATE / 3 &&
      performance.now() - this.lastPartialAt >= this.partialMs
    ) {
      void this.emitPartial();
    }
  }

  private async emitPartial(): Promise<void> {
    this.partialInFlight = true;
    this.lastPartialAt = performance.now();
    const capturedId = this.utteranceId;
    const startMs = this.utteranceStartMs;
    const endMs = Math.round((this.totalSamples * 1000) / TARGET_SAMPLE_RATE);
    const merged = concatFloat32(this.activeChunks, this.activeSamples);
    try {
      const res = await this.callWorker({ type: "transcribe", samples: merged }, [merged.buffer]);
      const text = String(res.text ?? "");
      if (
        text &&
        text !== this.lastPartialText &&
        this.inSpeech &&
        capturedId === this.utteranceId
      ) {
        this.lastPartialText = text;
        const ev: PartialEvent = {
          type: "partial",
          text,
          start_ms: startMs,
          end_ms: endMs,
          model: String(res.model ?? `moonshine-${this.model}`),
        };
        this.listeners.partial.forEach((fn) => fn(ev));
        this.listeners.event.forEach((fn) => fn(ev));
      }
    } catch (err) {
      if (!this.destroyed) {
        const error = err instanceof Error ? err : new Error(String(err));
        this.listeners.error.forEach((fn) => fn(error));
      }
    } finally {
      this.partialInFlight = false;
    }
  }

  private finalizeUtterance(): Promise<void> {
    const startMs = this.utteranceStartMs;
    const endMs = Math.round((this.totalSamples * 1000) / TARGET_SAMPLE_RATE);
    const merged = concatFloat32(this.activeChunks, this.activeSamples);
    this.resetBuffer();

    const task = (async () => {
      try {
        const res = await this.callWorker({ type: "transcribe", samples: merged }, [merged.buffer]);
        const text = String(res.text ?? "");
        if (!text) return;
        const ev: FinalEvent = {
          type: "final",
          text,
          start_ms: startMs,
          end_ms: endMs,
          model: String(res.model ?? `moonshine-${this.model}`),
          inference_ms: Number(res.inference_ms ?? 0),
        };
        this.listeners.final.forEach((fn) => fn(ev));
        this.listeners.event.forEach((fn) => fn(ev));
      } catch (err) {
        const error = err instanceof Error ? err : new Error(String(err));
        this.listeners.error.forEach((fn) => fn(error));
      }
    })();

    this.inFlightFinals.add(task);
    void task.finally(() => this.inFlightFinals.delete(task));
    return task;
  }

  private resetBuffer(): void {
    this.inSpeech = false;
    this.preRollChunks = [];
    this.preRollSamples = 0;
    this.activeChunks = [];
    this.activeSamples = 0;
    this.voicedSamples = 0;
    this.silenceSamples = 0;
    this.lastPartialText = "";
  }

  private rejectAllPending(err: Error): void {
    this.pending.forEach(({ reject }) => reject(err));
    this.pending.clear();
  }

  private callWorker(
    payload: Record<string, unknown>,
    transfer: Transferable[] = [],
  ): Promise<Record<string, unknown>> {
    if (!this.worker) {
      return Promise.reject(new Error("Worker not initialized"));
    }
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker!.postMessage({ ...payload, id }, transfer);
    });
  }
}

function concatFloat32(chunks: Float32Array[], totalLength: number): Float32Array {
  const out = new Float32Array(totalLength);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}
