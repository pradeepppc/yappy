export type ModelKind = "tiny" | "base";

export interface TranscriptSegment {
  text: string;
  start_ms: number;
  end_ms: number;
  model: string;
  inference_ms: number;
}

export interface PartialEvent {
  type: "partial";
  text: string;
  start_ms: number;
  end_ms: number;
  model: string;
}

export interface FinalEvent extends TranscriptSegment {
  type: "final";
}

export type StreamEvent = PartialEvent | FinalEvent;

export interface YappyOptions {
  /** Path to the `yappy` binary. Defaults to `YAPPY_BIN`, bundled binary, or `yappy` on PATH. */
  binaryPath?: string;
  /** Default Moonshine model size ("tiny" or "base"). */
  model?: ModelKind;
  /** Fail instead of downloading missing models. */
  offline?: boolean;
  /** CPU threads for ONNX Runtime. */
  threads?: number;
  /** Override model cache directory (`YAPPY_CACHE_DIR`). */
  cacheDir?: string;
}

export interface ListenOptions extends YappyOptions {
  /** Trailing silence (ms) before ending an utterance. */
  silenceMs?: number;
  /** Silero VAD probability threshold (0.0 - 1.0). */
  vadThreshold?: number;
  /** Optional callback for live partial text while speaking. */
  onPartial?: (event: PartialEvent) => void;
  /** Interval (ms) between live partial updates when `onPartial` is set. */
  partialMs?: number;
  /** AbortSignal to cancel recording cleanly. */
  signal?: AbortSignal;
}

export interface StreamOptions extends Omit<ListenOptions, "onPartial"> {
  /** Emit live partial events while speaking (default: true). */
  live?: boolean;
}

export interface ModelInfo {
  name: string;
  cached: boolean;
}
