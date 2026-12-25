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

export interface LoadProgress {
  status: string;
  file?: string;
  progress?: number;
}

export interface YappyWebOptions {
  /** Moonshine model size ("tiny" ~26 MB or "base" ~57 MB). Default: "tiny". */
  model?: ModelKind;
  /** Emit live partial events while speaking (default: true). */
  live?: boolean;
  /** Interval (ms) between live partial transcriptions (default: 450). */
  partialMs?: number;
  /** Trailing silence (ms) required to finalize an utterance (default: 700). */
  silenceMs?: number;
  /** RMS energy threshold for browser speech detection (default: 0.015). */
  energyThreshold?: number;
  /** Optional custom Web Worker URL (useful for custom bundler setups). */
  workerUrl?: string | URL;
}
