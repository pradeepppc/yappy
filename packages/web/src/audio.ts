export const TARGET_SAMPLE_RATE = 16_000;

/** Compute RMS amplitude of a PCM slice. */
export function rmsEnergy(samples: Float32Array): number {
  if (samples.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    sum += samples[i] * samples[i];
  }
  return Math.sqrt(sum / samples.length);
}

/**
 * Stateful linear resampler preserving fractional phase across chunks.
 * Used only as a fallback when the browser refuses a 16 kHz AudioContext.
 */
export class StreamingResampler {
  private readonly ratio: number;
  private phase = 0;
  private prevSample: number | null = null;

  constructor(fromRate: number, toRate: number) {
    this.ratio = fromRate > 0 && toRate > 0 ? fromRate / toRate : 1;
  }

  process(input: Float32Array): Float32Array {
    if (input.length === 0) return new Float32Array(0);
    if (Math.abs(this.ratio - 1) < 1e-9) {
      this.prevSample = input[input.length - 1];
      return input;
    }

    const estimated = Math.ceil(input.length / this.ratio) + 2;
    const out = new Float32Array(estimated);
    let written = 0;
    let pos = this.phase;
    const len = input.length;

    while (pos < len) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = idx < 0 ? (this.prevSample ?? input[0]) : input[idx];
      const s1Idx = idx + 1;
      if (s1Idx >= len) break;
      out[written++] = s0 + (input[s1Idx] - s0) * frac;
      pos += this.ratio;
    }

    this.phase = pos - len;
    this.prevSample = input[len - 1];
    return out.subarray(0, written);
  }
}

// Buffers 1024 samples (~64 ms at 16 kHz) inside the AudioWorklet before posting,
// cutting main-thread message overhead by 8x and transferring buffers zero-copy.
const WORKLET_CODE = `
class YappyMicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(1024);
    this.offset = 0;
  }
  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const ch = input[0];
    let i = 0;
    while (i < ch.length) {
      const take = Math.min(ch.length - i, this.buf.length - this.offset);
      this.buf.set(ch.subarray(i, i + take), this.offset);
      this.offset += take;
      i += take;
      if (this.offset === this.buf.length) {
        const out = this.buf;
        this.port.postMessage(out, [out.buffer]);
        this.buf = new Float32Array(1024);
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor("yappy-mic-processor", YappyMicProcessor);
`;

/**
 * Browser microphone capture that emits 16 kHz mono Float32 chunks via AudioWorklet.
 */
export class BrowserMic {
  private stream: MediaStream | null = null;
  private ctx: AudioContext | null = null;
  private worklet: AudioWorkletNode | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private sinkGain: GainNode | null = null;

  async start(onChunk: (samples16k: Float32Array) => void): Promise<void> {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone capture requires HTTPS and navigator.mediaDevices.getUserMedia");
    }

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      // Prefer a native 16 kHz AudioContext so the browser's high-quality resampler handles
      // hardware rates (44.1/48 kHz); fall back to StreamingResampler if unsupported.
      try {
        this.ctx = new AudioContext({ sampleRate: TARGET_SAMPLE_RATE });
      } catch {
        this.ctx = new AudioContext();
      }
      if (this.ctx.state === "suspended") {
        await this.ctx.resume();
      }
      const resampler = new StreamingResampler(this.ctx.sampleRate, TARGET_SAMPLE_RATE);

      const blob = new Blob([WORKLET_CODE], { type: "application/javascript" });
      const url = URL.createObjectURL(blob);
      try {
        await this.ctx.audioWorklet.addModule(url);
      } finally {
        URL.revokeObjectURL(url);
      }

      this.source = this.ctx.createMediaStreamSource(this.stream);
      this.worklet = new AudioWorkletNode(this.ctx, "yappy-mic-processor");
      this.worklet.port.onmessage = (event: MessageEvent<Float32Array>) => {
        const resampled = resampler.process(event.data);
        if (resampled.length > 0) {
          onChunk(resampled);
        }
      };

      // Route through a muted GainNode into destination so Safari/Chromium
      // continuously pull the AudioWorklet graph without echoing mic audio.
      this.sinkGain = this.ctx.createGain();
      this.sinkGain.gain.value = 0;
      this.source.connect(this.worklet);
      this.worklet.connect(this.sinkGain);
      this.sinkGain.connect(this.ctx.destination);
    } catch (err) {
      await this.stop();
      throw err;
    }
  }

  async stop(): Promise<void> {
    if (this.worklet) {
      this.worklet.port.onmessage = null;
      this.worklet.disconnect();
    }
    this.sinkGain?.disconnect();
    this.source?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.ctx) {
      try {
        await this.ctx.close();
      } catch {
        // Ignore already-closed AudioContext errors.
      }
    }
    this.worklet = null;
    this.sinkGain = null;
    this.source = null;
    this.stream = null;
    this.ctx = null;
  }
}
