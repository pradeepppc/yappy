use std::collections::VecDeque;
use std::path::Path;

use ndarray::{Array, Array2, Array3, ArrayD};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::{TensorRef, Value};

use crate::{Error, Result, TARGET_SAMPLE_RATE};

/// Silero VAD v5 processes 512 new samples per frame at 16 kHz (32 ms),
/// prefixed with a 64-sample context window from the previous frame ([1, 576]).
pub const VAD_FRAME_SAMPLES: usize = 512;
pub const VAD_CONTEXT_SAMPLES: usize = 64;
pub const VAD_FRAME_MS: u64 = 32;

/// Abstraction over a frame-level voice activity detector (32 ms / 512 samples at 16 kHz).
pub trait Vad {
    /// Returns speech probability in `[0.0, 1.0]` for a 512-sample 16 kHz frame.
    fn speech_probability(&mut self, frame: &[f32]) -> Result<f32>;

    /// Reset internal recurrent state between utterances.
    fn reset(&mut self);
}

impl<V: Vad + ?Sized> Vad for &mut V {
    fn speech_probability(&mut self, frame: &[f32]) -> Result<f32> {
        (**self).speech_probability(frame)
    }

    fn reset(&mut self) {
        (**self).reset();
    }
}

/// Silero VAD v5 running on CPU via ONNX Runtime.
pub struct SileroVad {
    session: Session,
    state: Array3<f32>,
    context: [f32; VAD_CONTEXT_SAMPLES],
    state_output_name: String,
}

impl SileroVad {
    pub fn from_file(model_path: impl AsRef<Path>) -> Result<Self> {
        let path = model_path.as_ref();
        let env = crate::ort_env()?;
        let session = Session::builder(&env)
            .map_err(|e| Error::Inference(format!("failed creating ORT builder: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level1)
            .map_err(|e| Error::Inference(format!("failed setting ORT opt level: {e}")))?
            .with_memory_pattern(false)
            .map_err(|e| Error::Inference(format!("failed setting ORT memory pattern: {e}")))?
            .with_intra_threads(1)
            .map_err(|e| Error::Inference(format!("failed setting ORT threads: {e}")))?
            .commit_from_file(path)
            .map_err(|e| {
                Error::Model(format!("failed loading Silero VAD '{}': {e}", path.display()))
            })?;

        let state_output_name = session
            .outputs()
            .iter()
            .find(|o| o.name() == "stateN" || o.name() == "state")
            .map(|o| o.name().to_string())
            .ok_or_else(|| {
                Error::Model(format!(
                    "Silero VAD '{}' missing expected state output tensor ('stateN' or 'state')",
                    path.display()
                ))
            })?;

        Ok(Self {
            session,
            state: Array3::<f32>::zeros((2, 1, 128)),
            context: [0.0; VAD_CONTEXT_SAMPLES],
            state_output_name,
        })
    }
}

impl Vad for SileroVad {
    fn speech_probability(&mut self, frame: &[f32]) -> Result<f32> {
        if frame.len() != VAD_FRAME_SAMPLES {
            return Err(Error::Audio(format!(
                "VAD expects {VAD_FRAME_SAMPLES} samples, got {}",
                frame.len()
            )));
        }

        // Silero v5 expects [context (64) || frame (512)] = 576 samples at 16 kHz.
        let mut windowed = Vec::with_capacity(VAD_CONTEXT_SAMPLES + VAD_FRAME_SAMPLES);
        windowed.extend_from_slice(&self.context);
        windowed.extend_from_slice(frame);

        let input = Array2::from_shape_vec((1, VAD_CONTEXT_SAMPLES + VAD_FRAME_SAMPLES), windowed)
            .map_err(|e| Error::Inference(format!("VAD input shape error: {e}")))?;
        let sr = Array::from_elem(ndarray::IxDyn(&[]), TARGET_SAMPLE_RATE as i64);

        let state_ref = TensorRef::from_array_view(self.state.view())
            .map_err(|e| Error::Inference(format!("VAD state view error: {e}")))?;
        let inputs = ort::inputs![
            "input" => Value::from_array(input).map_err(|e| Error::Inference(e.to_string()))?,
            "state" => state_ref,
            "sr" => Value::from_array(sr).map_err(|e| Error::Inference(e.to_string()))?,
        ];

        let outputs = self
            .session
            .run(inputs)
            .map_err(|e| Error::Inference(format!("Silero VAD run failed: {e}")))?;

        let output_val = outputs
            .get("output")
            .ok_or_else(|| Error::Inference("Silero VAD output tensor 'output' missing".into()))?;
        let (_, prob_data) = output_val
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Inference(format!("failed extracting VAD probability: {e}")))?;
        let prob = prob_data
            .first()
            .copied()
            .ok_or_else(|| Error::Inference("Silero VAD returned empty probability tensor".into()))?;

        let next_state_val = outputs.get(&self.state_output_name).ok_or_else(|| {
            Error::Inference(format!(
                "Silero VAD state output '{}' missing",
                self.state_output_name
            ))
        })?;
        let next_state: ArrayD<f32> = next_state_val
            .try_extract_array::<f32>()
            .map_err(|e| Error::Inference(format!("failed extracting VAD state: {e}")))?
            .to_owned();
        self.state = next_state
            .into_shape_with_order((2, 1, 128))
            .map_err(|e| Error::Inference(format!("unexpected VAD state shape: {e}")))?;

        self.context
            .copy_from_slice(&frame[VAD_FRAME_SAMPLES - VAD_CONTEXT_SAMPLES..]);

        Ok(prob)
    }

    fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }
}

/// Configuration for speech utterance endpointing.
#[derive(Debug, Clone)]
pub struct EndpointConfig {
    /// Probability above which a 32 ms frame is treated as speech.
    pub threshold: f32,
    /// Trailing silence (in ms) required to finalize an utterance.
    pub silence_ms: u64,
    /// Pre-speech lookback (in ms) prepended so the first syllable isn't clipped.
    pub pre_roll_ms: u64,
    /// Minimum voiced duration (in ms) to avoid triggering on a single cough/click.
    pub min_speech_ms: u64,
    /// Hard cap on a single utterance length (in ms) to bound memory.
    pub max_utterance_ms: u64,
}

impl Default for EndpointConfig {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            silence_ms: 700,
            pre_roll_ms: 256,
            min_speech_ms: 160,
            max_utterance_ms: 30_000,
        }
    }
}

/// A finalized speech segment ready for transcription.
#[derive(Debug, Clone)]
pub struct SpeechSegment {
    pub samples: Vec<f32>,
    pub start_ms: u64,
    pub end_ms: u64,
}

/// Streaming state machine that turns arbitrary PCM chunks into complete speech utterances.
pub struct EndpointDetector<V: Vad> {
    vad: V,
    config: EndpointConfig,
    pending: VecDeque<f32>,
    pre_roll: VecDeque<[f32; VAD_FRAME_SAMPLES]>,
    pre_roll_frames: usize,
    active_samples: Vec<f32>,
    in_speech: bool,
    speech_frames: usize,
    silence_frames: usize,
    total_frames_seen: u64,
    utterance_start_ms: u64,
}

impl<V: Vad> EndpointDetector<V> {
    pub fn new(vad: V, config: EndpointConfig) -> Self {
        let pre_roll_frames = (config.pre_roll_ms / VAD_FRAME_MS) as usize;
        Self {
            vad,
            config,
            pending: VecDeque::with_capacity(VAD_FRAME_SAMPLES * 2),
            pre_roll: VecDeque::with_capacity(pre_roll_frames + 1),
            pre_roll_frames,
            active_samples: Vec::new(),
            in_speech: false,
            speech_frames: 0,
            silence_frames: 0,
            total_frames_seen: 0,
            utterance_start_ms: 0,
        }
    }

    /// Returns true while the detector is currently accumulating a voiced utterance.
    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    /// Borrow the samples accumulated so far for the in-progress utterance.
    /// Useful for periodic live partial transcription while the user is still speaking.
    pub fn active_samples(&self) -> &[f32] {
        &self.active_samples
    }

    /// Start timestamp (ms) of the currently active utterance.
    pub fn active_start_ms(&self) -> u64 {
        self.utterance_start_ms
    }

    /// Current stream timeline position in milliseconds.
    pub fn current_ms(&self) -> u64 {
        self.total_frames_seen * VAD_FRAME_MS
    }

    /// Feed a chunk of 16 kHz mono audio and collect any completed utterances.
    pub fn push_samples(&mut self, samples: &[f32]) -> Result<Vec<SpeechSegment>> {
        self.pending.extend(samples.iter().copied());
        let mut completed = Vec::new();
        let mut frame = [0.0f32; VAD_FRAME_SAMPLES];

        while self.pending.len() >= VAD_FRAME_SAMPLES {
            for slot in &mut frame {
                *slot = self.pending.pop_front().unwrap();
            }
            if let Some(seg) = self.process_frame(&frame)? {
                completed.push(seg);
            }
        }

        Ok(completed)
    }

    /// Flush any currently active utterance (for example, on EOF or clean shutdown).
    pub fn flush(&mut self) -> Option<SpeechSegment> {
        if !self.in_speech {
            self.pending.clear();
            return None;
        }

        // Include any trailing sub-frame samples remaining in `pending`.
        let trailing = self.pending.len();
        if trailing > 0 {
            self.active_samples.extend(self.pending.drain(..));
        }

        let min_frames = (self.config.min_speech_ms / VAD_FRAME_MS).max(1) as usize;
        let seg = if self.speech_frames >= min_frames {
            let trailing_ms = ((trailing as u64) * 1000) / TARGET_SAMPLE_RATE as u64;
            let end_ms = self.total_frames_seen * VAD_FRAME_MS + trailing_ms;
            Some(SpeechSegment {
                samples: std::mem::take(&mut self.active_samples),
                start_ms: self.utterance_start_ms,
                end_ms,
            })
        } else {
            self.active_samples.clear();
            None
        };

        self.in_speech = false;
        self.speech_frames = 0;
        self.silence_frames = 0;
        self.vad.reset();
        seg
    }

    fn process_frame(&mut self, frame: &[f32; VAD_FRAME_SAMPLES]) -> Result<Option<SpeechSegment>> {
        let prob = self.vad.speech_probability(frame)?;
        let is_speech = prob >= self.config.threshold;
        let frame_start_ms = self.total_frames_seen * VAD_FRAME_MS;
        self.total_frames_seen += 1;

        let silence_limit = (self.config.silence_ms / VAD_FRAME_MS).max(1) as usize;
        let min_frames = (self.config.min_speech_ms / VAD_FRAME_MS).max(1) as usize;
        let max_samples = self
            .config
            .max_utterance_ms
            .max(VAD_FRAME_MS)
            .saturating_mul(TARGET_SAMPLE_RATE as u64)
            / 1000;
        let max_samples = usize::try_from(max_samples).unwrap_or(usize::MAX);

        if !self.in_speech {
            if is_speech {
                self.in_speech = true;
                self.speech_frames = 1;
                self.silence_frames = 0;
                let pre_ms = (self.pre_roll.len() as u64) * VAD_FRAME_MS;
                self.utterance_start_ms = frame_start_ms.saturating_sub(pre_ms);

                for prev in self.pre_roll.drain(..) {
                    self.active_samples.extend_from_slice(&prev);
                }
                self.active_samples.extend_from_slice(frame);
            } else if self.pre_roll_frames > 0 {
                if self.pre_roll.len() == self.pre_roll_frames {
                    self.pre_roll.pop_front();
                }
                self.pre_roll.push_back(*frame);
            }
            return Ok(None);
        }

        // Currently inside a speech utterance.
        self.active_samples.extend_from_slice(frame);
        if is_speech {
            self.speech_frames += 1;
            self.silence_frames = 0;
        } else {
            self.silence_frames += 1;
        }

        let hit_silence = self.silence_frames >= silence_limit;
        let hit_max_len = self.active_samples.len() >= max_samples;

        if hit_silence || hit_max_len {
            let end_ms = self.total_frames_seen * VAD_FRAME_MS;
            let seg = if self.speech_frames >= min_frames {
                Some(SpeechSegment {
                    samples: std::mem::take(&mut self.active_samples),
                    start_ms: self.utterance_start_ms,
                    end_ms,
                })
            } else {
                self.active_samples.clear();
                None
            };

            self.in_speech = false;
            self.speech_frames = 0;
            self.silence_frames = 0;
            self.vad.reset();
            return Ok(seg);
        }

        Ok(None)
    }
}

/// Run `EndpointDetector` over an entire 16 kHz mono buffer (e.g. a decoded audio file)
/// and return all voiced utterances with accurate timestamps.
pub fn segment_audio<V: Vad>(
    samples_16k: &[f32],
    vad: V,
    config: EndpointConfig,
) -> Result<Vec<SpeechSegment>> {
    let mut detector = EndpointDetector::new(vad, config);
    let mut segments = detector.push_samples(samples_16k)?;
    if let Some(last) = detector.flush() {
        segments.push(last);
    }
    Ok(segments)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// Simple RMS-based VAD used for deterministic unit tests without ONNX weights.
    struct RmsVad {
        resets: Arc<AtomicUsize>,
    }

    impl RmsVad {
        fn new() -> (Self, Arc<AtomicUsize>) {
            let resets = Arc::new(AtomicUsize::new(0));
            (
                Self {
                    resets: Arc::clone(&resets),
                },
                resets,
            )
        }
    }

    impl Vad for RmsVad {
        fn speech_probability(&mut self, frame: &[f32]) -> Result<f32> {
            let energy = (frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32).sqrt();
            Ok(if energy > 0.1 { 0.9 } else { 0.05 })
        }
        fn reset(&mut self) {
            self.resets.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn endpoint_detector_emits_utterance_after_trailing_silence() {
        let cfg = EndpointConfig {
            threshold: 0.5,
            silence_ms: 128,   // 4 frames
            pre_roll_ms: 64,   // 2 frames
            min_speech_ms: 96, // 3 frames
            max_utterance_ms: 10_000,
        };
        let (vad, resets) = RmsVad::new();
        let mut det = EndpointDetector::new(vad, cfg);

        let silent = vec![0.0f32; VAD_FRAME_SAMPLES * 3];
        assert!(det.push_samples(&silent).unwrap().is_empty());

        let voiced = vec![0.5f32; VAD_FRAME_SAMPLES * 5];
        assert!(det.push_samples(&voiced).unwrap().is_empty());

        let tail = vec![0.0f32; VAD_FRAME_SAMPLES * 4];
        let segs = det.push_samples(&tail).unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(resets.load(Ordering::SeqCst), 1);

        let seg = &segs[0];
        assert_eq!(seg.samples.len(), VAD_FRAME_SAMPLES * 11);
        assert_eq!(seg.start_ms, 32);
        assert_eq!(seg.end_ms, 12 * VAD_FRAME_MS);
    }

    #[test]
    fn short_click_below_min_speech_is_ignored() {
        let cfg = EndpointConfig {
            threshold: 0.5,
            silence_ms: 64,
            pre_roll_ms: 32,
            min_speech_ms: 160,
            max_utterance_ms: 10_000,
        };
        let (vad, _) = RmsVad::new();
        let mut det = EndpointDetector::new(vad, cfg);

        assert!(det
            .push_samples(&vec![0.5f32; VAD_FRAME_SAMPLES * 2])
            .unwrap()
            .is_empty());
        assert!(det
            .push_samples(&vec![0.0f32; VAD_FRAME_SAMPLES * 3])
            .unwrap()
            .is_empty());
    }

    #[test]
    fn max_utterance_ms_forces_split_and_resets_vad() {
        let cfg = EndpointConfig {
            threshold: 0.5,
            silence_ms: 640,
            pre_roll_ms: 0,
            min_speech_ms: 64,
            max_utterance_ms: 160, // 5 frames
        };
        let (vad, resets) = RmsVad::new();
        let mut det = EndpointDetector::new(vad, cfg);

        let segs = det
            .push_samples(&vec![0.5f32; VAD_FRAME_SAMPLES * 10])
            .unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].samples.len(), VAD_FRAME_SAMPLES * 5);
        assert_eq!(segs[1].samples.len(), VAD_FRAME_SAMPLES * 5);
        assert_eq!(segs[0].start_ms, 0);
        assert_eq!(segs[1].start_ms, 160);
        assert_eq!(resets.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn flush_preserves_trailing_samples_and_ignores_short_or_silent() {
        let cfg = EndpointConfig {
            threshold: 0.5,
            silence_ms: 320,
            pre_roll_ms: 0,
            min_speech_ms: 96, // 3 frames
            max_utterance_ms: 10_000,
        };
        let (vad, _) = RmsVad::new();
        let mut det = EndpointDetector::new(vad, cfg);

        // Not in speech -> None
        assert!(det.flush().is_none());

        // Feed 3 voiced frames + 200 unaligned samples
        det.push_samples(&vec![0.5f32; VAD_FRAME_SAMPLES * 3 + 200])
            .unwrap();
        let seg = det.flush().expect("expected flushed utterance");
        assert_eq!(seg.samples.len(), VAD_FRAME_SAMPLES * 3 + 200);
        assert!(det.flush().is_none());
    }
}
