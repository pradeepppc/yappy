pub mod audio;
pub mod models;
pub mod moonshine;
pub mod text;
pub mod vad;

use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Sample rate required by both Silero VAD and Moonshine.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
static ORT_INIT_LOCK: Mutex<()> = Mutex::new(());

/// Return the process-wide ONNX Runtime environment, initializing it once on first call.
pub(crate) fn ort_env() -> Result<ort::environment::Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env.clone());
    }
    let _guard = ORT_INIT_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(env) = ORT_ENV.get() {
        return Ok(env.clone());
    }
    let env = ort::init()
        .with_name("yappy")
        .build()
        .map_err(|e| Error::Inference(format!("failed initializing ONNX Runtime: {e}")))?;
    Ok(ORT_ENV.get_or_init(|| env).clone())
}

#[derive(Debug, Error)]
pub enum Error {
    #[error("audio error: {0}")]
    Audio(String),

    #[error("audio exceeds maximum allowed duration of {max_seconds}s")]
    AudioTooLong { max_seconds: usize },

    #[error("model error: {0}")]
    Model(String),

    #[error("inference error: {0}")]
    Inference(String),

    #[error("offline mode enabled and required model file is missing: {0}")]
    OfflineMissingModel(String),

    #[error("checksum mismatch for {file}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        file: String,
        expected: String,
        actual: String,
    },

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Supported Moonshine English models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelKind {
    Tiny,
    Base,
}

impl ModelKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelKind::Tiny => "tiny",
            ModelKind::Base => "base",
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            ModelKind::Tiny => "moonshine-tiny",
            ModelKind::Base => "moonshine-base",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tiny" | "moonshine-tiny" => Ok(ModelKind::Tiny),
            "base" | "moonshine-base" => Ok(ModelKind::Base),
            other => Err(Error::Model(format!(
                "unknown model '{other}' (expected 'tiny' or 'base')"
            ))),
        }
    }
}

impl std::fmt::Display for ModelKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A single transcribed utterance or audio segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub text: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub model: String,
    pub inference_ms: u64,
}

/// Streaming event emitted in `--live --json` mode (and consumed by SDKs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum StreamEvent {
    Partial {
        text: String,
        start_ms: u64,
        end_ms: u64,
        model: String,
    },
    Final(TranscriptSegment),
}

/// Format a millisecond timestamp as an SRT cue timestamp (`HH:MM:SS,mmm`).
pub fn format_srt_timestamp(ms: u64) -> String {
    let hours = ms / 3_600_000;
    let minutes = (ms % 3_600_000) / 60_000;
    let seconds = (ms % 60_000) / 1_000;
    let millis = ms % 1_000;
    format!("{hours:02}:{minutes:02}:{seconds:02},{millis:03}")
}

/// Format a single 1-indexed SRT cue block.
pub fn format_srt_cue(index: usize, seg: &TranscriptSegment) -> String {
    let end_ms = seg.end_ms.max(seg.start_ms.saturating_add(1));
    format!(
        "{index}\n{} --> {}\n{}\n\n",
        format_srt_timestamp(seg.start_ms),
        format_srt_timestamp(end_ms),
        seg.text.trim()
    )
}

/// Format a slice of transcript segments as a standard SubRip (`.srt`) document.
pub fn format_srt(segments: &[TranscriptSegment]) -> String {
    let mut out = String::new();
    let mut idx = 1usize;
    for seg in segments {
        if seg.text.trim().is_empty() {
            continue;
        }
        out.push_str(&format_srt_cue(idx, seg));
        idx += 1;
    }
    out
}

/// Core speech-to-text backend abstraction.
///
/// Keeping inference behind a trait lets us swap or add CPU backends
/// (e.g. whisper.cpp or Parakeet) without touching the CLI or audio layer.
pub trait Transcriber {
    /// Human-readable model identifier included in JSON output.
    fn model_name(&self) -> &str;

    /// Transcribe a mono 16 kHz `f32` PCM slice in `[-1.0, 1.0]`.
    fn transcribe(&mut self, samples_16k: &[f32]) -> Result<String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srt_timestamp_and_formatting_match_subrip_spec() {
        assert_eq!(format_srt_timestamp(0), "00:00:00,000");
        assert_eq!(format_srt_timestamp(3_789), "00:00:03,789");
        assert_eq!(format_srt_timestamp(3_661_005), "01:01:01,005");

        let segs = vec![
            TranscriptSegment {
                text: "Hello world.".into(),
                start_ms: 0,
                end_ms: 1_500,
                model: "moonshine-tiny".into(),
                inference_ms: 100,
            },
            TranscriptSegment {
                text: "   ".into(),
                start_ms: 1_500,
                end_ms: 2_000,
                model: "moonshine-tiny".into(),
                inference_ms: 10,
            },
            TranscriptSegment {
                text: "Second line.".into(),
                start_ms: 2_100,
                end_ms: 4_250,
                model: "moonshine-tiny".into(),
                inference_ms: 110,
            },
        ];

        let srt = format_srt(&segs);
        assert_eq!(
            srt,
            "1\n00:00:00,000 --> 00:00:01,500\nHello world.\n\n2\n00:00:02,100 --> 00:00:04,250\nSecond line.\n\n"
        );
    }
}
