pub mod audio;
pub mod models;
pub mod moonshine;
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
