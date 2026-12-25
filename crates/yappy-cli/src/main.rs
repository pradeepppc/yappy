use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand, ValueEnum};
use yappy_core::audio::{load_wav_16k, CaptureEvent, MicCapture};
use yappy_core::models::{
    cache_dir, ensure_moonshine_model, ensure_silero_vad, is_model_cached,
};
use yappy_core::moonshine::MoonshineTranscriber;
use yappy_core::vad::{EndpointConfig, EndpointDetector, SileroVad};
use yappy_core::{Error, ModelKind, Result, TranscriptSegment, Transcriber, TARGET_SAMPLE_RATE};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliModel {
    Tiny,
    Base,
}

impl From<CliModel> for ModelKind {
    fn from(m: CliModel) -> Self {
        match m {
            CliModel::Tiny => ModelKind::Tiny,
            CliModel::Base => ModelKind::Base,
        }
    }
}

fn parse_vad_threshold(s: &str) -> std::result::Result<f32, String> {
    let v: f32 = s
        .parse()
        .map_err(|_| format!("invalid float '{s}' for --vad-threshold"))?;
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(format!(
            "--vad-threshold must be between 0.0 and 1.0 (got {s})"
        ));
    }
    Ok(v)
}

fn parse_positive_usize(s: &str) -> std::result::Result<usize, String> {
    let v: usize = s
        .parse()
        .map_err(|_| format!("invalid integer '{s}'"))?;
    if v == 0 {
        return Err("must be at least 1".into());
    }
    Ok(v)
}

#[derive(Debug, Parser)]
#[command(
    name = "yappy",
    version,
    about = "Offline, CPU-only English speech-to-text for the terminal"
)]
struct Cli {
    /// Emit one line/object per utterance until Ctrl+C
    #[arg(long)]
    stream: bool,

    /// Record until Enter is pressed instead of auto-stopping on silence
    #[arg(long, conflicts_with = "stream")]
    manual: bool,

    /// Maximum recording duration (seconds) in --manual mode to bound memory
    #[arg(long, default_value_t = 300, value_parser = parse_positive_usize)]
    max_seconds: usize,

    /// Emit JSONL objects with timestamps and inference timing
    #[arg(long, global = true)]
    json: bool,

    /// Model size to use
    #[arg(long, value_enum, default_value_t = CliModel::Tiny, env = "YAPPY_MODEL", global = true)]
    model: CliModel,

    /// Never download models; fail if required files are not cached
    #[arg(long, global = true)]
    offline: bool,

    /// Exit with code 1 if no speech is transcribed
    #[arg(long, global = true)]
    fail_empty: bool,

    /// Trailing silence (ms) before ending an utterance in VAD mode
    #[arg(long, default_value_t = 700)]
    silence_ms: u64,

    /// Silero VAD speech probability threshold (0.0 - 1.0)
    #[arg(long, default_value_t = 0.5, value_parser = parse_vad_threshold)]
    vad_threshold: f32,

    /// CPU threads for ONNX Runtime (defaults to min(4, available cores))
    #[arg(long, value_parser = parse_positive_usize, global = true)]
    threads: Option<usize>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Transcribe a local WAV audio file
    File {
        /// Path to a WAV file (any sample rate or channel count)
        path: PathBuf,
    },
    /// Inspect or pre-download cached models
    Models {
        #[command(subcommand)]
        action: ModelAction,
    },
}

#[derive(Debug, Subcommand)]
enum ModelAction {
    /// List available models and whether they are cached locally
    List,
    /// Download a model and Silero VAD into the local cache
    Download {
        /// Model to download
        #[arg(value_enum, default_value_t = CliModel::Tiny)]
        model: CliModel,
    },
    /// Print the active model cache directory
    Path,
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    let interrupted = Arc::new(AtomicBool::new(false));
    {
        let flag = Arc::clone(&interrupted);
        let _ = ctrlc::set_handler(move || {
            flag.store(true, Ordering::SeqCst);
        });
    }

    match run(cli, interrupted.clone()) {
        Ok(()) => {
            if interrupted.load(Ordering::SeqCst) {
                ExitCode::from(130)
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(err) => {
            if interrupted.load(Ordering::SeqCst) {
                return ExitCode::from(130);
            }
            eprintln!("yappy: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli, interrupted: Arc<AtomicBool>) -> Result<()> {
    let threads = cli.threads.unwrap_or_else(default_threads);

    match &cli.command {
        Some(Commands::Models { action }) => {
            return run_models_command(action, cli.offline);
        }
        Some(Commands::File { path }) => {
            let kind: ModelKind = cli.model.into();
            let paths = ensure_moonshine_model(kind, cli.offline)?;
            let mut transcriber = MoonshineTranscriber::load(kind, &paths, threads)?;

            let samples = load_wav_16k(path)?;
            let duration_ms = ((samples.len() as u64) * 1000) / TARGET_SAMPLE_RATE as u64;

            let start = Instant::now();
            let text = transcriber.transcribe(&samples)?;
            let inference_ms = start.elapsed().as_millis() as u64;

            if text.is_empty() {
                if cli.fail_empty {
                    return Err(Error::Audio("no speech detected".into()));
                }
                return Ok(());
            }

            let seg = TranscriptSegment {
                text,
                start_ms: 0,
                end_ms: duration_ms,
                model: transcriber.model_name().to_string(),
                inference_ms,
            };
            emit_segment(&seg, cli.json)?;
            return Ok(());
        }
        None => {}
    }

    let kind: ModelKind = cli.model.into();
    let model_paths = ensure_moonshine_model(kind, cli.offline)?;
    let mut transcriber = MoonshineTranscriber::load(kind, &model_paths, threads)?;

    if cli.manual {
        return run_manual_capture(&cli, &mut transcriber, interrupted);
    }

    let vad_path = ensure_silero_vad(cli.offline)?;
    let vad = SileroVad::from_file(&vad_path)?;
    let ep_config = EndpointConfig {
        threshold: cli.vad_threshold,
        silence_ms: cli.silence_ms,
        ..EndpointConfig::default()
    };
    let mut detector = EndpointDetector::new(vad, ep_config);

    let mut mic = MicCapture::start()?;
    if cli.stream {
        eprintln!("yappy: listening (Ctrl+C to stop)...");
    } else {
        eprintln!("yappy: listening...");
    }

    let mut emitted_any = false;
    while !interrupted.load(Ordering::SeqCst) {
        match mic.recv_timeout(Duration::from_millis(50)) {
            CaptureEvent::Chunk(chunk) => {
                let segments = detector.push_samples(&chunk)?;
                for seg in segments {
                    if interrupted.load(Ordering::SeqCst) {
                        return Ok(());
                    }
                    let start = Instant::now();
                    let text = transcriber.transcribe(&seg.samples)?;
                    let inference_ms = start.elapsed().as_millis() as u64;

                    if !text.is_empty() {
                        let out = TranscriptSegment {
                            text,
                            start_ms: seg.start_ms,
                            end_ms: seg.end_ms,
                            model: transcriber.model_name().to_string(),
                            inference_ms,
                        };
                        emit_segment(&out, cli.json)?;
                        emitted_any = true;
                        if !cli.stream {
                            return Ok(());
                        }
                    }
                }
            }
            CaptureEvent::Timeout => continue,
            CaptureEvent::Closed => break,
        }
    }

    if !interrupted.load(Ordering::SeqCst) {
        if let Some(seg) = detector.flush() {
            let start = Instant::now();
            let text = transcriber.transcribe(&seg.samples)?;
            let inference_ms = start.elapsed().as_millis() as u64;
            if !text.is_empty() {
                let out = TranscriptSegment {
                    text,
                    start_ms: seg.start_ms,
                    end_ms: seg.end_ms,
                    model: transcriber.model_name().to_string(),
                    inference_ms,
                };
                emit_segment(&out, cli.json)?;
                emitted_any = true;
            }
        }
    }

    if !emitted_any && cli.fail_empty && !interrupted.load(Ordering::SeqCst) {
        return Err(Error::Audio("no speech detected".into()));
    }

    Ok(())
}

fn run_manual_capture(
    cli: &Cli,
    transcriber: &mut dyn Transcriber,
    interrupted: Arc<AtomicBool>,
) -> Result<()> {
    if !io::stdin().is_terminal() {
        return Err(Error::Audio(
            "--manual requires an interactive terminal on stdin (use default VAD mode when stdin is redirected)".into(),
        ));
    }

    let mut mic = MicCapture::start()?;
    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop_flag = Arc::clone(&stop);
        std::thread::spawn(move || {
            let mut line = String::new();
            let _ = io::stdin().read_line(&mut line);
            stop_flag.store(true, Ordering::SeqCst);
        });
    }

    eprintln!("yappy: recording (press Enter to stop)...");
    let max_samples = cli
        .max_seconds
        .saturating_mul(TARGET_SAMPLE_RATE as usize);
    let mut samples: Vec<f32> = Vec::new();

    while !stop.load(Ordering::SeqCst) && !interrupted.load(Ordering::SeqCst) {
        match mic.recv_timeout(Duration::from_millis(50)) {
            CaptureEvent::Chunk(chunk) => {
                let remaining = max_samples.saturating_sub(samples.len());
                if remaining == 0 {
                    eprintln!("yappy: reached --max-seconds limit ({}s), stopping", cli.max_seconds);
                    break;
                }
                let take = chunk.len().min(remaining);
                samples.extend_from_slice(&chunk[..take]);
            }
            CaptureEvent::Timeout => continue,
            CaptureEvent::Closed => break,
        }
    }

    if interrupted.load(Ordering::SeqCst) {
        return Ok(());
    }

    let duration_ms = ((samples.len() as u64) * 1000) / TARGET_SAMPLE_RATE as u64;
    let start = Instant::now();
    let text = transcriber.transcribe(&samples)?;
    let inference_ms = start.elapsed().as_millis() as u64;

    if text.is_empty() {
        if cli.fail_empty {
            return Err(Error::Audio("no speech detected".into()));
        }
        return Ok(());
    }

    let seg = TranscriptSegment {
        text,
        start_ms: 0,
        end_ms: duration_ms,
        model: transcriber.model_name().to_string(),
        inference_ms,
    };
    emit_segment(&seg, cli.json)?;
    Ok(())
}

fn run_models_command(action: &ModelAction, offline: bool) -> Result<()> {
    match action {
        ModelAction::List => {
            for kind in [ModelKind::Tiny, ModelKind::Base] {
                let status = if is_model_cached(kind) {
                    "cached"
                } else {
                    "not downloaded"
                };
                println!("{:<16} {}", kind.display_name(), status);
            }
            Ok(())
        }
        ModelAction::Download { model } => {
            if offline {
                return Err(Error::Model(
                    "cannot download models while --offline is set".into(),
                ));
            }
            let kind: ModelKind = (*model).into();
            let paths = ensure_moonshine_model(kind, false)?;
            let vad = ensure_silero_vad(false)?;
            let model_dir = paths.encoder.parent().unwrap_or(paths.encoder.as_path());
            eprintln!("yappy: cached {} at {}", kind.display_name(), model_dir.display());
            eprintln!("yappy: cached silero-vad at {}", vad.display());
            Ok(())
        }
        ModelAction::Path => {
            println!("{}", cache_dir()?.display());
            Ok(())
        }
    }
}

fn format_segment(seg: &TranscriptSegment, as_json: bool) -> Result<Option<String>> {
    if as_json {
        let line = serde_json::to_string(seg)
            .map_err(|e| Error::Inference(format!("JSON serialize failed: {e}")))?;
        Ok(Some(line))
    } else if !seg.text.is_empty() {
        Ok(Some(seg.text.clone()))
    } else {
        Ok(None)
    }
}

fn emit_segment(seg: &TranscriptSegment, as_json: bool) -> Result<()> {
    if let Some(line) = format_segment(seg, as_json)? {
        let mut stdout = io::stdout().lock();
        writeln!(stdout, "{line}")?;
        stdout.flush()?;
    }
    Ok(())
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(4))
        .unwrap_or(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_subcommand_with_global_json_flag() {
        let cli = Cli::try_parse_from(["yappy", "file", "sample.wav", "--json", "--model", "base"])
            .expect("should parse global flags after subcommand");
        assert!(cli.json);
        assert_eq!(cli.model, CliModel::Base);
        assert!(matches!(cli.command, Some(Commands::File { .. })));
    }

    #[test]
    fn cli_rejects_invalid_model_and_threshold_and_conflicting_flags() {
        assert!(Cli::try_parse_from(["yappy", "--model", "huge"]).is_err());
        assert!(Cli::try_parse_from(["yappy", "--vad-threshold", "1.5"]).is_err());
        assert!(Cli::try_parse_from(["yappy", "--vad-threshold", "NaN"]).is_err());
        assert!(Cli::try_parse_from(["yappy", "--threads", "0"]).is_err());
        assert!(Cli::try_parse_from(["yappy", "--manual", "--stream"]).is_err());
    }

    #[test]
    fn format_segment_outputs_plain_or_json() {
        let seg = TranscriptSegment {
            text: "hello world".into(),
            start_ms: 100,
            end_ms: 1200,
            model: "moonshine-tiny".into(),
            inference_ms: 95,
        };
        assert_eq!(
            format_segment(&seg, false).unwrap(),
            Some("hello world".into())
        );
        let json = format_segment(&seg, true).unwrap().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["text"], "hello world");
        assert_eq!(parsed["start_ms"], 100);
        assert_eq!(parsed["inference_ms"], 95);
    }
}
