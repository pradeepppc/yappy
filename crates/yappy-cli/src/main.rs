mod mcp;
mod serve;

use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand, ValueEnum};
use yappy_core::audio::{load_audio_16k, CaptureEvent, MicCapture};
use yappy_core::models::{
    cache_dir, ensure_moonshine_model, ensure_silero_vad, is_model_cached,
};
use yappy_core::moonshine::MoonshineTranscriber;
use yappy_core::text::{post_process, Vocab};
use yappy_core::vad::{segment_audio, EndpointConfig, EndpointDetector, SileroVad};
use yappy_core::{
    format_srt, format_srt_cue, Error, ModelKind, Result, StreamEvent, TranscriptSegment,
    Transcriber, TARGET_SAMPLE_RATE,
};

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

    /// Show live partial words while speaking (stderr preview in text mode, partial events in --json)
    #[arg(long, conflicts_with = "manual")]
    live: bool,

    /// Interval (ms) between live partial updates when --live is enabled
    #[arg(long, default_value_t = 450, value_parser = parse_positive_usize, conflicts_with = "manual")]
    partial_ms: usize,

    /// Record until Enter is pressed instead of auto-stopping on silence
    #[arg(long, conflicts_with = "stream")]
    manual: bool,

    /// Maximum recording duration (seconds) in --manual mode to bound memory
    #[arg(long, default_value_t = 300, value_parser = parse_positive_usize)]
    max_seconds: usize,

    /// Emit JSONL objects with timestamps and inference timing
    #[arg(long, global = true, conflicts_with = "srt")]
    json: bool,

    /// Emit SubRip (.srt) subtitle cues with timestamps
    #[arg(long, global = true, conflicts_with = "json")]
    srt: bool,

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
    #[arg(long, default_value_t = 700, global = true)]
    silence_ms: u64,

    /// Silero VAD speech probability threshold (0.0 - 1.0)
    #[arg(long, default_value_t = 0.5, value_parser = parse_vad_threshold, global = true)]
    vad_threshold: f32,

    /// Strip spoken fillers ("um", "uh", "er", "erm", "hmm", "ah") from transcripts
    #[arg(long, global = true)]
    clean: bool,

    /// Path to a custom vocabulary file (`spoken => replacement` per line; defaults to OS config dir `yappy/vocab.txt` if present)
    #[arg(long, global = true, env = "YAPPY_VOCAB")]
    vocab: Option<PathBuf>,

    /// CPU threads for ONNX Runtime (defaults to min(4, available cores))
    #[arg(long, value_parser = parse_positive_usize, global = true)]
    threads: Option<usize>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Transcribe a local audio or video file (WAV, MP3, OGG, FLAC, M4A, MP4)
    File {
        /// Path to an audio/video file (any sample rate or channel count)
        path: PathBuf,
        /// Split the file into per-utterance VAD segments with individual timestamps
        #[arg(long)]
        segments: bool,
    },
    /// Inspect or pre-download cached models
    Models {
        #[command(subcommand)]
        action: ModelAction,
    },
    /// Run a stdio MCP (Model Context Protocol) server exposing `listen` and `transcribe_file`
    Mcp,
    /// Run a warm local HTTP server (`GET /health`, `POST /transcribe`) keeping the model loaded in RAM
    Serve {
        /// Bind address (default: 127.0.0.1)
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port to listen on (0 picks an available port)
        #[arg(long, default_value_t = 8787)]
        port: u16,
        /// Allow binding to a non-loopback address (unauthenticated plaintext HTTP)
        #[arg(long)]
        allow_remote: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ModelAction {
    /// List available models and whether they are cached locally
    List,
    /// Download a model and Silero VAD into the local cache
    Download {
        /// Model to download (defaults to --model / YAPPY_MODEL)
        #[arg(value_enum)]
        model: Option<CliModel>,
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
            if matches!(&err, Error::Io(io_err) if io_err.kind() == io::ErrorKind::BrokenPipe) {
                return ExitCode::SUCCESS;
            }
            eprintln!("yappy: {err}");
            ExitCode::FAILURE
        }
    }
}

fn load_vocab(cli: &Cli) -> Result<Vocab> {
    if let Some(path) = &cli.vocab {
        Vocab::from_file(path)
    } else {
        Ok(Vocab::load_default_if_present())
    }
}

fn run(cli: Cli, interrupted: Arc<AtomicBool>) -> Result<()> {
    let threads = cli.threads.unwrap_or_else(default_threads);

    match &cli.command {
        Some(Commands::Models { action }) => {
            return run_models_command(action, cli.model, cli.offline);
        }
        Some(Commands::Mcp) => {
            let vocab = load_vocab(&cli)?;
            return mcp::run_stdio(
                mcp::McpConfig {
                    model: cli.model.into(),
                    offline: cli.offline,
                    threads,
                    silence_ms: cli.silence_ms,
                    vad_threshold: cli.vad_threshold,
                    clean: cli.clean,
                    vocab,
                },
                interrupted,
            );
        }
        Some(Commands::Serve {
            host,
            port,
            allow_remote,
        }) => {
            if cli.json || cli.srt || cli.fail_empty {
                eprintln!(
                    "yappy: warning: --json, --srt, and --fail-empty are ignored by `yappy serve` (use ?srt=1 or ?segments=1 query parameters)"
                );
            }
            let vocab = load_vocab(&cli)?;
            return serve::run_server(
                serve::ServeConfig {
                    host: host.clone(),
                    port: *port,
                    allow_remote: *allow_remote,
                    model: cli.model.into(),
                    offline: cli.offline,
                    threads,
                    silence_ms: cli.silence_ms,
                    vad_threshold: cli.vad_threshold,
                    clean: cli.clean,
                    vocab,
                },
                interrupted,
            );
        }
        Some(Commands::File { path, segments }) => {
            let vocab = load_vocab(&cli)?;
            let kind: ModelKind = cli.model.into();
            let paths = ensure_moonshine_model(kind, cli.offline)?;
            let mut transcriber = MoonshineTranscriber::load(kind, &paths, threads)?;
            let samples = load_audio_16k(path)?;

            if *segments || cli.srt {
                let vad_path = ensure_silero_vad(cli.offline)?;
                let vad = SileroVad::from_file(&vad_path)?;
                let ep_config = EndpointConfig {
                    threshold: cli.vad_threshold,
                    silence_ms: cli.silence_ms,
                    ..EndpointConfig::default()
                };
                let speech_segs = segment_audio(&samples, vad, ep_config)?;
                let mut results = Vec::new();
                for s in speech_segs {
                    let start = Instant::now();
                    let raw = transcriber.transcribe(&s.samples)?;
                    let text = post_process(&raw, cli.clean, &vocab);
                    let inference_ms = start.elapsed().as_millis() as u64;
                    if !text.is_empty() {
                        results.push(TranscriptSegment {
                            text,
                            start_ms: s.start_ms,
                            end_ms: s.end_ms,
                            model: transcriber.model_name().to_string(),
                            inference_ms,
                        });
                    }
                }

                if results.is_empty() {
                    if cli.fail_empty {
                        return Err(Error::Audio("no speech detected".into()));
                    }
                    return Ok(());
                }

                if cli.srt {
                    let mut stdout = io::stdout().lock();
                    write!(stdout, "{}", format_srt(&results))?;
                    stdout.flush()?;
                } else {
                    for seg in &results {
                        emit_segment(seg, cli.json)?;
                    }
                }
                return Ok(());
            }

            let duration_ms = ((samples.len() as u64) * 1000) / TARGET_SAMPLE_RATE as u64;
            let start = Instant::now();
            let raw = transcriber.transcribe(&samples)?;
            let text = post_process(&raw, cli.clean, &vocab);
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

    let vocab = load_vocab(&cli)?;
    let kind: ModelKind = cli.model.into();
    let model_paths = ensure_moonshine_model(kind, cli.offline)?;

    if cli.manual {
        return run_manual_capture(&cli, kind, model_paths, threads, vocab, interrupted);
    }

    let vad_path = ensure_silero_vad(cli.offline)?;
    let vad = SileroVad::from_file(&vad_path)?;
    let ep_config = EndpointConfig {
        threshold: cli.vad_threshold,
        silence_ms: cli.silence_ms,
        ..EndpointConfig::default()
    };
    let mut detector = EndpointDetector::new(vad, ep_config);

    // Open the mic first so a mic/permission error exits cleanly without leaving
    // a detached ONNX Runtime worker thread mid-initialization.
    let mut mic = MicCapture::start()?;
    let mut worker = TranscriptionWorker::spawn(kind, model_paths, threads, cli.clean, vocab);

    if cli.stream {
        eprintln!("yappy: listening (Ctrl+C to stop)...");
    } else {
        eprintln!("yappy: listening...");
    }

    let mut emitted_any = false;
    let mut srt_index = 1usize;
    let partial_interval = Duration::from_millis(cli.partial_ms as u64);
    let mut last_partial_at = Instant::now();
    let mut last_partial_text = String::new();
    let mut showing_preview = false;
    let mut utterance_id: u64 = 0;
    let mut partial_in_flight = false;
    let mut pending_finals: usize = 0;
    let mut model_ready = false;

    while !interrupted.load(Ordering::SeqCst) {
        // Drain completed worker results without blocking mic/VAD capture.
        while let Ok(msg) = worker.results.try_recv() {
            match msg {
                WorkerResult::Ready => {
                    model_ready = true;
                }
                WorkerResult::LoadError(err) => {
                    drop(mic);
                    clear_live_preview(&mut showing_preview);
                    return Err(err);
                }
                WorkerResult::Partial {
                    utterance_id: uid,
                    text,
                    start_ms,
                    end_ms,
                    model,
                } => {
                    partial_in_flight = false;
                    last_partial_at = Instant::now();
                    if uid == utterance_id && detector.in_speech() && !text.is_empty() && text != last_partial_text {
                        last_partial_text = text.clone();
                        if cli.json {
                            let ev = StreamEvent::Partial {
                                text,
                                start_ms,
                                end_ms,
                                model,
                            };
                            emit_event(&ev)?;
                        } else if !cli.srt {
                            render_live_preview(&text, &mut showing_preview);
                        }
                    }
                }
                WorkerResult::Final(res) => {
                    pending_finals = pending_finals.saturating_sub(1);
                    clear_live_preview(&mut showing_preview);
                    last_partial_text.clear();
                    let seg = res?;
                    if !seg.text.is_empty() {
                        emit_final(&seg, cli.json, cli.srt, cli.live, &mut srt_index)?;
                        emitted_any = true;
                        if !cli.stream {
                            drop(mic);
                            return Ok(());
                        }
                    }
                }
            }
        }

        match mic.recv_timeout(Duration::from_millis(25)) {
            CaptureEvent::Chunk(chunk) => {
                let was_in_speech = detector.in_speech();
                let segments = detector.push_samples(&chunk)?;
                if !was_in_speech && detector.in_speech() {
                    utterance_id = utterance_id.wrapping_add(1);
                    last_partial_text.clear();
                }

                for seg in segments {
                    if interrupted.load(Ordering::SeqCst) {
                        drop(mic);
                        clear_live_preview(&mut showing_preview);
                        return Ok(());
                    }
                    if !cli.stream && pending_finals > 0 {
                        break;
                    }
                    utterance_id = utterance_id.wrapping_add(1);
                    pending_finals += 1;
                    worker.send(WorkerJob::Final {
                        samples: seg.samples,
                        start_ms: seg.start_ms,
                        end_ms: seg.end_ms,
                    });
                    if !cli.stream {
                        break;
                    }
                }

                // Non-blocking live partial dispatch while actively speaking.
                if cli.live
                    && model_ready
                    && !partial_in_flight
                    && pending_finals == 0
                    && detector.in_speech()
                    && last_partial_at.elapsed() >= partial_interval
                {
                    let active = detector.active_samples();
                    let max_partial_samples =
                        yappy_core::moonshine::MAX_SINGLE_PASS_SECONDS * TARGET_SAMPLE_RATE as usize;
                    if active.len() >= (TARGET_SAMPLE_RATE as usize / 3)
                        && active.len() <= max_partial_samples
                    {
                        partial_in_flight = true;
                        worker.send(WorkerJob::Partial {
                            utterance_id,
                            samples: active.to_vec(),
                            start_ms: detector.active_start_ms(),
                            end_ms: detector.current_ms(),
                        });
                    }
                }
            }
            CaptureEvent::Timeout => continue,
            CaptureEvent::Closed => break,
        }
    }

    drop(mic);
    clear_live_preview(&mut showing_preview);
    if interrupted.load(Ordering::SeqCst) {
        return Ok(());
    }

    if (cli.stream || pending_finals == 0) && detector.in_speech() {
        if let Some(seg) = detector.flush() {
            worker.send(WorkerJob::Final {
                samples: seg.samples,
                start_ms: seg.start_ms,
                end_ms: seg.end_ms,
            });
        }
    }

    // Close the job channel so the worker exits after finishing queued Final jobs.
    worker.close_input();
    for msg in &worker.results {
        match msg {
            WorkerResult::LoadError(err) => return Err(err),
            WorkerResult::Final(res) => {
                let seg = res?;
                if !seg.text.is_empty() {
                    emit_final(&seg, cli.json, cli.srt, cli.live, &mut srt_index)?;
                    emitted_any = true;
                    if !cli.stream {
                        break;
                    }
                }
            }
            WorkerResult::Ready | WorkerResult::Partial { .. } => {}
        }
    }
    drop(worker);

    if !emitted_any && cli.fail_empty {
        return Err(Error::Audio("no speech detected".into()));
    }

    Ok(())
}

enum WorkerJob {
    Partial {
        utterance_id: u64,
        samples: Vec<f32>,
        start_ms: u64,
        end_ms: u64,
    },
    Final {
        samples: Vec<f32>,
        start_ms: u64,
        end_ms: u64,
    },
}

enum WorkerResult {
    Ready,
    LoadError(Error),
    Partial {
        utterance_id: u64,
        text: String,
        start_ms: u64,
        end_ms: u64,
        model: String,
    },
    Final(Result<TranscriptSegment>),
}

struct TranscriptionWorker {
    jobs: Option<std::sync::mpsc::Sender<WorkerJob>>,
    results: std::sync::mpsc::Receiver<WorkerResult>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl TranscriptionWorker {
    fn spawn(
        kind: ModelKind,
        paths: yappy_core::models::MoonshineModelPaths,
        threads: usize,
        clean: bool,
        vocab: Vocab,
    ) -> Self {
        let (job_tx, job_rx) = std::sync::mpsc::channel::<WorkerJob>();
        let (res_tx, res_rx) = std::sync::mpsc::channel::<WorkerResult>();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_worker = Arc::clone(&stop);

        let handle = std::thread::spawn(move || {
            let mut transcriber = match MoonshineTranscriber::load(kind, &paths, threads) {
                Ok(t) => {
                    let _ = res_tx.send(WorkerResult::Ready);
                    t
                }
                Err(err) => {
                    let _ = res_tx.send(WorkerResult::LoadError(err));
                    return;
                }
            };

            while !stop_worker.load(Ordering::SeqCst) {
                let Ok(job) = job_rx.recv() else {
                    break;
                };
                if stop_worker.load(Ordering::SeqCst) {
                    break;
                }
                match job {
                    WorkerJob::Partial {
                        utterance_id,
                        samples,
                        start_ms,
                        end_ms,
                    } => {
                        let raw = transcriber.transcribe(&samples).unwrap_or_default();
                        let text = post_process(&raw, clean, &vocab);
                        let _ = res_tx.send(WorkerResult::Partial {
                            utterance_id,
                            text,
                            start_ms,
                            end_ms,
                            model: transcriber.model_name().to_string(),
                        });
                    }
                    WorkerJob::Final {
                        samples,
                        start_ms,
                        end_ms,
                    } => {
                        let start = Instant::now();
                        let res = transcriber.transcribe(&samples).map(|raw| TranscriptSegment {
                            text: post_process(&raw, clean, &vocab),
                            start_ms,
                            end_ms,
                            model: transcriber.model_name().to_string(),
                            inference_ms: start.elapsed().as_millis() as u64,
                        });
                        if res_tx.send(WorkerResult::Final(res)).is_err() {
                            break;
                        }
                    }
                }
            }
        });

        Self {
            jobs: Some(job_tx),
            results: res_rx,
            stop,
            handle: Some(handle),
        }
    }

    fn send(&self, job: WorkerJob) {
        if let Some(tx) = &self.jobs {
            let _ = tx.send(job);
        }
    }

    fn close_input(&mut self) {
        self.jobs.take();
    }
}

impl Drop for TranscriptionWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.jobs.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn join_loader_quietly(loader: &mut Option<std::thread::JoinHandle<Result<MoonshineTranscriber>>>) {
    if let Some(handle) = loader.take() {
        let _ = handle.join();
    }
}

fn resolve_transcriber<'a>(
    slot: &'a mut Option<MoonshineTranscriber>,
    loader: &mut Option<std::thread::JoinHandle<Result<MoonshineTranscriber>>>,
) -> Result<&'a mut MoonshineTranscriber> {
    if slot.is_none() {
        let handle = loader
            .take()
            .ok_or_else(|| Error::Model("model loader handle missing".into()))?;
        let loaded = handle
            .join()
            .map_err(|_| Error::Model("model loader thread panicked".into()))??;
        *slot = Some(loaded);
    }
    Ok(slot.as_mut().unwrap())
}

fn run_manual_capture(
    cli: &Cli,
    kind: ModelKind,
    model_paths: yappy_core::models::MoonshineModelPaths,
    threads: usize,
    vocab: Vocab,
    interrupted: Arc<AtomicBool>,
) -> Result<()> {
    if !io::stdin().is_terminal() {
        return Err(Error::Audio(
            "--manual requires an interactive terminal on stdin (use default VAD mode when stdin is redirected)".into(),
        ));
    }

    let mut mic = MicCapture::start()?;
    let mut loader = Some(std::thread::spawn(move || {
        MoonshineTranscriber::load(kind, &model_paths, threads)
    }));
    let mut transcriber: Option<MoonshineTranscriber> = None;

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
        if loader.as_ref().is_some_and(|h| h.is_finished()) {
            resolve_transcriber(&mut transcriber, &mut loader)?;
        }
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

    // Release the microphone immediately once recording ends.
    drop(mic);

    if interrupted.load(Ordering::SeqCst) {
        join_loader_quietly(&mut loader);
        return Ok(());
    }

    let transcriber = resolve_transcriber(&mut transcriber, &mut loader)?;

    let duration_ms = ((samples.len() as u64) * 1000) / TARGET_SAMPLE_RATE as u64;
    let start = Instant::now();
    let raw = transcriber.transcribe(&samples)?;
    let text = post_process(&raw, cli.clean, &vocab);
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
    let mut srt_idx = 1usize;
    emit_final(&seg, cli.json, cli.srt, false, &mut srt_idx)?;
    Ok(())
}

fn run_models_command(action: &ModelAction, default_model: CliModel, offline: bool) -> Result<()> {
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
            let kind: ModelKind = model.unwrap_or(default_model).into();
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

fn emit_event(ev: &StreamEvent) -> Result<()> {
    let line = serde_json::to_string(ev)
        .map_err(|e| Error::Inference(format!("JSON serialize failed: {e}")))?;
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{line}")?;
    stdout.flush()?;
    Ok(())
}

fn emit_final(
    seg: &TranscriptSegment,
    as_json: bool,
    as_srt: bool,
    live: bool,
    srt_index: &mut usize,
) -> Result<()> {
    if as_srt {
        if !seg.text.trim().is_empty() {
            let mut stdout = io::stdout().lock();
            write!(stdout, "{}", format_srt_cue(*srt_index, seg))?;
            stdout.flush()?;
            *srt_index += 1;
        }
        Ok(())
    } else if as_json && live {
        emit_event(&StreamEvent::Final(seg.clone()))
    } else {
        emit_segment(seg, as_json)
    }
}

fn render_live_preview(text: &str, showing_preview: &mut bool) {
    if !io::stderr().is_terminal() {
        return;
    }
    let clean: String = text
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .take(100)
        .collect();
    let mut stderr = io::stderr().lock();
    let _ = write!(stderr, "\r\x1b[2Kyappy: {clean}");
    let _ = stderr.flush();
    *showing_preview = true;
}

fn clear_live_preview(showing_preview: &mut bool) {
    if *showing_preview && io::stderr().is_terminal() {
        let mut stderr = io::stderr().lock();
        let _ = write!(stderr, "\r\x1b[2K");
        let _ = stderr.flush();
    }
    *showing_preview = false;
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
        assert!(Cli::try_parse_from(["yappy", "--json", "--srt"]).is_err());

        let srt_cli = Cli::try_parse_from(["yappy", "file", "podcast.mp3", "--segments", "--srt"])
            .expect("should parse file --segments --srt");
        assert!(srt_cli.srt);
        assert!(matches!(
            srt_cli.command,
            Some(Commands::File { segments: true, .. })
        ));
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

    #[test]
    fn cli_parses_live_and_stream_event_serializes_type_tag() {
        let cli = Cli::try_parse_from(["yappy", "--stream", "--live", "--partial-ms", "300", "--json"])
            .expect("should parse --live and --partial-ms");
        assert!(cli.stream);
        assert!(cli.live);
        assert_eq!(cli.partial_ms, 300);
        assert!(Cli::try_parse_from(["yappy", "--partial-ms", "0"]).is_err());

        let partial = StreamEvent::Partial {
            text: "hello".into(),
            start_ms: 0,
            end_ms: 350,
            model: "moonshine-tiny".into(),
        };
        let p_json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&partial).unwrap()).unwrap();
        assert_eq!(p_json["type"], "partial");
        assert_eq!(p_json["text"], "hello");

        let final_ev = StreamEvent::Final(TranscriptSegment {
            text: "hello world".into(),
            start_ms: 0,
            end_ms: 900,
            model: "moonshine-tiny".into(),
            inference_ms: 120,
        });
        let f_json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&final_ev).unwrap()).unwrap();
        assert_eq!(f_json["type"], "final");
        assert_eq!(f_json["inference_ms"], 120);
    }
}
