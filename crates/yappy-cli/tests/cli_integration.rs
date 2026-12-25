use std::process::Command;

use yappy_core::audio::load_wav_16k;
use yappy_core::models::{ensure_moonshine_model, ensure_silero_vad};
use yappy_core::vad::{SileroVad, Vad, VAD_FRAME_SAMPLES};
use yappy_core::ModelKind;

fn yappy_bin() -> &'static str {
    env!("CARGO_BIN_EXE_yappy")
}

fn write_silent_wav(path: &std::path::Path, samples: usize) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    for _ in 0..samples {
        writer.write_sample(0i16).unwrap();
    }
    writer.finalize().unwrap();
}

#[test]
fn models_path_honors_cache_dir_override() {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(yappy_bin())
        .args(["models", "path"])
        .env("YAPPY_CACHE_DIR", dir.path())
        .output()
        .unwrap();

    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout.trim(), dir.path().display().to_string());
}

#[test]
fn models_list_reports_not_downloaded_for_empty_cache() {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(yappy_bin())
        .args(["models", "list"])
        .env("YAPPY_CACHE_DIR", dir.path())
        .output()
        .unwrap();

    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("moonshine-tiny"));
    assert!(stdout.contains("moonshine-base"));
    assert!(stdout.contains("not downloaded"));
}

#[test]
fn offline_file_and_download_fail_cleanly_when_model_missing() {
    let dir = tempfile::tempdir().unwrap();
    let wav = dir.path().join("silent.wav");
    write_silent_wav(&wav, 16_000);

    let out = Command::new(yappy_bin())
        .args(["file", wav.to_str().unwrap(), "--json", "--offline"])
        .env("YAPPY_CACHE_DIR", dir.path())
        .output()
        .unwrap();

    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty(), "stdout should be empty on error");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("offline mode"), "stderr was: {stderr}");

    let dl = Command::new(yappy_bin())
        .args(["--offline", "models", "download", "tiny"])
        .env("YAPPY_CACHE_DIR", dir.path())
        .output()
        .unwrap();
    assert_eq!(dl.status.code(), Some(1));

    // Also verify `yappy serve --offline` accepts global VAD flags in subcommand position
    // and exits cleanly with code 1 when the model cache is empty.
    let srv = Command::new(yappy_bin())
        .args([
            "serve",
            "--port",
            "0",
            "--offline",
            "--silence-ms",
            "500",
            "--vad-threshold",
            "0.6",
        ])
        .env("YAPPY_CACHE_DIR", dir.path())
        .output()
        .unwrap();
    assert_eq!(srv.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&srv.stderr).contains("offline mode"),
        "stderr was: {}",
        String::from_utf8_lossy(&srv.stderr)
    );
}

#[test]
fn invalid_cli_arguments_exit_with_code_2() {
    for args in [
        vec!["--model", "huge"],
        vec!["--live", "--manual"],
        vec!["--vad-threshold", "1.5"],
        vec!["--threads", "0"],
    ] {
        let out = Command::new(yappy_bin()).args(&args).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit code 2 for args {args:?}"
        );
    }
}

/// Real ONNX integration test exercising cached Silero VAD v5 + Moonshine Tiny end-to-end.
/// Run locally with: `cargo test --test cli_integration -- --ignored`
#[test]
#[ignore = "requires cached moonshine-tiny and silero-vad ONNX models"]
fn real_silero_vad_and_moonshine_cli_end_to_end() {
    // 1. Verify real Silero VAD v5 runs cleanly on silence and resets without error.
    let vad_path = ensure_silero_vad(true).expect("silero_vad.onnx must be cached");
    let mut vad = SileroVad::from_file(&vad_path).expect("load SileroVad");
    let silent_frame = [0.0f32; VAD_FRAME_SAMPLES];
    let p1 = vad.speech_probability(&silent_frame).expect("vad frame 1");
    let p2 = vad.speech_probability(&silent_frame).expect("vad frame 2");
    assert!(p1 < 0.25 && p2 < 0.25, "silence probabilities too high: {p1}, {p2}");
    vad.reset();

    // 2. Verify real Moonshine Tiny CLI transcription via `yappy file --json --offline`.
    let _paths = ensure_moonshine_model(ModelKind::Tiny, true).expect("moonshine-tiny must be cached");
    let dir = tempfile::tempdir().unwrap();
    let wav = dir.path().join("speech.wav");

    // Generate real English speech on macOS via `say`; otherwise fall back to silent WAV smoke test.
    let generated_speech = Command::new("say")
        .args([
            "-o",
            wav.to_str().unwrap(),
            "--data-format=LEI16@16000",
            "Offline integration test passed.",
        ])
        .status()
        .is_ok_and(|s| s.success());

    if !generated_speech {
        write_silent_wav(&wav, 16_000);
    } else {
        // Confirm real Silero VAD detects speech on the generated WAV.
        let samples = load_wav_16k(&wav).unwrap();
        let max_prob = samples
            .as_chunks::<VAD_FRAME_SAMPLES>()
            .0
            .iter()
            .map(|f| vad.speech_probability(f).unwrap())
            .fold(0.0f32, f32::max);
        assert!(max_prob > 0.5, "Silero VAD failed to detect speech (max_prob={max_prob})");
    }

    let out = Command::new(yappy_bin())
        .args(["file", wav.to_str().unwrap(), "--json", "--offline"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "yappy file failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    if generated_speech {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let parsed: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
        let text = parsed["text"].as_str().unwrap().to_lowercase();
        assert!(
            text.contains("integration") || text.contains("passed") || text.contains("offline"),
            "unexpected transcript: {text}"
        );
        assert_eq!(parsed["model"], "moonshine-tiny");

        // Also verify --srt outputs a valid SubRip cue with VAD timestamps.
        let srt_out = Command::new(yappy_bin())
            .args(["file", wav.to_str().unwrap(), "--srt", "--offline"])
            .output()
            .unwrap();
        assert!(
            srt_out.status.success(),
            "yappy file --srt failed: {}",
            String::from_utf8_lossy(&srt_out.stderr)
        );
        let srt = String::from_utf8_lossy(&srt_out.stdout);
        assert!(srt.starts_with("1\n"), "expected SRT cue 1, got: {srt}");
        assert!(srt.contains(" --> "), "expected SRT arrow, got: {srt}");
    }
}
