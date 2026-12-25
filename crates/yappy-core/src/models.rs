use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::{Error, ModelKind, Result};

/// A single downloadable, pinned model artifact.
#[derive(Debug, Clone)]
pub struct ModelArtifact {
    pub filename: &'static str,
    pub url: &'static str,
    /// Expected SHA-256 hex digest verified after every download.
    pub sha256: &'static str,
}

/// Resolved local paths for a Moonshine model bundle.
#[derive(Debug, Clone)]
pub struct MoonshineModelPaths {
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub tokenizer: PathBuf,
}

pub const SILERO_VAD_ARTIFACT: ModelArtifact = ModelArtifact {
    filename: "silero_vad.onnx",
    url: "https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/silero_vad.onnx",
    sha256: "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f",
};

pub fn moonshine_artifacts(kind: ModelKind) -> [ModelArtifact; 3] {
    match kind {
        ModelKind::Tiny => [
            ModelArtifact {
                filename: "encoder_model_quantized.onnx",
                url: "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/a6da1241cd305dcd64eab1edbd615f2bb9aabb95/onnx/encoder_model_quantized.onnx",
                sha256: "c6fc4b7bc5af75c0591fd157a1f3829b533d18e9769a888fd95a62e470dd4f4a",
            },
            ModelArtifact {
                filename: "decoder_model_merged_quantized.onnx",
                url: "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/a6da1241cd305dcd64eab1edbd615f2bb9aabb95/onnx/decoder_model_merged_quantized.onnx",
                sha256: "eed87831c3a6103534aae7d47a5d485025c659a1323901513961c39fe8a1a367",
            },
            ModelArtifact {
                filename: "tokenizer.json",
                url: "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/a6da1241cd305dcd64eab1edbd615f2bb9aabb95/tokenizer.json",
                sha256: "7b913404bdd039af4756783218af4440bc07fb7d6d8258d677e34f95b3ec416f",
            },
        ],
        ModelKind::Base => [
            ModelArtifact {
                filename: "encoder_model_quantized.onnx",
                url: "https://huggingface.co/onnx-community/moonshine-base-ONNX/resolve/b1e9b6aae3c3c7298f10c3798393fdf38e8fbbad/onnx/encoder_model_quantized.onnx",
                sha256: "1dd9ab0a7f987113d30affcba5a068d11c8f90fa0223caa3e491ade431ad9751",
            },
            ModelArtifact {
                filename: "decoder_model_merged_quantized.onnx",
                url: "https://huggingface.co/onnx-community/moonshine-base-ONNX/resolve/b1e9b6aae3c3c7298f10c3798393fdf38e8fbbad/onnx/decoder_model_merged_quantized.onnx",
                sha256: "cc9f3cd6698a369c6008b41aa60aa3fb3322e7f03c9bdf19d8e6b7200afca4f3",
            },
            ModelArtifact {
                filename: "tokenizer.json",
                url: "https://huggingface.co/onnx-community/moonshine-base-ONNX/resolve/b1e9b6aae3c3c7298f10c3798393fdf38e8fbbad/tokenizer.json",
                sha256: "7b913404bdd039af4756783218af4440bc07fb7d6d8258d677e34f95b3ec416f",
            },
        ],
    }
}

/// Resolve the base cache directory for `yappy` models.
///
/// Honors `YAPPY_CACHE_DIR` when set; otherwise uses the OS cache directory
/// (`~/Library/Caches/yappy/models`, `~/.cache/yappy/models`, etc.).
pub fn cache_dir() -> Result<PathBuf> {
    if let Ok(override_dir) = std::env::var("YAPPY_CACHE_DIR") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    let base = dirs::cache_dir()
        .ok_or_else(|| Error::Model("could not determine OS cache directory".into()))?;
    Ok(base.join("yappy").join("models"))
}

/// Ensure the Silero VAD ONNX model is present locally, downloading it unless `offline` is true.
pub fn ensure_silero_vad(offline: bool) -> Result<PathBuf> {
    let dir = cache_dir()?.join("vad");
    ensure_artifact(&dir, &SILERO_VAD_ARTIFACT, offline)
}

/// Ensure all files for the requested Moonshine model are present locally.
pub fn ensure_moonshine_model(kind: ModelKind, offline: bool) -> Result<MoonshineModelPaths> {
    let dir = cache_dir()?.join(kind.display_name());
    let [enc, dec, tok] = moonshine_artifacts(kind);

    let encoder = ensure_artifact(&dir, &enc, offline)?;
    let decoder = ensure_artifact(&dir, &dec, offline)?;
    let tokenizer = ensure_artifact(&dir, &tok, offline)?;

    Ok(MoonshineModelPaths {
        encoder,
        decoder,
        tokenizer,
    })
}

/// Check whether all files for a Moonshine model are already cached locally.
pub fn is_model_cached(kind: ModelKind) -> bool {
    let Ok(dir) = cache_dir() else {
        return false;
    };
    let model_dir = dir.join(kind.display_name());
    moonshine_artifacts(kind).iter().all(|a| {
        fs::metadata(model_dir.join(a.filename)).is_ok_and(|m| m.is_file() && m.len() > 0)
    })
}

/// Hard safety cap on a single downloaded artifact (200 MiB) to prevent
/// unbounded disk writes from malformed or unexpected HTTP responses.
const MAX_ARTIFACT_BYTES: u64 = 200 * 1024 * 1024;

fn ensure_artifact(dir: &Path, artifact: &ModelArtifact, offline: bool) -> Result<PathBuf> {
    let dest = dir.join(artifact.filename);
    if fs::metadata(&dest).is_ok_and(|m| m.is_file() && m.len() > 0) {
        return Ok(dest);
    }

    if offline {
        return Err(Error::OfflineMissingModel(dest.display().to_string()));
    }

    fs::create_dir_all(dir)?;
    download_atomic(dir, artifact, &dest)?;
    Ok(dest)
}

#[derive(Debug)]
enum DownloadOutcome {
    Retryable(Error),
    Fatal(Error),
}

fn parse_uncompressed_content_length(
    content_length: Option<&str>,
    content_encoding: Option<&str>,
) -> Option<u64> {
    if let Some(enc) = content_encoding {
        let trimmed = enc.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("identity") {
            return None;
        }
    }
    content_length
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
}

/// Download a file to a unique temporary file in `dir`, verify its SHA-256 digest,
/// sync to disk, and atomically persist into `dest`.
fn download_atomic(dir: &Path, artifact: &ModelArtifact, dest: &Path) -> Result<()> {
    const MAX_ATTEMPTS: usize = 3;
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(60))
        .build();

    let mut last_err = None;
    for attempt in 1..=MAX_ATTEMPTS {
        if attempt == 1 {
            eprintln!(
                "yappy: downloading {} (cached locally after first run)...",
                artifact.filename
            );
        } else {
            eprintln!(
                "yappy: retrying download of {} (attempt {attempt}/{MAX_ATTEMPTS})...",
                artifact.filename
            );
        }

        let response = match agent.get(artifact.url).call() {
            Ok(r) => r,
            Err(ureq::Error::Status(code, _)) if (300..500).contains(&code) && code != 429 => {
                return Err(Error::Model(format!(
                    "HTTP {code} downloading {}",
                    artifact.url
                )));
            }
            Err(e) => {
                last_err = Some(Error::Model(format!(
                    "failed downloading {}: {e}",
                    artifact.url
                )));
                if attempt < MAX_ATTEMPTS {
                    std::thread::sleep(Duration::from_secs(attempt as u64));
                    continue;
                }
                return Err(last_err.unwrap());
            }
        };

        let expected_len = parse_uncompressed_content_length(
            response.header("Content-Length"),
            response.header("Content-Encoding"),
        );
        let mut reader = response.into_reader();
        match write_verified_atomic(
            dir,
            artifact.filename,
            artifact.sha256,
            dest,
            &mut reader,
            expected_len,
            true,
        ) {
            Ok(()) => return Ok(()),
            Err(DownloadOutcome::Fatal(err)) => return Err(err),
            Err(DownloadOutcome::Retryable(err)) => {
                last_err = Some(err);
                if attempt < MAX_ATTEMPTS {
                    std::thread::sleep(Duration::from_secs(attempt as u64));
                    continue;
                }
                return Err(last_err.unwrap());
            }
        }
    }

    Err(last_err.unwrap_or_else(|| Error::Model(format!("failed downloading {}", artifact.url))))
}

fn write_verified_atomic(
    dir: &Path,
    filename: &str,
    expected_sha256: &str,
    dest: &Path,
    reader: &mut dyn Read,
    expected_len: Option<u64>,
    emit_logs: bool,
) -> std::result::Result<(), DownloadOutcome> {
    let mut tmp = NamedTempFile::new_in(dir).map_err(|e| DownloadOutcome::Fatal(Error::Io(e)))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total_written: u64 = 0;
    let is_tty = emit_logs && io::stderr().is_terminal();
    let mut printed_progress = false;
    let mut last_progress = Instant::now();

    let clear_tty_line = |printed: bool| {
        if printed {
            eprintln!();
        }
    };

    loop {
        let n = match reader.read(&mut buf) {
            Ok(n) => n,
            Err(e) => {
                clear_tty_line(printed_progress);
                return Err(DownloadOutcome::Retryable(Error::Io(e)));
            }
        };
        if n == 0 {
            break;
        }
        total_written = total_written.saturating_add(n as u64);
        if total_written > MAX_ARTIFACT_BYTES {
            clear_tty_line(printed_progress);
            return Err(DownloadOutcome::Fatal(Error::Model(format!(
                "download for '{filename}' exceeded maximum size limit ({MAX_ARTIFACT_BYTES} bytes)"
            ))));
        }
        if let Err(e) = tmp.write_all(&buf[..n]) {
            clear_tty_line(printed_progress);
            return Err(DownloadOutcome::Fatal(Error::Io(e)));
        }
        hasher.update(&buf[..n]);

        if is_tty && last_progress.elapsed() >= Duration::from_millis(150) {
            last_progress = Instant::now();
            printed_progress = true;
            let mb = total_written as f64 / (1024.0 * 1024.0);
            if let Some(total) = expected_len {
                let total_mb = total as f64 / (1024.0 * 1024.0);
                let pct = ((total_written.min(total) as f64 / total as f64) * 100.0).round();
                eprint!("\r\x1b[2Kyappy: downloading {filename}... {mb:.1}/{total_mb:.1} MiB ({pct:.0}%)");
            } else {
                eprint!("\r\x1b[2Kyappy: downloading {filename}... {mb:.1} MiB");
            }
            let _ = io::stderr().flush();
        }
    }
    if let Err(e) = tmp.as_file().sync_all() {
        clear_tty_line(printed_progress);
        return Err(DownloadOutcome::Fatal(Error::Io(e)));
    }

    let digest = format!("{:x}", hasher.finalize());
    if !digest.eq_ignore_ascii_case(expected_sha256) {
        clear_tty_line(printed_progress);
        return Err(DownloadOutcome::Fatal(Error::ChecksumMismatch {
            file: filename.to_string(),
            expected: expected_sha256.to_string(),
            actual: digest,
        }));
    }

    // Atomically replace `dest` (also recovers cleanly if a previous 0-byte or corrupt file existed).
    if let Err(err) = tmp.persist(dest) {
        clear_tty_line(printed_progress);
        return Err(DownloadOutcome::Fatal(Error::Io(err.error)));
    }

    if emit_logs {
        let mb = total_written as f64 / (1024.0 * 1024.0);
        if is_tty {
            eprintln!("\r\x1b[2Kyappy: downloaded {filename} ({mb:.1} MiB, sha256 ok)");
        } else {
            eprintln!("yappy: downloaded {filename} ({mb:.1} MiB, sha256 ok)");
        }
    }
    Ok(())
}

/// Compute SHA-256 hex digest of a local file.
pub fn sha256_file(path: impl AsRef<Path>) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn offline_mode_errors_when_model_missing() {
        let dir = tempfile::tempdir().unwrap();
        let err = ensure_artifact(dir.path(), &SILERO_VAD_ARTIFACT, true).unwrap_err();
        assert!(matches!(err, Error::OfflineMissingModel(_)));
    }

    #[test]
    fn offline_mode_succeeds_when_model_is_cached() {
        let dir = tempfile::tempdir().unwrap();
        let cached = dir.path().join(SILERO_VAD_ARTIFACT.filename);
        fs::write(&cached, b"cached-bytes").unwrap();
        let path = ensure_artifact(dir.path(), &SILERO_VAD_ARTIFACT, true).unwrap();
        assert_eq!(path, cached);
    }

    #[test]
    fn sha256_file_matches_exact_known_digest() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("hello.txt");
        fs::write(&file, b"yappy").unwrap();
        let digest = sha256_file(&file).unwrap();
        assert_eq!(
            digest,
            "396e8b20d33816a91c6b0941232e3939c42f875eb1d24dccb55d1bf3a3e44503"
        );
    }

    #[test]
    fn checksum_mismatch_rejects_and_leaves_no_file() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("model.onnx");
        let mut data = Cursor::new(b"corrupted");
        let err = write_verified_atomic(
            dir.path(),
            "model.onnx",
            "0000000000000000000000000000000000000000000000000000000000000000",
            &dest,
            &mut data,
            None,
            false,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            DownloadOutcome::Fatal(Error::ChecksumMismatch { .. })
        ));
        assert!(!dest.exists());
    }

    #[test]
    fn verified_atomic_write_recovers_zero_byte_file_and_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("model.onnx");
        let expected = "396e8b20d33816a91c6b0941232e3939c42f875eb1d24dccb55d1bf3a3e44503";

        // Pre-existing 0-byte file must be atomically replaced, not left empty.
        fs::write(&dest, b"").unwrap();
        let mut d1 = Cursor::new(b"yappy");
        write_verified_atomic(dir.path(), "model.onnx", expected, &dest, &mut d1, None, false)
            .unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"yappy");

        // Second concurrent persist into existing file succeeds cleanly.
        let mut d2 = Cursor::new(b"yappy");
        write_verified_atomic(dir.path(), "model.onnx", expected, &dest, &mut d2, None, false)
            .unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"yappy");
    }

    #[test]
    fn content_length_is_ignored_when_content_encoding_is_compressed() {
        assert_eq!(parse_uncompressed_content_length(Some("1024"), None), Some(1024));
        assert_eq!(
            parse_uncompressed_content_length(Some("1024"), Some("identity")),
            Some(1024)
        );
        assert_eq!(
            parse_uncompressed_content_length(Some("1024"), Some("gzip")),
            None
        );
        assert_eq!(parse_uncompressed_content_length(Some("0"), None), None);
    }
}
