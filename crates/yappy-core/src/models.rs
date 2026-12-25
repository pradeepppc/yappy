use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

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
    moonshine_artifacts(kind)
        .iter()
        .all(|a| model_dir.join(a.filename).is_file())
}

/// Hard safety cap on a single downloaded artifact (200 MiB) to prevent
/// unbounded disk writes from malformed or unexpected HTTP responses.
const MAX_ARTIFACT_BYTES: u64 = 200 * 1024 * 1024;

fn ensure_artifact(dir: &Path, artifact: &ModelArtifact, offline: bool) -> Result<PathBuf> {
    let dest = dir.join(artifact.filename);
    if dest.is_file() && fs::metadata(&dest).is_ok_and(|m| m.len() > 0) {
        return Ok(dest);
    }

    if offline {
        return Err(Error::OfflineMissingModel(dest.display().to_string()));
    }

    fs::create_dir_all(dir)?;
    download_atomic(dir, artifact, &dest)?;
    Ok(dest)
}

/// Download a file to a unique temporary file in `dir`, verify its SHA-256 digest,
/// sync to disk, and atomically persist into `dest`.
fn download_atomic(dir: &Path, artifact: &ModelArtifact, dest: &Path) -> Result<()> {
    eprintln!("yappy: downloading {}...", artifact.filename);

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(60))
        .build();

    let response = agent
        .get(artifact.url)
        .call()
        .map_err(|e| Error::Model(format!("failed downloading {}: {e}", artifact.url)))?;

    let mut reader = response.into_reader();
    write_verified_atomic(dir, artifact.filename, artifact.sha256, dest, &mut reader)
}

fn write_verified_atomic(
    dir: &Path,
    filename: &str,
    expected_sha256: &str,
    dest: &Path,
    reader: &mut dyn Read,
) -> Result<()> {
    let mut tmp = NamedTempFile::new_in(dir)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total_written: u64 = 0;

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total_written = total_written.saturating_add(n as u64);
        if total_written > MAX_ARTIFACT_BYTES {
            return Err(Error::Model(format!(
                "download for '{filename}' exceeded maximum size limit ({MAX_ARTIFACT_BYTES} bytes)"
            )));
        }
        tmp.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
    }
    tmp.as_file().sync_all()?;

    let digest = format!("{:x}", hasher.finalize());
    if !digest.eq_ignore_ascii_case(expected_sha256) {
        return Err(Error::ChecksumMismatch {
            file: filename.to_string(),
            expected: expected_sha256.to_string(),
            actual: digest,
        });
    }

    match tmp.persist_noclobber(dest) {
        Ok(_) => Ok(()),
        Err(err) if err.error.kind() == std::io::ErrorKind::AlreadyExists && dest.is_file() => {
            // Another concurrent `yappy` process finished writing the same verified file first.
            Ok(())
        }
        Err(err) => Err(Error::Io(err.error)),
    }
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
        )
        .unwrap_err();
        assert!(matches!(err, Error::ChecksumMismatch { .. }));
        assert!(!dest.exists());
    }

    #[test]
    fn verified_atomic_write_succeeds_and_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("model.onnx");
        let expected = "396e8b20d33816a91c6b0941232e3939c42f875eb1d24dccb55d1bf3a3e44503";

        let mut d1 = Cursor::new(b"yappy");
        write_verified_atomic(dir.path(), "model.onnx", expected, &dest, &mut d1).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"yappy");

        // Second concurrent persist into existing file succeeds cleanly.
        let mut d2 = Cursor::new(b"yappy");
        write_verified_atomic(dir.path(), "model.onnx", expected, &dest, &mut d2).unwrap();
    }
}
