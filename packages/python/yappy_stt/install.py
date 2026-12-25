from __future__ import annotations

import argparse
import hashlib
import os
import platform
import re
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Optional, Tuple

DEFAULT_REPO = "pradeepppc/yappy"
DEFAULT_VERSION = "0.1.0"
_REPO_RE = re.compile(r"\A(?!\.\.?/)[A-Za-z0-9_.-]+/(?!\.\.?\Z)[A-Za-z0-9_.-]+\Z")
_VERSION_RE = re.compile(r"\Av?\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?\Z")
_MAX_ARCHIVE_BYTES = 100 * 1024 * 1024


def resolve_target(
    sys_platform: Optional[str] = None,
    machine: Optional[str] = None,
) -> Optional[Tuple[str, str, str]]:
    """Return `(rust_target, archive_ext, exe_name)` for the current platform, or `None`."""
    plat = (sys_platform or sys.platform).lower()
    arch = (machine or platform.machine()).lower()

    if plat == "darwin" and arch in ("arm64", "aarch64"):
        return ("aarch64-apple-darwin", "tar.gz", "yappy")
    if plat.startswith("linux") and arch in ("x86_64", "amd64"):
        return ("x86_64-unknown-linux-gnu", "tar.gz", "yappy")
    if plat.startswith("linux") and arch in ("aarch64", "arm64"):
        return ("aarch64-unknown-linux-gnu", "tar.gz", "yappy")
    if plat in ("win32", "cygwin") and arch in ("amd64", "x86_64"):
        return ("x86_64-pc-windows-msvc", "zip", "yappy.exe")
    return None


def parse_sha256_sums(text: str) -> Dict[str, str]:
    sums: Dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^([a-fA-F0-9]{64})\s+\*?(.+)$", line)
        if m:
            sums[m.group(2).strip()] = m.group(1).lower()
    return sums


def _fetch_bytes(url: str, max_bytes: int = _MAX_ARCHIVE_BYTES) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 (HTTPS GitHub Releases)
        final_url = resp.geturl()
        if not final_url.startswith("https://"):
            raise RuntimeError(f"refusing non-HTTPS redirect target: {final_url}")
        chunks = []
        total = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise RuntimeError(f"download exceeded limit ({max_bytes} bytes): {url}")
            chunks.append(chunk)
        return b"".join(chunks)


def download_binary(
    *,
    version: str = DEFAULT_VERSION,
    repo: str = DEFAULT_REPO,
    dest_dir: Optional[Path] = None,
) -> Path:
    """Download and SHA-256-verify the prebuilt `yappy` binary from GitHub Releases."""
    if not _REPO_RE.match(repo):
        raise ValueError(f"invalid repository identifier: {repo!r}")
    if not _VERSION_RE.match(version):
        raise ValueError(f"invalid release version: {version!r}")
    info = resolve_target()
    if info is None:
        raise RuntimeError(
            f"No prebuilt yappy binary for {sys.platform}/{platform.machine()}; build from source or set YAPPY_BIN."
        )

    target, ext, exe = info
    tag = version if version.startswith("v") else f"v{version}"
    asset = f"yappy-{target}.{ext}"
    base_url = f"https://github.com/{repo}/releases/download/{tag}"

    sums_text = _fetch_bytes(f"{base_url}/SHA256SUMS.txt", max_bytes=1024 * 1024).decode("utf-8")
    sums = parse_sha256_sums(sums_text)
    expected = sums.get(asset)
    if not expected:
        raise RuntimeError(f"SHA256SUMS.txt missing entry for {asset}")

    archive_bytes = _fetch_bytes(f"{base_url}/{asset}")
    actual = hashlib.sha256(archive_bytes).hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch for {asset}: expected {expected}, got {actual}")

    out_dir = dest_dir or (Path(__file__).resolve().parent / "bin")
    out_dir.mkdir(parents=True, exist_ok=True)
    dest_bin = out_dir / exe

    with tempfile.TemporaryDirectory() as tmp:
        archive_path = Path(tmp) / asset
        archive_path.write_bytes(archive_bytes)
        tmp_bin: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=out_dir, prefix=f".{exe}.", suffix=".tmp", delete=False
            ) as tmp_file:
                tmp_bin = Path(tmp_file.name)
            if ext == "tar.gz":
                with tarfile.open(archive_path, "r:gz") as tf:
                    member = tf.getmember(exe)
                    if not member.isfile():
                        raise RuntimeError(f"archive entry '{exe}' is not a regular file")
                    if member.size > _MAX_ARCHIVE_BYTES:
                        raise RuntimeError(f"extracted '{exe}' exceeds size limit ({_MAX_ARCHIVE_BYTES} bytes)")
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        raise RuntimeError(f"archive missing {exe}")
                    data = extracted.read(_MAX_ARCHIVE_BYTES + 1)
                    if len(data) > _MAX_ARCHIVE_BYTES:
                        raise RuntimeError(f"extracted '{exe}' exceeds size limit ({_MAX_ARCHIVE_BYTES} bytes)")
                    tmp_bin.write_bytes(data)
                mode = tmp_bin.stat().st_mode
                tmp_bin.chmod(mode | ((mode & 0o444) >> 2))
            else:
                with zipfile.ZipFile(archive_path, "r") as zf:
                    zinfo = zf.getinfo(exe)
                    if zinfo.is_dir():
                        raise RuntimeError(f"archive entry '{exe}' is a directory")
                    with zf.open(zinfo, "r") as member_file:
                        data = member_file.read(_MAX_ARCHIVE_BYTES + 1)
                    if len(data) > _MAX_ARCHIVE_BYTES:
                        raise RuntimeError(f"extracted '{exe}' exceeds size limit ({_MAX_ARCHIVE_BYTES} bytes)")
                    tmp_bin.write_bytes(data)
            os.replace(tmp_bin, dest_bin)
        finally:
            if tmp_bin is not None and tmp_bin.exists():
                tmp_bin.unlink(missing_ok=True)

    return dest_bin


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download the prebuilt yappy binary for this platform.")
    parser.add_argument("--version", default=os.environ.get("YAPPY_VERSION", DEFAULT_VERSION))
    parser.add_argument("--repo", default=os.environ.get("YAPPY_REPO", DEFAULT_REPO))
    parser.add_argument("--dest", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        path = download_binary(version=args.version, repo=args.repo, dest_dir=args.dest)
        print(f"yappy-stt: installed binary at {path}")
        return 0
    except Exception as exc:
        print(f"yappy-stt: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
