from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Iterator, List, Optional

from .types import FinalEvent, ModelInfo, ModelKind, PartialEvent, StreamEvent, TranscriptSegment

_CLIENT_KWARGS = frozenset({"binary_path", "model", "offline", "threads", "cache_dir"})
_MAX_STDERR_CHARS = 16 * 1024


class YappyError(RuntimeError):
    """Raised when the underlying `yappy` binary fails or cannot be launched."""


def resolve_binary(binary_path: Optional[str] = None) -> str:
    """Resolve the `yappy` executable path.

    Order: explicit `binary_path` -> `YAPPY_BIN` env -> bundled `bin/yappy` -> PATH.
    """
    if binary_path:
        return binary_path
    env_bin = os.environ.get("YAPPY_BIN")
    if env_bin:
        return env_bin

    exe = "yappy.exe" if sys.platform in ("win32", "cygwin") else "yappy"
    bundled = Path(__file__).resolve().parent / "bin" / exe
    if bundled.is_file():
        return str(bundled)
    return exe


def _spawn(args: List[str], env: dict[str, str]) -> subprocess.Popen[str]:
    try:
        return subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
    except OSError as exc:
        raise YappyError(f"failed to start yappy binary '{args[0]}': {exc}") from exc


def _start_stderr_drain(
    proc: subprocess.Popen[str],
) -> tuple[threading.Thread, List[str], threading.Lock]:
    """Continuously drain stderr in a daemon thread to avoid OS pipe buffer deadlocks."""
    chunks: List[str] = []
    lock = threading.Lock()
    size = [0]

    def _reader() -> None:
        if proc.stderr is None:
            return
        try:
            while True:
                data = proc.stderr.read(4096)
                if not data:
                    break
                with lock:
                    chunks.append(data)
                    size[0] += len(data)
                    while size[0] > _MAX_STDERR_CHARS and len(chunks) > 1:
                        removed = chunks.pop(0)
                        size[0] -= len(removed)
        except (OSError, ValueError):
            pass

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    return t, chunks, lock


def _terminate_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        try:
            if sys.platform == "win32":
                proc.terminate()
            else:
                proc.send_signal(signal.SIGINT)
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=1.0)
        except OSError:
            pass


def _close_pipes(proc: subprocess.Popen[str]) -> None:
    for pipe in (proc.stdout, proc.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except OSError:
                pass


def _parse_json_line(line: str) -> Optional[dict[str, Any]]:
    stripped = line.strip()
    if not stripped:
        return None
    try:
        data = json.loads(stripped)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _to_segment(data: dict[str, Any], default_model: str) -> TranscriptSegment:
    return TranscriptSegment(
        text=str(data.get("text", "")),
        start_ms=int(data.get("start_ms", 0)),
        end_ms=int(data.get("end_ms", 0)),
        model=str(data.get("model", default_model)),
        inference_ms=int(data.get("inference_ms", 0)),
    )


class Yappy:
    """Thin Python client for offline, CPU-only English speech-to-text."""

    def __init__(
        self,
        *,
        binary_path: Optional[str] = None,
        model: ModelKind = "tiny",
        offline: bool = False,
        threads: Optional[int] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        self.binary_path = binary_path
        self.model = model
        self.offline = offline
        self.threads = threads
        self.cache_dir = cache_dir

    def _default_model_name(self) -> str:
        return f"moonshine-{self.model}"

    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.cache_dir:
            env["YAPPY_CACHE_DIR"] = self.cache_dir
        return env

    def _common_args(self) -> List[str]:
        args = ["--model", self.model]
        if self.offline:
            args.append("--offline")
        if self.threads is not None:
            args.extend(["--threads", str(self.threads)])
        return args

    def listen(
        self,
        *,
        silence_ms: Optional[int] = None,
        vad_threshold: Optional[float] = None,
        on_partial: Optional[Callable[[PartialEvent], None]] = None,
        partial_ms: Optional[int] = None,
    ) -> TranscriptSegment:
        """Listen for a single utterance, auto-stopping on silence."""
        args = [resolve_binary(self.binary_path), *self._common_args(), "--json"]
        if on_partial is not None:
            args.append("--live")
            if partial_ms is not None:
                args.extend(["--partial-ms", str(partial_ms)])
        if silence_ms is not None:
            args.extend(["--silence-ms", str(silence_ms)])
        if vad_threshold is not None:
            args.extend(["--vad-threshold", str(vad_threshold)])

        proc = _spawn(args, self._env())
        drain_thread, stderr_chunks, stderr_lock = _start_stderr_drain(proc)
        final_seg: Optional[TranscriptSegment] = None
        default_model = self._default_model_name()

        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                data = _parse_json_line(line)
                if not data:
                    continue
                ev_type = data.get("type")
                if ev_type == "partial":
                    if on_partial is not None:
                        on_partial(
                            PartialEvent(
                                text=str(data.get("text", "")),
                                start_ms=int(data.get("start_ms", 0)),
                                end_ms=int(data.get("end_ms", 0)),
                                model=str(data.get("model", default_model)),
                            )
                        )
                elif ev_type == "final" or (ev_type is None and "text" in data):
                    final_seg = _to_segment(data, default_model)

            code = proc.wait()
            drain_thread.join(timeout=1.0)
            if code != 0:
                with stderr_lock:
                    stderr = "".join(stderr_chunks).strip()
                raise YappyError(stderr or f"yappy exited with code {code}")
        finally:
            _terminate_process(proc)
            drain_thread.join(timeout=0.5)
            _close_pipes(proc)

        return final_seg or TranscriptSegment(
            text="",
            start_ms=0,
            end_ms=0,
            model=default_model,
            inference_ms=0,
        )

    def stream(
        self,
        *,
        live: bool = True,
        silence_ms: Optional[int] = None,
        vad_threshold: Optional[float] = None,
        partial_ms: Optional[int] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Iterator[StreamEvent]:
        """Yield live `PartialEvent` and `FinalEvent` objects continuously.

        Pass a `threading.Event` as `stop_event` to cancel streaming cleanly from another thread.
        """
        if stop_event is not None and stop_event.is_set():
            return

        args = [resolve_binary(self.binary_path), *self._common_args(), "--stream", "--json"]
        if live:
            args.append("--live")
            if partial_ms is not None:
                args.extend(["--partial-ms", str(partial_ms)])
        if silence_ms is not None:
            args.extend(["--silence-ms", str(silence_ms)])
        if vad_threshold is not None:
            args.extend(["--vad-threshold", str(vad_threshold)])

        proc = _spawn(args, self._env())
        drain_thread, stderr_chunks, stderr_lock = _start_stderr_drain(proc)
        default_model = self._default_model_name()

        if stop_event is not None:
            def _watcher() -> None:
                while proc.poll() is None:
                    if stop_event.wait(timeout=0.05):
                        _terminate_process(proc)
                        return

            threading.Thread(target=_watcher, daemon=True).start()

        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                data = _parse_json_line(line)
                if not data:
                    continue
                ev_type = data.get("type")
                if ev_type == "partial":
                    yield PartialEvent(
                        text=str(data.get("text", "")),
                        start_ms=int(data.get("start_ms", 0)),
                        end_ms=int(data.get("end_ms", 0)),
                        model=str(data.get("model", default_model)),
                    )
                elif ev_type == "final" or (ev_type is None and "text" in data):
                    seg = _to_segment(data, default_model)
                    yield FinalEvent(
                        text=seg.text,
                        start_ms=seg.start_ms,
                        end_ms=seg.end_ms,
                        model=seg.model,
                        inference_ms=seg.inference_ms,
                    )

            code = proc.wait()
            drain_thread.join(timeout=1.0)
            cancelled = stop_event is not None and stop_event.is_set()
            if code not in (0, 130) and not cancelled:
                with stderr_lock:
                    stderr = "".join(stderr_chunks).strip()
                raise YappyError(stderr or f"yappy exited with code {code}")
        finally:
            _terminate_process(proc)
            drain_thread.join(timeout=0.5)
            _close_pipes(proc)

    def _run_capture(self, args: List[str]) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                args,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=self._env(),
                check=False,
            )
        except OSError as exc:
            raise YappyError(f"failed to start yappy binary '{args[0]}': {exc}") from exc

    def transcribe_file(self, path: str | os.PathLike[str]) -> TranscriptSegment:
        """Transcribe a local WAV audio file offline."""
        args = [
            resolve_binary(self.binary_path),
            "file",
            *self._common_args(),
            "--json",
            "--",
            os.fspath(path),
        ]
        res = self._run_capture(args)
        if res.returncode != 0:
            raise YappyError(res.stderr.strip() or f"yappy file exited with code {res.returncode}")
        data = _parse_json_line(res.stdout)
        default_model = self._default_model_name()
        if not data:
            return TranscriptSegment(
                text="",
                start_ms=0,
                end_ms=0,
                model=default_model,
                inference_ms=0,
            )
        return _to_segment(data, default_model)

    def download_model(self, model: Optional[ModelKind] = None) -> None:
        target = model or self.model
        args = [resolve_binary(self.binary_path), "models", "download", target]
        if self.offline:
            args.append("--offline")
        res = self._run_capture(args)
        if res.returncode != 0:
            raise YappyError(res.stderr.strip() or f"yappy models download exited with code {res.returncode}")

    def list_models(self) -> List[ModelInfo]:
        args = [resolve_binary(self.binary_path), "models", "list"]
        res = self._run_capture(args)
        if res.returncode != 0:
            raise YappyError(res.stderr.strip() or f"yappy models list exited with code {res.returncode}")
        out: List[ModelInfo] = []
        for raw in res.stdout.splitlines():
            parts = raw.strip().split()
            if len(parts) >= 2:
                out.append(ModelInfo(name=parts[0], cached=(" ".join(parts[1:]) == "cached")))
        return out


def _split_kwargs(kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    client_kw = {k: v for k, v in kwargs.items() if k in _CLIENT_KWARGS}
    method_kw = {k: v for k, v in kwargs.items() if k not in _CLIENT_KWARGS}
    return client_kw, method_kw


def listen(**kwargs: Any) -> TranscriptSegment:
    client_kw, method_kw = _split_kwargs(kwargs)
    return Yappy(**client_kw).listen(**method_kw)


def stream(**kwargs: Any) -> Iterator[StreamEvent]:
    client_kw, method_kw = _split_kwargs(kwargs)
    return Yappy(**client_kw).stream(**method_kw)


def transcribe_file(path: str | os.PathLike[str], **kwargs: Any) -> TranscriptSegment:
    return Yappy(**kwargs).transcribe_file(path)
