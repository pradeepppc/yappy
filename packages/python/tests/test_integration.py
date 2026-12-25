from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yappy_stt import Yappy, YappyError

REPO_ROOT = Path(__file__).resolve().parents[3]


def _find_real_binary() -> str | None:
    exe = "yappy.exe" if sys.platform == "win32" else "yappy"
    candidates = [
        os.environ.get("YAPPY_BIN"),
        str(REPO_ROOT / "target" / "release" / exe),
        str(REPO_ROOT / "target" / "debug" / exe),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return None


class TestYappyPythonIntegration(unittest.TestCase):
    def test_stream_stop_event_cancels_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "slow-yappy"
            bin_path.write_text(
                f"#!{sys.executable}\n"
                "import json, time\n"
                'print(json.dumps({"type": "partial", "text": "talking", "start_ms": 0, "end_ms": 300, "model": "moonshine-tiny"}), flush=True)\n'
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            bin_path.chmod(bin_path.stat().st_mode | stat.S_IEXEC)

            stop = threading.Event()
            seen = []
            for ev in Yappy(binary_path=str(bin_path)).stream(stop_event=stop):
                seen.append(ev.text)
                stop.set()

            self.assertEqual(seen, ["talking"])

    def test_real_binary_list_models_and_offline_error(self) -> None:
        bin_path = _find_real_binary()
        if not bin_path:
            self.skipTest("real yappy binary not built in this environment")

        with tempfile.TemporaryDirectory() as cache_dir:
            client = Yappy(binary_path=bin_path, cache_dir=cache_dir, offline=True)
            models = client.list_models()
            self.assertEqual([m.name for m in models], ["moonshine-tiny", "moonshine-base"])
            self.assertTrue(all(not m.cached for m in models))

            with self.assertRaises(YappyError):
                client.transcribe_file("nonexistent.wav")

    def test_real_binary_transcribe_wav_end_to_end(self) -> None:
        bin_path = _find_real_binary()
        if not bin_path:
            self.skipTest("real yappy binary not built in this environment")

        client = Yappy(binary_path=bin_path, model="tiny", offline=True)
        models = client.list_models()
        if not any(m.name == "moonshine-tiny" and m.cached for m in models):
            self.skipTest("moonshine-tiny model is not cached locally")

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "speech.wav"
            try:
                res = subprocess.run(
                    ["say", "-o", str(wav), "--data-format=LEI16@16000", "Python SDK integration test passed."],
                    check=False,
                    capture_output=True,
                )
            except FileNotFoundError:
                self.skipTest("macOS `say` not available to synthesize speech WAV")
            if res.returncode != 0:
                self.skipTest("`say` failed to synthesize speech WAV")

            seg = client.transcribe_file(wav)
            self.assertEqual(seg.model, "moonshine-tiny")
            self.assertGreater(seg.inference_ms, 0)
            lower = seg.text.lower()
            self.assertTrue(
                any(word in lower for word in ("python", "integration", "test", "passed")),
                f"unexpected transcript: {seg.text!r}",
            )


if __name__ == "__main__":
    unittest.main()
