import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yappy_stt
from yappy_stt import FinalEvent, PartialEvent, Yappy, YappyError


def _make_mock_bin(tmpdir: str, body: str) -> str:
    path = Path(tmpdir) / "mock-yappy"
    path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


class TestYappyPythonSdk(unittest.TestCase):
    def test_listen_with_partials_and_top_level_kwargs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = _make_mock_bin(
                tmp,
                """
import json
print(json.dumps({"type": "partial", "text": "hello", "start_ms": 0, "end_ms": 300, "model": "moonshine-tiny"}))
print(json.dumps({"type": "final", "text": "hello world", "start_ms": 0, "end_ms": 900, "model": "moonshine-tiny", "inference_ms": 140}))
""",
            )
            partials = []
            seg = yappy_stt.listen(
                binary_path=bin_path,
                model="tiny",
                on_partial=lambda ev: partials.append(ev.text),
            )
            self.assertEqual(partials, ["hello"])
            self.assertEqual(seg.text, "hello world")
            self.assertEqual(seg.inference_ms, 140)

    def test_stream_yields_partial_and_final(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = _make_mock_bin(
                tmp,
                """
import json
print(json.dumps({"type": "partial", "text": "run", "start_ms": 0, "end_ms": 200, "model": "moonshine-tiny"}))
print(json.dumps({"type": "final", "text": "run tests", "start_ms": 0, "end_ms": 700, "model": "moonshine-tiny", "inference_ms": 95}))
""",
            )
            events = list(yappy_stt.stream(binary_path=bin_path))
            self.assertEqual(len(events), 2)
            self.assertIsInstance(events[0], PartialEvent)
            self.assertIsInstance(events[1], FinalEvent)
            self.assertEqual(events[1].text, "run tests")

    def test_transcribe_file_and_missing_binary_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ok_bin = _make_mock_bin(
                tmp,
                """
import json, sys
assert sys.argv[1] == "file" and sys.argv[-2] == "--" and sys.argv[-1] == "-clip.wav"
print(json.dumps({"text": "ok", "start_ms": 0, "end_ms": 500, "model": "moonshine-tiny", "inference_ms": 80}))
""",
            )
            seg = Yappy(binary_path=ok_bin).transcribe_file("-clip.wav")
            self.assertEqual(seg.text, "ok")

            with self.assertRaises(YappyError):
                Yappy(binary_path="/nonexistent/yappy-missing").listen()
            with self.assertRaises(YappyError):
                Yappy(binary_path="/nonexistent/yappy-missing").transcribe_file("clip.wav")


if __name__ == "__main__":
    unittest.main()
