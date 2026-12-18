# SPDX-License-Identifier: Apache-2.0
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import parity
else:
    import parity


def _clip(path, *, fps=24, count=2, perturb=False, tone=None):
    # A lossless 16x16 clip with one optional chroma error in frame 1.
    pixels = bytearray([128]) * (384 * count)
    if perturb:
        pixels[384 + 256] += 5
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p",
        "-s", "16x16", "-r", str(fps), "-i", "-",
    ]  # fmt: skip
    if tone:
        cmd.extend(["-f", "lavfi", "-i", f"sine=f={tone}:d=0.08", "-c:a", "aac"])
    subprocess.run(
        cmd + ["-c:v", "libx264", "-qp", "0", "-threads", "1", str(path)],
        input=pixels,
        check=True,
    )


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Needs FFmpeg")
class TestParity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref = Path(tmp.name) / "reference"
        self.ref.mkdir()
        self.cand = Path(tmp.name) / "candidate"

    def test_exact_and_missing(self):
        (self.ref / "inputs").mkdir()
        for name in parity._FILES:
            (self.ref / name).write_bytes(b"test")
        _clip(self.ref / "input.mp4")
        for name in parity._VIDEOS[1:]:
            shutil.copy(self.ref / "input.mp4", self.ref / name)
        shutil.copytree(self.ref, self.cand)
        result = parity.compare(self.ref, self.cand)
        self.assertTrue(result["passed"], result)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["videos"]["result.mp4"]["psnr_db"], "inf")
        (self.cand / "inputs/prompt.txt").write_bytes(b"changed")
        (self.cand / "inputs/head_ref_padded.png").unlink()
        (self.cand / "result.mp4").unlink()
        result = parity.compare(self.ref, self.cand)
        self.assertFalse(result["passed"])
        self.assertFalse(result["files"]["inputs/prompt.txt"]["passed"])
        self.assertFalse(result["files"]["inputs/head_ref_padded.png"]["passed"])
        self.assertFalse(result["videos"]["result.mp4"]["passed"])

    def test_one_chroma_sample(self):
        a, b = self.ref / "a.mp4", self.ref / "b.mp4"
        _clip(a)
        _clip(b, perturb=True)
        metrics = parity._compare_video(a, b)
        self.assertFalse(metrics["passed"])
        self.assertEqual(metrics["different_frames"], 1)
        self.assertEqual(metrics["first_different_frame"], 1)
        self.assertEqual(metrics["max_abs"], 5)
        self.assertEqual(metrics["mae"], 5 / 768)
        self.assertAlmostEqual(metrics["psnr_db"], 10 * math.log10(255**2 * 768 / 25))

    def test_frame_count_fps_and_audio_mismatch(self):
        a, b = self.ref / "a.mp4", self.ref / "b.mp4"
        _clip(a, tone=440)
        for changes in ({"count": 1}, {"fps": 25}, {"tone": 880}):
            with self.subTest(changes):
                _clip(b, **{"tone": 440, **changes})
                result = parity._compare_video(a, b)
                self.assertFalse(result["passed"])
                if "tone" in changes:
                    self.assertEqual(result["different_frames"], 0)
                    self.assertFalse(result["audio_equal"])
                else:
                    self.assertIn("error", result)


if __name__ == "__main__":
    unittest.main()
