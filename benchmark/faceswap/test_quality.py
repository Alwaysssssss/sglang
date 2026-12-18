# SPDX-License-Identifier: Apache-2.0

import importlib.util
import io
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import quality
else:
    import quality


def _clip(path, ys, *, uv=128, fps=24, tone=None):
    pixels = b"".join(bytes([y]) * 256 + bytes([uv]) * 128 for y in ys)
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


class QualityLimits(unittest.TestCase):
    def test_predictive_profiles_require_strict_mean_ssim(self):
        parity = {
            "passed": False,
            "files": {},
            "videos": {
                "result.mp4": {"passed": False, "audio_equal": True, "reference": {}}
            },
        }
        with (
            patch.object(
                quality.parity, "compare", side_effect=lambda *_: deepcopy(parity)
            ),
            patch.object(quality, "_measure") as measure,
            tempfile.TemporaryDirectory() as tmp,
        ):
            candidate = Path(tmp)
            metrics = candidate / "metrics.json"
            for profile in ("fast", "faster"):
                metrics.write_text(json.dumps({"denoise": {"profile": profile}}))
                for value, passed in (
                    (0.989999, False),
                    (0.99, False),
                    (math.nextafter(0.99, 1), True),
                ):
                    measure.return_value = (
                        dict(quality.DEFAULT_THRESHOLDS, y_ssim=value),
                        [],
                    )
                    result = quality.compare(".", candidate)
                    self.assertEqual(result["passed"], passed)
                    self.assertEqual(result["thresholds"]["y_ssim"], 0.99)
                    self.assertEqual(result["strict_minimums"], ["y_ssim"])
                measure.return_value = (dict(quality.DEFAULT_THRESHOLDS), [])
                self.assertFalse(
                    quality.compare(".", candidate, {"y_ssim": 0.98})["passed"]
                )
                metrics.write_text(
                    json.dumps({"execution": {"denoise_profile": profile}})
                )
                self.assertFalse(quality.compare(".", candidate)["passed"])
            for profile in ("exact", "full"):
                metrics.write_text(json.dumps({"denoise": {"profile": profile}}))
                self.assertTrue(quality.compare(".", candidate)["passed"])

    def test_invalid_limits(self):
        for bad in (math.nan, -0.1, math.inf, 1.1):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                quality.compare(".", ".", {"y_ssim": bad})
        with self.assertRaises(ValueError):
            quality.compare(".", ".", {"misspelled_key": 1})

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
    def test_ssim_signed_covariance_and_no_overflow(self):
        import numpy as np

        a = np.full((8, 8), 255, np.uint8)
        a[::2] = 0
        variance = (255 / 2) ** 2
        c2 = (0.03 * 255) ** 2
        expected = (c2 - 2 * variance) / (c2 + 2 * variance)
        self.assertAlmostEqual(quality._ssim(a, 255 - a), expected)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
    def test_off_grid_patch_and_accumulator_range(self):
        import numpy as np

        squared = np.zeros((96, 128), dtype=np.int32)
        squared[17:81, 43:107] = 13**2
        self.assertEqual(quality._worst_patch(squared), (13.0, [43, 17, 64, 64]))
        full = np.full((576, 1024), 255**2, dtype=np.int32)
        self.assertEqual(quality._worst_patch(full)[0], 255.0)


@unittest.skipUnless(
    shutil.which("ffmpeg")
    and shutil.which("ffprobe")
    and importlib.util.find_spec("numpy"),
    "Requires FFmpeg and NumPy",
)
class TestQuality(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref = Path(tmp.name) / "ref"
        self.cand = Path(tmp.name) / "cand"
        (self.ref / "inputs").mkdir(parents=True)
        for name in quality.parity._FILES:
            (self.ref / name).write_bytes(b"test")
        _clip(self.ref / "input.mp4", [128, 128])
        for name in quality.parity._VIDEOS[1:]:
            shutil.copy(self.ref / "input.mp4", self.ref / name)
        shutil.copytree(self.ref, self.cand)

    def test_exact_and_small_loss(self):
        exact = quality.compare(self.ref, self.cand)
        self.assertTrue(exact["passed"] and exact["strict_passed"], exact)
        self.assertEqual(exact["summary"]["y_psnr_db"], "inf")
        self.assertEqual(exact["summary"]["y_ssim"], 1.0)
        json.dumps(exact, allow_nan=False)
        _clip(self.cand / "result.mp4", [128, 129])
        result = quality.compare(self.ref, self.cand)
        self.assertTrue(result["passed"], result)
        self.assertFalse(result["strict_passed"])
        score = result["summary"]
        self.assertAlmostEqual(score["y_psnr_db"], 10 * math.log10(255**2 / 0.5))
        self.assertAlmostEqual(score["worst_frame_y_psnr_db"], 20 * math.log10(255))
        self.assertEqual(score["y_mae"], 0.5)
        self.assertEqual(score["temporal_y_mae"], 1.0)
        self.assertEqual(score["worst_psnr_frame"], 1)
        self.assertEqual(score["worst_ssim_frame"], 1)
        self.assertEqual(score["worst_patch_xywh"], [0, 0, 16, 16])
        c1 = (0.01 * 255) ** 2
        ssim = (2 * 128 * 129 + c1) / (128**2 + 129**2 + c1)
        self.assertAlmostEqual(score["y_ssim"], (1 + ssim) / 2)
        self.assertEqual(len(result["videos"]["result.mp4"]["per_frame"]), 2)

    def test_flicker_and_chroma(self):
        _clip(self.cand / "result.mp4", [127, 129], uv=130)
        result = quality.compare(self.ref, self.cand)
        self.assertFalse(result["passed"])
        self.assertEqual(result["summary"]["temporal_y_mae"], 2.0)
        self.assertEqual(result["summary"]["uv_mae"], 2.0)
        self.assertEqual(len(result["errors"]), 2)
        output = self.cand / "report.json"
        with redirect_stdout(io.StringIO()):
            status = quality.main(
                [
                    str(self.ref),
                    str(self.cand),
                    "--max-uv-mae",
                    "2",
                    "--max-temporal-y-mae",
                    "2",
                    "--output",
                    str(output),
                ]
            )
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(output.read_text())["thresholds"]["uv_mae"], 2.0)

    def test_metadata_and_inputs_remain_strict(self):
        (self.cand / "inputs/prompt.txt").write_bytes(b"modified")
        _clip(self.cand / "input.mp4", [128, 129])
        _clip(self.cand / "result.mp4", [128, 128], fps=25)
        _clip(self.cand / "headswap_24fps.mp4", [128, 128], tone=440)
        (self.cand / "guide.mp4").unlink()
        with patch.object(quality, "_measure", side_effect=AssertionError):
            result = quality.compare(self.ref, self.cand)
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["errors"]), 5)
        self.assertFalse(result["summary"])

    def test_only_intermediate_audio_content_may_change(self):
        _clip(self.ref / "headswap_24fps.mp4", [128, 128], tone=440)
        _clip(self.cand / "headswap_24fps.mp4", [128, 128], tone=880)
        result = quality.compare(self.ref, self.cand)
        self.assertTrue(result["passed"], result)
        self.assertFalse(result["strict_passed"])
        self.assertFalse(result["videos"]["headswap_24fps.mp4"]["audio_equal"])
        for folder in (self.ref, self.cand):
            shutil.copy(folder / "headswap_24fps.mp4", folder / "result.mp4")
        result = quality.compare(self.ref, self.cand)
        self.assertFalse(result["passed"])
        self.assertIn("result.mp4: Audio mismatch", result["errors"])


if __name__ == "__main__":
    unittest.main()
