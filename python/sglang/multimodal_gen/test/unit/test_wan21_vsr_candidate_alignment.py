"""CPU end-to-end checks for the candidate timing driver's two RGB boundaries."""

import hashlib
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sglang.multimodal_gen.runtime.wan21_vsr import api, compare, trace, verify_suite


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires FFmpeg")
def test_candidate_timing_reuses_only_a_matching_pair_and_finishes_on_pixel_drift(tmp_path, monkeypatch):
    monkeypatch.delenv("VSR21_BENCHMARK_RGB_QUALITY", raising=False)
    reference, quality, output = [tmp_path / name for name in ("reference", "quality", "native")]
    frames = np.full((3, 16, 16, 3), 127, dtype=np.uint8)

    def video(path, data):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", "16x16", "-r", "24", "-i", "-", "-c:v", "libx264", "-threads", "1",
                        "-pix_fmt", "yuv420p", str(path)], input=data.tobytes(), check=True)

    for base in (reference, quality):
        folder = base / "trace" / "full"
        folder.mkdir(parents=True)
        (folder / "rgb.bin").write_bytes(frames.tobytes())
        (folder / "trace.jsonl").write_text("".join(json.dumps(dict(name="rgb", index=i, data=dict(
            shape=list(frame.shape), dtype="uint8", sha256=hashlib.sha256(frame).hexdigest()))) + "\n"
            for i, frame in enumerate(frames)))
    video(reference / "full.mp4", frames)
    shutil.copyfile(reference / "full.mp4", quality / "full.mp4")
    approved = compare.compare_light(reference, quality, "full")
    (quality / "alignment.json").write_text(json.dumps(approved))

    class Writer:
        width = height = 16

        def __init__(self):
            self.frames_written = 0
            self._proc = True

        def write(self, frame):
            self.frames_written += 1

        def close(self):
            self._proc = None

    class Worker:
        def __init__(self, *args):
            self.model = SimpleNamespace(VideoWriterFfmpeg=Writer)
            assert trace.install(self.model) is None

        def restore(self, source, destination, request_id, **kwargs):
            pixels = frames.copy()
            if request_id == "benchmark_0":
                pixels[-1] += 12
            writer = self.model.VideoWriterFfmpeg()
            for frame in pixels:
                writer.write(frame)
            writer.close()
            if request_id == "benchmark_1":
                video(destination, frames - 20)
            else:
                shutil.copyfile(reference / "full.mp4", destination)

        def close(self):
            pass

    monkeypatch.setattr(api, "Wan21VSR", Worker)
    monkeypatch.setattr(sys, "argv", ["verify_suite.py", "native", "--cases", "benchmark", "--no-trace",
                                     "--output", str(output), "--candidate-quality-reference", str(reference)])
    assert verify_suite.main() == 0
    rows = json.loads((output / "results.json").read_text())
    expected = [(True, True), (False, True), (True, False), (True, True)]
    assert [(r["candidate_pre_encode_exact"], r["candidate_mp4_exact"]) for r in rows] == expected
    for r, (rgb_same, mp4_same) in zip(rows, expected, strict=True):
        report = json.loads((output / r["candidate_alignment_report"]).read_text())
        assert report["passed"] == r["candidate_quality_passed"] == (rgb_same and mp4_same)
        assert report["method"] == ("reused_quality_report" if rgb_same and mp4_same else "recomputed")
        assert r["pre_encode_frames_verified"] == r["delivered_frames_verified"] == len(frames)
        assert [f["frame"] for f in report["trace"]["rgb_frames"]] == list(range(len(frames)))
        assert all(len(f["candidate_sha256"]) == 64 for f in report["trace"]["rgb_frames"])
        assert report["pre_encode"]["passed"] == rgb_same
        assert report["delivered"]["passed"] == mp4_same
    assert json.loads((output / "benchmark.json").read_text())["repeats"] == 3
