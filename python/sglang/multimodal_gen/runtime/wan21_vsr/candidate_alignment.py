"""Post-request RGB and media alignment for candidate timing runs."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .compare import compare_media, frame_budget, frame_timing, records, rgb_frame_metrics


CAPTURE_DIR = "VSR21_BENCHMARK_CAPTURE_DIR"


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frame_bytes(path, count, size):
    with path.open("rb") as stream:
        for i in range(count):
            raw = stream.read(size)
            if len(raw) != size:
                raise ValueError(f"Incomplete RGB frame {i} in {path}")
            yield raw
        if stream.read(1):
            raise ValueError(f"Unexpected extra RGB data in {path}")


class CandidateQualityAudit:
    def __init__(self, output, reference):
        self.output = output
        self.reference_video = reference / "full.mp4"
        trace_dir = reference / "trace" / "full"
        self.reference_rgb = trace_dir / "rgb.bin"
        self.quality_path = output.parent / "quality" / "alignment.json"
        self.quality = q = json.loads(self.quality_path.read_text())
        self.reference_hash = file_digest(self.reference_video)
        if q["reference_mp4_sha256"] != self.reference_hash:
            raise ValueError("Candidate quality report uses a different frozen MP4")
        reference_taps = records(trace_dir)
        self.frames = sum(key[0] == "rgb" for key in reference_taps)
        if self.frames == 0:
            raise ValueError("Missing frozen RGB frames")
        self.shape = tuple(reference_taps["rgb", 0]["shape"])
        if len(self.shape) != 3 or self.shape[-1] != 3 or min(self.shape) <= 0:
            raise ValueError(f"Invalid frozen RGB24 shape {self.shape}")
        self.size = int(np.prod(self.shape))
        self.expected = []
        for key, section in (("trace", "pre_encode"), ("media", "delivered")):
            rows = q[key]["rgb_frames"]
            if ([r["frame"] for r in rows] != list(range(self.frames))
                    or frame_budget(rows, self.frames) != q[section]):
                raise ValueError(f"Incomplete or inconsistent candidate {section} metrics")
        for i, raw in enumerate(frame_bytes(self.reference_rgb, self.frames, self.size)):
            tap = reference_taps["rgb", i]
            if (tuple(tap["shape"]) != self.shape or tap["dtype"] != "uint8"
                    or hashlib.sha256(raw).hexdigest() != tap["sha256"]):
                raise ValueError(f"Frozen RGB differs from its trace at frame {i}")
            self.expected.append(q["trace"]["rgb_frames"][i]["candidate_sha256"])
        if shutil.disk_usage("/dev/shm").free < self.frames * self.size:
            raise ValueError(f"Need {self.frames * self.size} free bytes in /dev/shm for one RGB clip")
        self.spool = tempfile.TemporaryDirectory(prefix="wan21-candidate-", dir="/dev/shm")
        self.directory = Path(self.spool.name)
        self.previous_capture = os.environ.get(CAPTURE_DIR)
        os.environ[CAPTURE_DIR] = str(self.directory)

    def begin(self, name):
        self.current = self.directory / name
        self.current.mkdir()
        (self.directory / "active").symlink_to(self.current, target_is_directory=True)

    def release(self):
        (self.directory / "active").unlink(missing_ok=True)
        shutil.rmtree(self.current)

    def close(self):
        if self.previous_capture is None:
            os.environ.pop(CAPTURE_DIR, None)
        else:
            os.environ[CAPTURE_DIR] = self.previous_capture
        self.spool.cleanup()

    def verify(self, name):
        video = self.output / f"{name}.mp4"
        rgb = self.current / "rgb.bin"
        if json.loads((self.current / "closed.json").read_text()) != {
            "frames": self.frames, "shape": list(self.shape)
        }:
            raise ValueError(f"Incomplete pre-encode capture for {name}")
        actual_hashes = [hashlib.sha256(raw).hexdigest() for raw in frame_bytes(rgb, self.frames, self.size)]
        digest = file_digest(video)
        same_rgb = actual_hashes == self.expected
        same_mp4 = digest == self.quality["candidate_mp4_sha256"]
        if same_rgb and same_mp4:
            method = "reused_quality_report"
            before = self.quality["trace"]["rgb_frames"]
            media = self.quality["media"]
        else:
            method = "recomputed"
            before = []
            for i, (a, b) in enumerate(zip(frame_bytes(self.reference_rgb, self.frames, self.size),
                                           frame_bytes(rgb, self.frames, self.size), strict=True)):
                row = rgb_frame_metrics(i, np.frombuffer(a, np.uint8).reshape(self.shape),
                                        np.frombuffer(b, np.uint8).reshape(self.shape))
                row["candidate_sha256"] = actual_hashes[i]
                before.append(row)
            media = compare_media(self.reference_video, video, pixels=True)
        # Timed runs capture the two pixel boundaries only. The source quality
        # report separately checks model trace structure (including DiT steps).
        pts_match = (same_mp4 and self.quality["structure_exact"]
                     or frame_timing(self.reference_video) == frame_timing(video))
        structure = (media["reference"] == media["candidate"] and media["audio_packets_equal"]
                     and media["decoded_frames"] == self.frames and pts_match)
        pre, delivered = frame_budget(before, self.frames), frame_budget(media["rgb_frames"], self.frames)
        report = dict(case=name, method=method, candidate_pre_encode_exact=same_rgb,
                      candidate_mp4_exact=same_mp4, reference_mp4_sha256=self.reference_hash,
                      candidate_mp4_sha256=digest, structure_exact=structure,
                      passed=structure and pre["passed"] and delivered["passed"],
                      pre_encode=pre, delivered=delivered, trace={"rgb_frames": before}, media=media)
        filename = f"{name}.alignment.json"
        (self.output / filename).write_text(json.dumps(report, indent=2) + "\n")
        return dict(candidate_alignment_report=filename, candidate_alignment_method=method,
                    candidate_quality_passed=report["passed"], candidate_pre_encode_exact=same_rgb,
                    candidate_mp4_exact=same_mp4, mp4_sha256=digest,
                    pre_encode_frames_verified=pre["frames"], delivered_frames_verified=delivered["frames"])
