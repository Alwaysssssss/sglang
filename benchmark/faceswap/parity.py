# SPDX-License-Identifier: Apache-2.0
"""Compare two flat faceswap output directories. Exit 1 on any discrepancy."""

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

_FILES = ("inputs/prompt.txt", "inputs/face_details.txt", "inputs/head_ref_padded.png")
_VIDEOS = ("input.mp4", "guide.mp4", "headswap_24fps.mp4", "result.mp4")
ARTIFACTS = (*_FILES, *_VIDEOS)
_FFMPEG = ["ffmpeg", "-nostdin", "-v", "error", "-xerror"]


def _file_hash(path):
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Empty file: {path}")
    return hashlib.sha256(data).hexdigest()


def _probe(path):
    # Decode timestamps, since equal average FPS and frame counts can mask a
    # shifted or partially duplicated timeline. Ignore MP4 tags and file paths.
    if not path.is_file():
        raise FileNotFoundError(path)
    entries = (
        "stream=codec_type,width,height,pix_fmt,color_range,color_space,color_transfer,"
        "color_primaries,sample_aspect_ratio,chroma_location,"
        "avg_frame_rate,time_base,duration_ts,sample_rate,channels,channel_layout"
        ":frame=media_type,best_effort_timestamp"
    )
    cmd = [
        "ffprobe", "-v", "error", "-threads", "2", "-show_entries", entries,
        "-of", "json", str(path),
    ]  # fmt: skip
    doc = json.loads(subprocess.check_output(cmd))
    streams = doc["streams"]
    (video,) = [s for s in streams if s["codec_type"] == "video"]
    audio = [s for s in streams if s["codec_type"] == "audio"]
    if len(audio) > 1 or video["pix_fmt"] != "yuv420p":
        raise ValueError(f"Expected YUV420P with at most one audio stream: {path}")
    for stream in [video, *audio]:
        timestamps = [
            frame["best_effort_timestamp"]
            for frame in doc["frames"]
            if frame["media_type"] == stream["codec_type"]
        ]
        if not timestamps:
            raise ValueError(f"Empty {stream['codec_type']} stream: {path}")
        stream["frames"] = len(timestamps)
        raw = json.dumps(timestamps).encode()
        stream["pts_sha256"] = hashlib.sha256(raw).hexdigest()
    if audio:
        cmd = _FFMPEG + [
            "-i", str(path), "-map", "0:a:0", "-c:a", "pcm_f32le",
            "-f", "hash", "-hash", "sha256", "-",
        ]  # fmt: skip
        audio[0]["pcm_hash"] = subprocess.check_output(cmd, text=True).strip()
    return video, audio


def _pixel_diff(reference, candidate, video):
    """Accumulate exact errors over all native 8-bit Y, U and V samples."""
    # Timestamps have already been compared. Pair frames strictly by index,
    # without FPS conversion or repeating the shorter video's final frame.
    graph = (
        "[0:v:0]settb=1/24,setpts=N[a];[1:v:0]settb=1/24,setpts=N[b];"
        "[a][b]blend=all_mode=difference:shortest=1"
    )
    cmd = _FFMPEG + [
        "-threads", "2", "-i", str(reference), "-threads", "2", "-i", str(candidate),
        "-filter_complex_threads", "2", "-filter_complex", graph, "-an", "-vsync", "0",
        "-pix_fmt", "yuv420p", "-f", "rawvideo", "-threads", "1", "-",
    ]  # fmt: skip
    w, h = video["width"], video["height"]
    frame_size = w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2)
    zero = bytes(frame_size)
    histogram = Counter()
    changed = []
    count = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while frame := proc.stdout.read(frame_size):
            if len(frame) != frame_size:
                raise ValueError("Incomplete frame from FFmpeg")
            if frame != zero:
                changed.append(count)
                histogram.update(frame)
            count += 1
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    if count != video["frames"]:
        raise ValueError(f"Compared {count} frames, expected {video['frames']}")
    samples = count * frame_size
    sse = sum(x * x * n for x, n in histogram.items())
    return {
        "frames": count,
        "different_frames": len(changed),
        "first_different_frame": changed[0] if changed else None,
        "max_abs": max(histogram, default=0),
        "mae": sum(x * n for x, n in histogram.items()) / samples,
        "psnr_db": 10 * math.log10(255**2 * samples / sse) if sse else "inf",
    }


def _compare_video(reference, candidate):
    expected, ref_audio = _probe(reference)
    actual, audio = _probe(candidate)
    report = {
        "reference": expected,
        "candidate": actual,
        "audio_equal": ref_audio == audio,
        "reference_audio": ref_audio,
        "candidate_audio": audio,
        "passed": False,
    }
    if expected != actual:
        report["error"] = "Video geometry, frame count, timing or color mismatch"
        return report
    report.update(_pixel_diff(reference, candidate, expected))
    report["passed"] = report["audio_equal"] and report["different_frames"] == 0
    return report


def compare(reference: Path, candidate: Path) -> dict:
    """Return JSON-serializable, strict per-artifact parity results."""
    files, videos = {}, {}
    for name in ARTIFACTS:
        a, b = Path(reference) / name, Path(candidate) / name
        group = files if name in _FILES else videos
        try:
            if name in _FILES:
                expected, actual = _file_hash(a), _file_hash(b)
                group[name] = {
                    "reference_sha256": expected,
                    "candidate_sha256": actual,
                    "passed": expected == actual,
                }
            else:
                group[name] = _compare_video(a, b)
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as exc:
            group[name] = {"passed": False, "error": str(exc)}
    return {
        "passed": all(v["passed"] for v in (*files.values(), *videos.values())),
        "files": files,
        "videos": videos,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
