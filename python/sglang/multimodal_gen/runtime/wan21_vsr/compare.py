"""Strict same-mode trace/RGB/media comparison; nonzero exit on any mismatch."""

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def records(directory):
    result = {}
    for line in (Path(directory) / "trace.jsonl").read_text().splitlines():
        value = json.loads(line)
        key = (value["name"], value["index"])
        if key in result:
            raise ValueError(
                f"Duplicate trace event {key}; use a fresh trace directory"
            )
        result[key] = value["data"]
    return result


def ssim_rgb(a, b):
    """RGB mean SSIM: 11x11 Gaussian sigma=1.5, population variance, valid crop."""
    import cv2

    cv2.setNumThreads(1)
    window = min(11, a.shape[0], a.shape[1])
    window -= 1 - window % 2
    border = window // 2
    total = 0.0
    for channel in range(3):
        x, y = a[..., channel].astype(np.float64), b[..., channel].astype(np.float64)

        def blur(z):
            return cv2.GaussianBlur(z, (window, window), 1.5)

        ux, uy = blur(x), blur(y)
        vx, vy, vxy = (
            blur(x * x) - ux * ux,
            blur(y * y) - uy * uy,
            blur(x * y) - ux * uy,
        )
        score = ((2 * ux * uy + 6.5025) * (2 * vxy + 58.5225)) / (
            (ux * ux + uy * uy + 6.5025) * (vx + vy + 58.5225)
        )
        if border:
            score = score[border:-border, border:-border]
        total += float(score.mean())
    return total / 3


def compare_trace(reference, candidate, *, rgb_hashes=False):
    a, b = records(reference), records(candidate)
    failures = []
    for key in sorted(a.keys() | b.keys()):
        if key not in a or key not in b or a[key] != b[key]:
            failure = dict(event=list(key), reference=a.get(key), candidate=b.get(key))
            filename = f"{key[0]}.{key[1]:04d}.pt"
            ap, bp = Path(reference) / filename, Path(candidate) / filename
            sampled = False
            if not (ap.exists() and bp.exists()):
                filename = f"{key[0]}.{key[1]:04d}.first5.pt"
                ap, bp = Path(reference) / filename, Path(candidate) / filename
                sampled = True
            if ap.exists() and bp.exists():
                import torch

                av = (
                    torch.load(ap, map_location="cpu", weights_only=True)
                    .float()
                    .numpy()
                )
                bv = (
                    torch.load(bp, map_location="cpu", weights_only=True)
                    .float()
                    .numpy()
                )
                if av.shape == bv.shape:
                    delta = np.abs(av - bv)
                    relative = delta / np.maximum(np.abs(av), 1e-6)
                    failure["float_error"] = dict(
                        sampled_first_five_frames=sampled,
                        mae=float(delta.mean(dtype=np.float64)),
                        rmse=float(np.sqrt(np.mean(delta**2, dtype=np.float64))),
                        max_error=float(delta.max()),
                        max_position=list(
                            map(int, np.unravel_index(delta.argmax(), delta.shape))
                        ),
                        relative_percentiles=dict(
                            zip(
                                ["50", "95", "99", "100"],
                                map(float, np.percentile(relative, [50, 95, 99, 100])),
                            )
                        ),
                    )
            failures.append(failure)
    frames = [v for (name, _), v in a.items() if name == "rgb"]
    if not frames:
        failures.append(dict(error="No completed RGB frames in reference"))
    metrics = []
    if frames and (Path(candidate) / "rgb.bin").exists():
        shape = frames[0]["shape"]
        size = int(np.prod(shape))
        with (
            (Path(reference) / "rgb.bin").open("rb") as fa,
            (Path(candidate) / "rgb.bin").open("rb") as fb,
        ):
            for index in range(len(frames)):
                ra, rb = fa.read(size), fb.read(size)
                if len(ra) != size or len(rb) != size:
                    failures.append(
                        dict(frame=index, error="RGB frame count/size mismatch")
                    )
                    break
                delta = np.frombuffer(ra, np.uint8).astype(np.float32) - np.frombuffer(
                    rb, np.uint8
                )
                mse = float(np.mean(delta * delta, dtype=np.float64))
                metrics.append(
                    dict(
                        frame=index,
                        mae=float(np.mean(np.abs(delta), dtype=np.float64)),
                        mse=mse,
                        max_error=float(np.abs(delta).max()),
                        psnr=(10 * math.log10(255**2 / mse) if mse else "inf"),
                        ssim_rgb=(
                            ssim_rgb(
                                np.frombuffer(ra, np.uint8).reshape(shape),
                                np.frombuffer(rb, np.uint8).reshape(shape),
                            )
                            if mse
                            else 1.0
                        ),
                    )
                )
                if rgb_hashes:
                    metrics[-1]["candidate_sha256"] = hashlib.sha256(rb).hexdigest()
            if fa.read(1) or fb.read(1):
                failures.append(dict(error="Unexpected extra RGB data"))
    elif frames:
        failures.append(dict(error="Candidate has no completed RGB stream"))
    return dict(
        pass_exact=not failures and all(row["max_error"] == 0 for row in metrics),
        compared_events=len(a),
        failures=failures,
        rgb_frames=metrics,
    )


def probe(path):
    return json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ]
        )
    )


def media_fields(info):
    keys = (
        "codec_type",
        "codec_name",
        "pix_fmt",
        "width",
        "height",
        "avg_frame_rate",
        "r_frame_rate",
        "nb_read_frames",
        "nb_frames",
        "duration",
        "sample_aspect_ratio",
        "color_range",
        "color_space",
        "color_transfer",
        "color_primaries",
        "sample_rate",
        "channels",
        "channel_layout",
        "side_data_list",
    )
    return [{k: s.get(k) for k in keys} for s in info["streams"]]


def video_hash(path):
    # Per-frame checksums of decoded RGB, including timestamp and frame sequence.
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-pix_fmt",
            "rgb24",
            "-f",
            "framemd5",
            "-",
        ]
    )
    return [x for x in raw.decode().splitlines() if x and not x.startswith("#")]


def rgb_frame_metrics(index, a, b):
    delta = a.astype(np.float32) - b
    mse = float(np.mean(delta * delta, dtype=np.float64))
    return dict(frame=index, mae=float(np.abs(delta).mean(dtype=np.float64)), mse=mse,
                max_error=float(np.abs(delta).max()), psnr=10 * math.log10(255**2 / mse) if mse else "inf",
                ssim_rgb=ssim_rgb(a, b) if mse else 1.0)


def decoded_rgb_metrics(reference, candidate, shape):
    size = int(np.prod(shape))
    errors, processes = [], []
    with tempfile.TemporaryFile() as log:
        try:
            for path in (reference, candidate):
                processes.append(
                    subprocess.Popen(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-threads",
                            "2",
                            "-i",
                            str(path),
                            "-map",
                            "0:v:0",
                            "-an",
                            "-sn",
                            "-threads",
                            "1",
                            "-pix_fmt",
                            "rgb24",
                            "-f",
                            "rawvideo",
                            "pipe:1",
                        ],
                        stdout=subprocess.PIPE,
                        stderr=log,
                    )
                )
            index = 0
            while True:
                a, b = [p.stdout.read(size) for p in processes]
                if not a and not b:
                    break
                if len(a) != size or len(b) != size:
                    raise ValueError("Decoded RGB frame count/size mismatch")
                av = np.frombuffer(a, np.uint8).reshape(shape)
                bv = np.frombuffer(b, np.uint8).reshape(shape)
                errors.append(rgb_frame_metrics(index, av, bv))
                index += 1
            if any(p.wait() != 0 for p in processes):
                log.seek(0)
                raise RuntimeError(log.read().decode(errors="replace"))
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait()
                process.stdout.close()
    return errors


def compare_media(reference, candidate, pixels=False):
    a, b = probe(reference), probe(candidate)
    af, bf = media_fields(a), media_fields(b)
    ah, bh = video_hash(reference), video_hash(candidate)

    def audio_packets(path):
        return json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a",
                    "-show_packets",
                    "-show_data_hash",
                    "sha256",
                    "-show_entries",
                    "packet=pts,dts,duration,size,data_hash",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        ).get("packets", [])

    aa, ba = audio_packets(reference), audio_packets(candidate)
    result = dict(
        pass_exact=af == bf and ah == bh and aa == ba,
        reference=af,
        candidate=bf,
        decoded_frames=len(ah),
        audio_packets_equal=aa == ba,
        audio_packet_counts=[len(aa), len(ba)],
        mismatching_frames=[
            i
            for i in range(max(len(ah), len(bh)))
            if i >= len(ah) or i >= len(bh) or ah[i] != bh[i]
        ],
    )
    if pixels:
        video = next(s for s in af if s["codec_type"] == "video")
        result["rgb_frames"] = decoded_rgb_metrics(
            reference, candidate, (video["height"], video["width"], 3)
        )
    return result


def frame_budget(frames, expected_count):
    """Wan21 lightweight budget, RGB8 on each frame at each delivery boundary."""
    failed = [r["frame"] for r in frames
              if not (r["ssim_rgb"] >= 0.985 and r["max_error"] < 5)]
    return dict(passed=len(frames) == expected_count > 0 and not failed,
                frames=len(frames), failed_frames=failed,
                worst_ssim=min((r["ssim_rgb"] for r in frames), default=None),
                worst_max_error=max((r["max_error"] for r in frames), default=None))


def frame_timing(path):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
           "-show_entries", "stream=time_base:frame=pts,duration,pkt_duration",
           "-of", "json", str(path)]
    return json.loads(subprocess.check_output(cmd))


def compare_light(reference_dir, candidate_dir, case):
    """Require both pixel boundaries, identical media structure and identical timestamps."""
    paths = [Path(p) / f"{case}.mp4" for p in (reference_dir, candidate_dir)]
    dirs = [Path(p) / "trace" / case for p in (reference_dir, candidate_dir)]
    trace = compare_trace(*dirs, rgb_hashes=True)
    media = compare_media(*paths, pixels=True)
    before, after = [records(p) for p in dirs]
    rgb = [k for k in before if k[0] == "rgb"]
    tap_structure = (before.keys() == after.keys() and all(
        before[k]["shape"] == after[k].get("shape")
        and before[k]["dtype"] == after[k].get("dtype")
        for k in rgb))
    tap_structure &= all("error" not in failure for failure in trace["failures"])
    tap_structure &= all(not isinstance(v, dict) or v.get("finite", True) for v in after.values())
    count = media["decoded_frames"]
    stages = dict(pre_encode=frame_budget(trace["rgb_frames"], count),
                  delivered=frame_budget(media["rgb_frames"], count))
    structure = (media["reference"] == media["candidate"] and media["audio_packets_equal"]
                 and frame_timing(paths[0]) == frame_timing(paths[1]) and tap_structure
                 and len(rgb) == count)
    hashes = []
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        hashes.append(digest.hexdigest())
    return dict(passed=structure and all(v["passed"] for v in stages.values()),
                reference_mp4_sha256=hashes[0], candidate_mp4_sha256=hashes[1],
                structure_exact=structure, **stages, trace=trace, media=media)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference")
    p.add_argument("candidate")
    p.add_argument("--output", required=True)
    p.add_argument("--media", action="store_true")
    p.add_argument("--media-pixels", action="store_true")
    p.add_argument("--light-case", metavar="CASE",
                   help="Compare CASE.mp4 and trace/CASE in two run directories")
    args = p.parse_args()
    if args.light_case:
        result = compare_light(args.reference, args.candidate, args.light_case)
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in ("passed", "structure_exact", "pre_encode", "delivered")}))
        return int(not result["passed"])
    result = (
        compare_media(args.reference, args.candidate, pixels=args.media_pixels)
        if args.media
        else compare_trace(args.reference, args.candidate)
    )
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k in ("pass_exact", "compared_events", "decoded_frames")
            }
        )
    )
    return 0 if result["pass_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
