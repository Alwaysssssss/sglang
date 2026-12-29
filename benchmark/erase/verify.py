# SPDX-License-Identifier: Apache-2.0
"""Compare V3 and SGLang results, including native decoded frames and audio."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

DMD = {"dmd": "database_onlygen_step600", "dmd-try4": "try4_step600"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect(path):
    streams = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-of",
                "json",
                path,
            ]
        )
    )["streams"]
    (video,) = (s for s in streams if s["codec_type"] == "video")
    properties = (
        "codec_name",
        "width",
        "height",
        "pix_fmt",
        "avg_frame_rate",
        "time_base",
        "color_space",
        "color_transfer",
        "color_primaries",
    )
    info = {key: video.get(key) for key in properties}
    info["audio"] = [s["codec_name"] for s in streams if s["codec_type"] == "audio"]
    # Each framehash line includes stream ID, DTS, PTS, duration, size and SHA256.
    # Keep the source bit depth, alpha and audio packets intact.
    frames = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "4",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-vsync",
            "0",
            "-c:v",
            "rawvideo",
            "-threads:v",
            "2",
            "-pix_fmt",
            video["pix_fmt"],
            "-c:a",
            "copy",
            "-f",
            "framehash",
            "-hash",
            "sha256",
            "-",
        ]
    ).splitlines()
    info["video"] = [row for row in frames if row.startswith(b"0,")]
    info["packets"] = [row for row in frames if not row.startswith((b"#", b"0,"))]
    if not info["video"] or len(info["video"]) != int(video["nb_frames"]):
        raise ValueError(f"Decoded frame count mismatch: {path}")
    return info


def ssim(first, second, frames):
    stats = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-nostdin",
            "-threads",
            "4",
            "-i",
            first,
            "-threads",
            "4",
            "-i",
            second,
            "-filter_complex_threads",
            "4",
            "-filter_complex",
            "[0:v][1:v]ssim=stats_file=-:shortest=1",
            "-an",
            "-f",
            "null",
            "-",
        ],
        text=True,
    )
    values = [float(value) for value in re.findall(r"All:([-0-9.]+)", stats)]
    if len(values) != frames or not values:
        raise ValueError(f"SSIM covered {len(values)}/{frames} frames: {second}")
    return {"mean_ssim": sum(values) / len(values), "min_frame_ssim": min(values)}


def compare_media(model, case, first, second, timings=None):
    ref, test = inspect(first), inspect(second)
    a, b = digest(first), digest(second)
    row = {
        "model": model,
        "case": case,
        "frames": len(test["video"]),
        "audio": "+".join(ref["audio"]) or "none",
        "same_video": ref["video"] == test["video"],
        "same_audio": ref["packets"] == test["packets"],
        "same_media": ref == test,
        "same_file": a == b,
        **(timings or {}),
        "origin_sha256": a,
        "sglang_sha256": b,
    }
    if model in DMD:
        # Include native format, timestamps and audio in the acceptance check.
        # FFmpeg's SSIM filter alone could silently truncate a longer input.
        for info in (ref, test):
            info["video"] = [line.rsplit(b",", 1)[0] for line in info["video"]]
        if ref != test:
            raise ValueError(f"{case}: incompatible streams, timestamps or audio")
        row.update(ssim(first, second, row["frames"]))
    return row


def compare(output, model, case):
    folders = [output / f"{prefix}_{model}" / case for prefix in ("origin", "sglang")]
    base, new = (
        json.loads((directory / "run.json").read_text()) for directory in folders
    )
    for key in ("case", "model", "steps", "world_size", "request_seed", "service_seed"):
        if base[key] != new[key]:
            raise ValueError(f"{model}/{case}: inconsistent {key}")
    if model in DMD and (
        base["model"] != model
        or base["case"] != case
        or base["steps"] != 4
        or base["world_size"] != 1
        or base["status"] != "succeeded"
        or new["status"] != "succeeded"
        or base["engine"] != "zuma-wan-eraser"
        or new["engine"] != "sglang-erase"
    ):
        raise ValueError(f"{model}/{case}: wrong DMD reference or replay")
    files = []
    for directory in folders:
        (path,) = directory.glob("result.*")
        files.append(path)
    timings = {
        "origin_s": base["seconds"],
        "sglang_s": new["seconds"],
        "speedup": round(base["seconds"] / new["seconds"], 5),
        "origin_gpu": base["host_gpus"],
        "sglang_gpu": new["host_gpus"],
    }
    return compare_media(model, case, *files, timings=timings)


def compare_clips(output, model, case):
    files = []
    for mode in ("native", "clips"):
        folder = output / "dmd" / mode / DMD[model]
        manifest = json.loads((folder / "manifest.json").read_text())
        (idx,) = (i for i, entry in enumerate(manifest) if entry["sample_id"] == case)
        files.append(folder / f"sample_{idx:06d}.mp4")
    return compare_media(model, case, *files)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument("--model", choices=("wan2.2", "ltx", *DMD))
    p.add_argument(
        "--clips", action="store_true", help="Compare original DMD dataset clips"
    )
    p.add_argument("--cases", help="Comma-separated case numbers, e.g. 01,08")
    p.add_argument("--csv", type=Path)
    args = p.parse_args()
    if args.clips and args.model not in DMD:
        p.error("--clips requires --model dmd or --model dmd-try4")
    compare_case = compare_clips if args.clips else compare
    output = args.root / "output"
    cases = sorted((args.root / "data_online").glob("[0-9][0-9]_*"))
    if args.cases:
        ids = set(args.cases.split(","))
        missing = ids.difference(case.name[:2] for case in cases)
        if missing:
            p.error(f"Missing input cases: {sorted(missing)}")
        cases = [case for case in cases if case.name[:2] in ids]
    rows = []
    for model in [args.model] if args.model else ["wan2.2", "ltx"]:
        selected = []
        for case in cases:
            row = compare_case(output, model, case.name)
            print(
                model,
                case.name,
                row["frames"],
                "frames",
                "media match",
                row["same_media"],
                "file match",
                row["same_file"],
                "min SSIM" if model in DMD else "speedup",
                row["min_frame_ssim"] if model in DMD else row["speedup"],
                flush=True,
            )
            selected.append(row)
        if not selected:
            p.error("No matching input cases")
        rows.extend(selected)
        if args.clips:
            continue
        old = sum(r["origin_s"] for r in selected)
        new = sum(r["sglang_s"] for r in selected)
        print(f"{model}: {old:.3f}s -> {new:.3f}s ({old / new:.4f}x)", flush=True)
    if args.csv:
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if not all(
        row["min_frame_ssim"] > 0.99 if row["model"] in DMD else row["same_media"]
        for row in rows
    ):
        raise SystemExit("Media mismatch")


if __name__ == "__main__":
    main()
