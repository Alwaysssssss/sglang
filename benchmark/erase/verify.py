# SPDX-License-Identifier: Apache-2.0
"""Compare V3 and SGLang results, including native decoded frames and audio."""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path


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


def compare(output, model, case):
    data = []
    for prefix in ("origin", "sglang"):
        directory = output / f"{prefix}_{model}" / case
        run = json.loads((directory / "run.json").read_text())
        (path,) = directory.glob("result.*")
        data.append((run, inspect(path), digest(path)))
    (base, ref, a), (new, test, b) = data
    for key in ("case", "model", "steps", "world_size", "request_seed", "service_seed"):
        if base[key] != new[key]:
            raise ValueError(f"{model}/{case}: inconsistent {key}")
    return {
        "model": model,
        "case": case,
        "frames": len(test["video"]),
        "audio": "+".join(ref["audio"]) or "none",
        "same_video": ref["video"] == test["video"],
        "same_audio": ref["packets"] == test["packets"],
        "same_media": ref == test,
        "same_file": a == b,
        "origin_s": base["seconds"],
        "sglang_s": new["seconds"],
        "speedup": round(base["seconds"] / new["seconds"], 5),
        "origin_gpu": base["host_gpus"],
        "sglang_gpu": new["host_gpus"],
        "origin_sha256": a,
        "sglang_sha256": b,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument("--model", choices=("wan2.2", "ltx"))
    p.add_argument("--cases", help="Comma-separated case numbers, e.g. 01,08")
    p.add_argument("--csv", type=Path)
    args = p.parse_args()
    output = args.root / "output"
    rows = []
    for model in [args.model] if args.model else ["wan2.2", "ltx"]:
        selected = []
        for case in sorted((args.root / "data_online").glob("[0-9][0-9]_*")):
            if args.cases and case.name[:2] not in args.cases.split(","):
                continue
            row = compare(output, model, case.name)
            print(
                model,
                case.name,
                row["frames"],
                "frames",
                "media match",
                row["same_media"],
                "file match",
                row["same_file"],
                "speedup",
                row["speedup"],
                flush=True,
            )
            selected.append(row)
        if not selected:
            p.error("No matching input cases")
        rows.extend(selected)
        old = sum(r["origin_s"] for r in selected)
        new = sum(r["sglang_s"] for r in selected)
        print(f"{model}: {old:.3f}s -> {new:.3f}s ({old / new:.4f}x)", flush=True)
    if args.csv:
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if not all(row["same_media"] for row in rows):
        raise SystemExit("Media mismatch")


if __name__ == "__main__":
    main()
