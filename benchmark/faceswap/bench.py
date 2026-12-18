# SPDX-License-Identifier: Apache-2.0
"""Run FaceSwap case folders against a server on a shared filesystem."""

import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

if __package__:
    from . import parity, quality
else:
    import parity
    import quality

# The standalone HTTP client runs on the host without a SGLang installation.
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.frames import (
    DEFAULT_FRAME_STRATEGY,
    FRAME_STRATEGIES,
    source_length,
)

_CASE_NAME = re.compile(r"[\w-][\w.-]*")
_METRICS = (
    "prepare_s",
    "load_models_s",
    "pipeline_s",
    "post_s",
    "total_s",
    "peak_allocated_gib",
)
_CACHE = (
    "cold",
    "launch",
    "description_hit",
    "conditioner_hit",
    "reference_vae_hit",
    "video_prepare_hit",
    "head_prepare_hit",
    "guide_vae_hit",
    "silence_hit",
    "adaln_enabled",
)
_COLUMNS = (
    "case",
    "repeat",
    "num_frames",
    "reference_available",
    "id",
    "status",
    *_CACHE,
    "client_s",
    "cli_wall_s",
    "cli_to_client_ratio",
    "strict_passed",
    "quality_passed",
    "y_psnr_db",
    "y_ssim",
    "y_mae",
    *_METRICS,
    "total_excluding_load_s",
    "error",
)


def _one_file(folder, extensions):
    matches = [
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {extensions} in {folder}, found {len(matches)}")
    return matches[0]


def inspect_case(root, name):
    if not _CASE_NAME.fullmatch(name):
        raise ValueError(f"Expected a case directory name, got {name!r}")
    folder = root / name / "input"
    video = _one_file(folder, (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"))
    head = _one_file(folder, (".png", ".jpg", ".jpeg", ".webp"))
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(video),
    ]  # fmt: skip
    count = int(subprocess.check_output(cmd, text=True).strip().split(",")[0])
    if count < 1:
        raise ValueError(f"{name} has no frames")
    # frame_lengths labels assert the source length. Ordinary clips such as
    # case1 and case2 may need padding or more than one inference bucket.
    match = re.search(r"_(\d+)f$", name)
    if match and count != int(match[1]):
        raise ValueError(f"{name} has {count} frames, expected {match[1]}")
    return {
        "video": video.relative_to(root).as_posix(),
        "head_image": head.relative_to(root).as_posix(),
        "num_frames": count,
    }


def _request(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            if response.status != 200:
                raise ValueError(f"Unexpected HTTP status {response.status}")
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise ValueError(f"{exc}: {exc.read(1024).decode(errors='replace')}") from exc


def _remote_job(args, row, payload, start):
    url = args.url.rstrip("/") + "/v1/videos"
    deadline = start + args.timeout

    def wait(message):
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(2, remaining))
        if time.monotonic() >= deadline:
            raise TimeoutError(message)

    request = {
        "video_input_path": payload["video"],
        "head_image_path": payload["head_image"],
        "seed": payload["seed"],
        "num_frames": payload["num_frames"],
    }
    if "frame_strategy" in payload:
        request["frame_strategy"] = payload["frame_strategy"]
    while True:
        response = _request(f"{url}/faceswaps", request)
        if response["code"] == 0:
            break
        message = response.get("message") or "Submission failed"
        if response["code"] != 2:
            raise RuntimeError(message)
        # Like VSR, the server only admits one GPU job at a time. A busy
        # response means no job was accepted, so it is safe to resubmit.
        wait(message)
    job_id = response["id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
        raise ValueError("Invalid job id")
    row["id"] = job_id
    while True:
        job = _request(f"{url}/{job_id}")
        status = job["status"]
        if status == "completed":
            path = args.output_root / job_id / "metrics.json"
            return json.loads(path.read_text(encoding="utf-8"))
        if status == "failed":
            reason = job.get("error") or job.get("reason") or "Inference failed"
            raise RuntimeError(reason)
        if status not in ("queued", "in_progress", "running"):
            raise ValueError(f"Unknown job status {status!r}")
        wait(f"Job {job_id} still {status}, progress {job.get('progress')}")


def _run_job(args, row, pipeline):
    payload = {
        "video": row["video"],
        "head_image": row["head_image"],
        "seed": 42,
        "num_frames": "auto",
    }
    if args.frame_strategy:
        payload["frame_strategy"] = args.frame_strategy
    start = time.monotonic()
    if pipeline is None:
        metrics = _remote_job(args, row, payload, start)
    else:
        row["id"] = uuid.uuid4().hex
        metrics = pipeline.run(
            pipeline.request(payload), row["id"], lambda progress: None
        )
    row["client_s"] = round(time.monotonic() - start, 3)
    if args.reference_root:
        wall = args.reference_root / "_runs" / row["case"] / "wall_time.json"
        if wall.is_file():
            row["cli_wall_s"] = json.loads(wall.read_text())["total_s"]
            if row["client_s"]:
                row["cli_to_client_ratio"] = row["cli_wall_s"] / row["client_s"]
    row["metrics"] = metrics
    if metrics["num_frames"] != row["expected_frames"]:
        raise ValueError("Server frame count differs from the requested frame strategy")
    row.update({key: metrics[key] for key in _METRICS})
    # This also works with workers that predate the derived metric. Preserve
    # time between stages and include all preparation and publication work.
    row["total_excluding_load_s"] = row["total_s"] - row["load_models_s"]
    row.update({key: metrics.get(key) for key in _CACHE})
    candidate = args.output_root / row["id"]
    if not (candidate / "result.mp4").stat().st_size:
        raise ValueError("Empty result.mp4")
    if args.check_quality:
        report = quality.compare(
            Path(row["reference"]),
            candidate,
            profile=(metrics.get("denoise") or {}).get("profile"),
        )
        row["quality"] = report
        row["strict_passed"] = report["strict_passed"]
        row["quality_passed"] = report["passed"]
        row.update(report["summary"])
        if not report["passed"]:
            raise ValueError("Quality check failed: " + ", ".join(report["errors"]))
    elif not args.benchmark_only:
        row["parity"] = parity.compare(Path(row["reference"]), candidate)
        row["strict_passed"] = row["parity"]["passed"]
        if not row["parity"]["passed"]:
            if not row["reference_available"]:
                raise ValueError("Missing reference artifacts")
            raise ValueError("Parity mismatch")
    row["status"] = "completed"


def _save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main(argv=None, pipeline=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, help="Flat outputs in ROOT/CASE")
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--case", action="append", help="Case basename, repeatable")
    parser.add_argument("--frame-strategy", choices=FRAME_STRATEGIES)
    parser.add_argument("--repeat", type=int, default=1, help="Jobs per case")
    parser.add_argument("--timeout", type=int, default=86400, help="Job timeout (s)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true", help="Offline preflight")
    mode.add_argument("--benchmark-only", action="store_true", help="Skip parity")
    mode.add_argument(
        "--check-quality",
        action="store_true",
        help="Use decoded video quality limits and still report strict parity",
    )
    args = parser.parse_args(argv)
    if args.repeat < 1 or args.timeout < 1:
        parser.error("--repeat and --timeout must be positive")
    cases = args.case or sorted(
        p.name
        for p in args.data_root.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )
    if not cases or len(cases) != len(set(cases)):
        parser.error("Expected distinct cases, use --repeat for repetitions")
    if any(not _CASE_NAME.fullmatch(name) for name in cases):
        parser.error("Expected case directory names")
    args.output_root.mkdir(parents=True, exist_ok=True)
    report = Path(tempfile.mkdtemp(prefix="bench-", dir=args.output_root))
    print(f"Reports in {report}", flush=True)
    rows = []
    available = 0
    with (report / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for name in cases:
            ref = (
                args.reference_root / name
                if args.reference_root
                else args.data_root / name / "output"
            )
            ready = all(
                (ref / f).is_file() and (ref / f).stat().st_size
                for f in parity.ARTIFACTS
            )
            available += int(ready)
            item = {"case": name, "reference": str(ref), "reference_available": ready}
            try:
                item.update(inspect_case(args.data_root, name))
                item["expected_frames"] = source_length(
                    item["num_frames"],
                    "auto",
                    args.frame_strategy or DEFAULT_FRAME_STRATEGY,
                )
            except (ValueError, OSError, subprocess.CalledProcessError) as exc:
                item.update(status="failed", error=str(exc))
            repeats = 1 if args.check_inputs or "error" in item else args.repeat
            for index in range(1, repeats + 1):
                row = dict(item, repeat=index)
                if "error" not in row:
                    if args.check_inputs:
                        row["status"] = "checked"
                    else:
                        try:
                            _run_job(args, row, pipeline)
                        except (Exception, SystemExit) as exc:  # noqa: BLE001 - report failures per case
                            # Continue collecting reports when an individual job fails.
                            error = f"{type(exc).__name__}: {exc}"
                            row.update(status="failed", error=error)
                _save(report / f"{name}-{index}.json", row)
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                print(name, index, row["status"], row.get("error", ""), flush=True)

    measured = [row for row in rows if "total_s" in row]
    failed = sum(row["status"] == "failed" for row in rows)
    summary = {
        "cases": len(cases),
        "reference_available": available,
        "runs": len(rows),
        "failed": failed,
        "parity_required": not (
            args.check_inputs or args.benchmark_only or args.check_quality
        ),
        "quality_required": args.check_quality,
        "completed": sum(row["status"] == "completed" for row in rows),
        "cold_runs": sum(row["cold"] is True for row in measured),
        "warm_runs": sum(row["cold"] is False for row in measured),
        "total_server_s": sum(row["total_s"] for row in measured),
        "total_excluding_load_s": sum(
            row["total_excluding_load_s"] for row in measured
        ),
        "report_dir": str(report),
    }
    _save(report / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
