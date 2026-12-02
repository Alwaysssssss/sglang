"""Measure a serial HTTP workload while reusing an already running service."""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

if __package__:
    from .common import (
        case_fingerprint,
        check_media,
        client_environment,
        default_repo,
        expected_frames,
        file_record,
        inspect_artifact,
        inspect_media,
        load_cases,
        source_record,
        utc_now,
        write_json,
    )
else:
    from common import (
        case_fingerprint,
        check_media,
        client_environment,
        default_repo,
        expected_frames,
        file_record,
        inspect_artifact,
        inspect_media,
        load_cases,
        source_record,
        utc_now,
        write_json,
    )


def describe(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return None
    return {
        "count": len(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def perform(client, case, request, directory, timeout, poll_interval):
    """Completion is observed after the final status response, never POST ACK."""
    request = copy.deepcopy(request)
    video = case["media"] == "video"
    if video:
        request["taskId"] = "sam3-bench-" + uuid4().hex
    write_json(directory / "request.json", request)
    started = time.perf_counter()
    deadline = started + timeout
    polls = 0
    try:
        response = client.post(
            "/videoMask" if video else "/imageMask", json=request, timeout=timeout
        )
        response.raise_for_status()
        result = response.json()
        ack_seconds = time.perf_counter() - started
        if video:
            if result.get("code") != 0:
                raise RuntimeError(f"Video submission rejected: {result}")
            acknowledgment = result
            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError(f"Video task exceeded {timeout} seconds")
                response = client.get(
                    "/videoMask/" + request["taskId"], timeout=min(30, remaining)
                )
                response.raise_for_status()
                result = response.json()
                polls += 1
                if result.get("status") == "succeeded":
                    break
                if result.get("status") in {"failed", "cancelled", "cancelling"}:
                    raise RuntimeError(f"Video task did not succeed: {result}")
                if result.get("status") != "running":
                    raise RuntimeError(f"Unexpected task state: {result}")
                remaining = deadline - time.perf_counter()
                if remaining > 0:
                    time.sleep(min(poll_interval, remaining))
        elapsed = time.perf_counter() - started
        if elapsed > timeout:
            raise TimeoutError(f"Request exceeded {timeout} seconds")
    except BaseException:
        # Cancel only the unique task submitted by this attempt. Fail the run;
        # never silently retry a timed out workload while its worker is active.
        if video:
            try:
                client.delete("/videoMask/" + request["taskId"], timeout=5)
            except Exception:
                pass
        raise
    if video:
        write_json(directory / "ack.json", acknowledgment)
    write_json(directory / "response.json", result)
    artifact = result.get("artifacts", {}).get("npz")
    if not artifact or not Path(artifact).is_file():
        raise ValueError(
            "NPZ artifact is missing; client and server must share file paths"
        )
    validation = inspect_artifact(Path(artifact), case)
    if video and result.get("frames") != len(expected_frames(case)):
        raise ValueError("Service frame count differs from the requested scenes")
    metrics = result.get("benchmark_metrics")
    if video and metrics:
        loader = metrics.get("video_loader") or {}
        if loader.get("video_loader_type") != "torchcodec" or not loader.get(
            "async_loading_frames"
        ):
            raise ValueError("Video benchmark requires asynchronous TorchCodec loading")
    record = {
        "client_completion_observed_seconds": elapsed,
        "submission_response_seconds": ack_seconds,
        "status_polls": polls,
        "frames": validation["frames"],
        "client_frames_per_second": validation["frames"] / elapsed,
        "benchmark_metrics": metrics,
        "validation": validation,
        "completed_at": utc_now(),
    }
    write_json(directory / "measurement.json", record)
    return record, Path(artifact)


def summarize(case, manifest, measurements, warnings):
    def metric(row, name):
        return (row.get("benchmark_metrics") or {}).get(name)

    stages = {}
    for name in ("prepare", "encode", "segment", "propagate", "export"):
        stages[name] = describe(
            [
                (row.get("benchmark_metrics") or {}).get("stage_seconds", {}).get(name)
                for row in measurements
            ]
        )
    memory = {}
    for name in (
        "allocated_before_bytes",
        "reserved_before_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    ):
        values = [
            ((row.get("benchmark_metrics") or {}).get("cuda_memory") or {}).get(name)
            for row in measurements
        ]
        observed = [value for value in values if value is not None]
        memory[name] = max(observed) if observed else None
    return {
        "schema_version": 1,
        "status": "completed",
        "case_id": case["id"],
        "tier": case["tier"],
        "media": case["media"],
        "target": case["target"],
        "server_label": manifest["server_label"],
        "repeats": len(measurements),
        "warmup_requests": manifest["warmup_requests"],
        "outputs": ["npz"],
        "client_completion_observed_seconds": describe(
            [row["client_completion_observed_seconds"] for row in measurements]
        ),
        "client_frames_per_second": describe(
            [row["client_frames_per_second"] for row in measurements]
        ),
        "runtime_seconds": describe(
            [metric(row, "runtime_seconds") for row in measurements]
        ),
        "first_frame_ready_seconds": describe(
            [metric(row, "first_frame_ready_seconds") for row in measurements]
        ),
        "frame_write_seconds": describe(
            [metric(row, "frame_write_seconds") for row in measurements]
        ),
        "stage_seconds": stages,
        "cuda_memory": memory,
        "objects_per_frame": {
            "min": min(
                row["validation"]["objects_per_frame_min"] for row in measurements
            ),
            "max": max(
                row["validation"]["objects_per_frame_max"] for row in measurements
            ),
        },
        "warnings": warnings,
    }


def main(media):
    cases = {
        key: value for key, value in load_cases().items() if value["media"] == media
    }
    parser = argparse.ArgumentParser(description=f"Run exactly one SAM3 {media} case")
    parser.add_argument("--case", choices=list(cases))
    parser.add_argument("--list-cases", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--repo-root", type=Path, default=default_repo())
    parser.add_argument("--assets-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--label", default="reference")
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--poll-interval", type=float, default=0.05)
    parser.add_argument("--require-metrics", action="store_true")
    parser.add_argument("--keep-artifacts", choices=["first", "all"], default="first")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect input and print request; no HTTP or GPU",
    )
    args = parser.parse_args()
    if args.list_cases:
        for name, case in cases.items():
            print(f"{name:38} {case['tier']:12} {case['description']}")
        return
    if args.case is None:
        parser.error("--case is required; there is no run-all mode")
    if args.warmup < 0 or args.timeout <= 0 or args.poll_interval <= 0:
        parser.error(
            "warmup must be nonnegative; timeout and poll interval must be positive"
        )
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.label):
        parser.error(
            "label must contain only letters, digits, underscore, dot or hyphen"
        )
    case = copy.deepcopy(cases[args.case])
    repeats = (
        args.repeat
        if args.repeat is not None
        else ((10 if media == "image" else 3) if case["tier"] == "performance" else 1)
    )
    if repeats <= 0:
        parser.error("repeat must be positive")
    repo = args.repo_root.resolve()
    assets = (args.assets_root or repo / "resources/sam3/assets").resolve()
    source = (assets / case["asset"]).resolve(strict=True)
    checkpoint = (
        args.checkpoint or repo / "resources/sam3/checkpoints/sam3.pt"
    ).resolve(strict=True)
    metadata = inspect_media(source, media)
    check_media(metadata, case["expected_input"])
    request = copy.deepcopy(case["request"])
    if request.get("outputs") != ["npz"]:
        raise ValueError("This benchmark protocol fixes outputs to ['npz']")
    request[media + "Path"] = str(source)
    for obj in request.get("objects", []):
        if "mask_path" in obj:
            obj["mask_path"] = str((assets / obj["mask_path"]).resolve(strict=True))
    if args.dry_run:
        print(
            json.dumps(
                {
                    "case": case,
                    "request": request,
                    "input_metadata": metadata,
                    "repeat": repeats,
                    "warmup": args.warmup,
                },
                indent=2,
            )
        )
        return

    import httpx

    output_root = args.output_root or repo / "resources/sam3/benchmarks/runs"
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / f"{name}_{case['id']}_{args.label}_{uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": 1,
        "status": "preparing",
        "case_id": case["id"],
        "case_sha256": case_fingerprint(case),
        "mode": "service",
        "created_at": utc_now(),
        "server_url": args.url,
        "server_label": args.label,
        "source": source_record(repo),
        "input": {**file_record(source), "metadata": metadata},
        "checkpoint": file_record(checkpoint),
        "client_environment": client_environment(),
        "repeat": repeats,
        "warmup_requests": args.warmup,
        "poll_interval_seconds": args.poll_interval if media == "video" else None,
        "require_metrics": args.require_metrics,
        "keep_artifacts": args.keep_artifacts,
        "artifacts": {},
    }
    seed_files = [
        file_record(obj["mask_path"])
        for obj in request.get("objects", [])
        if obj.get("mask_path")
    ]
    if seed_files:
        manifest["seed_masks"] = seed_files
    write_json(run_dir / "case.json", {**case, "request": request})
    write_json(run_dir / "manifest.json", manifest)
    print(f"Run directory: {run_dir}", flush=True)
    measurements, warnings = [], []
    try:
        with httpx.Client(base_url=args.url.rstrip("/"), trust_env=False) as client:
            health = client.get("/healthz", timeout=30)
            health.raise_for_status()
            manifest["status"] = "running"
            write_json(run_dir / "manifest.json", manifest)
            for index in range(args.warmup + repeats):
                warmup = index < args.warmup
                attempt = index + 1 if warmup else index - args.warmup + 1
                directory = (
                    run_dir / f"{'warmup' if warmup else 'repeat'}_{attempt:03d}"
                )
                directory.mkdir()
                record, artifact = perform(
                    client, case, request, directory, args.timeout, args.poll_interval
                )
                if index == 0 and record["benchmark_metrics"]:
                    server_checkpoint = (
                        record["benchmark_metrics"]
                        .get("runtime_config", {})
                        .get("checkpoint")
                    )
                    if server_checkpoint:
                        actual = Path(server_checkpoint).resolve(strict=True)
                        server_record = (
                            manifest["checkpoint"]
                            if actual.samefile(checkpoint)
                            else file_record(actual)
                        )
                        if server_record["sha256"] != manifest["checkpoint"]["sha256"]:
                            raise ValueError(
                                "Server checkpoint differs from the benchmark checkpoint"
                            )
                        manifest["server_checkpoint"] = {
                            **server_record,
                            "path": str(actual),
                        }
                if args.require_metrics and not record["benchmark_metrics"]:
                    raise RuntimeError(
                        "Service metrics missing; enable SGLANG_SAM3_BENCHMARK_METRICS=1 before server startup"
                    )
                if not warmup:
                    if not record["benchmark_metrics"] and not warnings:
                        warnings.append(
                            "Server metrics disabled: exact runtime first-frame time, stage times and CUDA allocator peaks unavailable"
                        )
                    if attempt == 1 or args.keep_artifacts == "all":
                        target = directory / "artifacts" / artifact.name
                        target.parent.mkdir()
                        shutil.copy2(artifact, target)
                        artifact_info = {
                            **file_record(target),
                            "path": target.relative_to(run_dir).as_posix(),
                        }
                        record["artifact"] = artifact_info
                        write_json(directory / "measurement.json", record)
                        if attempt == 1:
                            manifest["artifacts"]["npz"] = artifact_info["path"]
                            manifest["artifact_sha256"] = artifact_info["sha256"]
                    measurements.append(record)
                print(
                    f"{'Warmup' if warmup else 'Measured'} {attempt}: {record['client_completion_observed_seconds']:.4f} s",
                    flush=True,
                )
        manifest.update(status="completed", completed_at=utc_now())
        summary = summarize(case, manifest, measurements, warnings)
        write_json(run_dir / "summary.json", summary)
        write_json(run_dir / "manifest.json", manifest)
        value = summary["client_completion_observed_seconds"]["median"]
        print(f"Median completion: {value:.4f} s; output: {run_dir / 'summary.json'}")
        for warning in warnings:
            print("Warning: " + warning, file=sys.stderr)
    except BaseException as error:
        manifest.update(status="failed", error=str(error), failed_at=utc_now())
        write_json(run_dir / "manifest.json", manifest)
        raise
