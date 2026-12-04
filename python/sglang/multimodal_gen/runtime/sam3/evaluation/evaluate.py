"""SAM3 standard evaluator: explicit selection, managed Docker, reusable reports.

Run this file with the Linux server's python3. The host uses only the Python
standard library; HTTP/RLE/visualization dependencies come from the image.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import tarfile
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path
from uuid import uuid4

from common import file_record, source_record, utc_now
from suite_config import (
    DEFAULT_PROFILE,
    fingerprint,
    load_profile,
    read,
    safe_label,
    select_cases,
    validate,
    write,
)
from suite_docker import (
    DockerService,
    GpuLease,
    inspect_image,
    render_cpu,
    stream_command,
)
from suite_report import compare_reports, load_runs, report, sam2_report


@contextmanager
def run_lock(root):
    import fcntl

    with (Path(root) / ".suite.lock").open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                "This evaluation is already being operated by another process"
            ) from None
        yield


def check_inputs(profile, cases):
    checkpoint = Path(profile["checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    assets = Path(profile["assets_root"])
    inputs = {}
    for case in cases.values():
        media = (assets / case["asset"]).resolve(strict=True)
        inputs.setdefault(str(media), None)
    return checkpoint, inputs


def identity(profile, cases, image_id):
    checkpoint, inputs = check_inputs(profile, cases)
    source = source_record(Path(profile["repo_root"]))
    for path in inputs:
        inputs[path] = file_record(path)
    model = file_record(checkpoint)
    key = {
        "source_sha256": source["sam3_tree_sha256"],
        "image_id": image_id,
        "checkpoint_sha256": model["sha256"],
        "inputs": {name: record["sha256"] for name, record in inputs.items()},
        "case_ids": list(cases),
        "cases_sha256": fingerprint(cases),
        "protocol": profile["protocol"],
    }
    return key, source, model, inputs


def snapshot_code(repo, output):
    source = Path(repo) / "python/sglang/multimodal_gen/runtime/sam3"
    with tarfile.open(output, "x:gz") as archive:
        for path in sorted(source.rglob("*")):
            if (
                path.is_file()
                and path.suffix in (".py", ".json", ".md")
                and "__pycache__" not in path.parts
            ):
                archive.add(path, arcname=path.relative_to(source), recursive=False)


def prepare(profile, cases, label, output=None):
    safe_label(label)
    image_id = inspect_image(profile["docker"]["image"])
    key, source, checkpoint, inputs = identity(profile, cases, image_id)
    now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    suite_id = uuid4().hex
    root = Path(
        output or Path(profile["output_root"]) / f"{now}_{label}_{suite_id[:6]}"
    ).resolve()
    root.mkdir(parents=True, exist_ok=False)
    suite = {
        "schema_version": 1,
        "kind": "sam3_eval_suite",
        "suite_id": suite_id,
        "label": label,
        "status": "prepared",
        "created_at": utc_now(),
        "case_ids": list(cases),
        "cases": cases,
        "identity": key,
        "source": source,
        "checkpoint": checkpoint,
        "inputs": inputs,
        "attempts": [],
        "image_id": image_id,
    }
    write(root / "profile.json", profile)
    write(root / "suite.json", suite)
    write(
        root / "progress.json",
        {
            "schema_version": 1,
            "kind": "sam3_eval_progress",
            "status": "prepared",
            "completed": {},
            "failed": {},
        },
    )
    shutil.copy2(profile["manifest"], root / "cases.json")
    snapshot_code(profile["repo_root"], root / "source_snapshot.tar.gz")
    return root, suite


def run_suite(root, profile, suite, wait_gpu=0):
    root = Path(root)
    failure = None
    interrupted = False
    with run_lock(root):
        # If a previous host process was killed, it may have left its own
        # service alive. The run lock and ownership label make this cleanup
        # specific to this suite, without touching another person's container.
        orphan = DockerService(profile, root, suite["suite_id"], suite["image_id"], 6)
        orphan.close()
        suite["service_stopped"] = True
        try:
            with GpuLease(
                profile["repo_root"], profile["gpu_candidates"], wait_gpu
            ) as gpu:
                backend = DockerService(
                    profile, root, suite["suite_id"], suite["image_id"], gpu
                )
                attempt = {"started_at": utc_now(), "gpu": gpu, "status": "starting"}
                suite["attempts"].append(attempt)
                suite.update(status="starting", error=None)
                write(root / "suite.json", suite)
                started = time.perf_counter()
                try:
                    suite["service_stopped"] = False
                    suite["docker"] = backend.start()
                    write(root / "suite.json", suite)
                    runtime_env = backend.wait_ready()
                    suite.update(runtime_environment=runtime_env, status="measuring")
                    attempt["startup_ready_seconds"] = time.perf_counter() - started
                    write(root / "suite.json", suite)
                    execution = {
                        "suite_id": suite["suite_id"],
                        "source": suite["source"],
                        "docker": suite["docker"],
                        "profile_sha256": fingerprint(profile),
                        "expected_runtime": profile["protocol"]["expected_runtime"],
                    }
                    write(root / "execution.json", execution)
                    result = backend.measure()
                    if result:
                        raise RuntimeError(
                            f"Measurement exited with code {result}; see progress.json and measure.log"
                        )
                    attempt["status"] = "measured"
                    suite["status"] = "measured"
                finally:
                    # Release model memory before any PNG/MP4 rendering starts.
                    backend.close()
                    suite["service_stopped"] = True
                    attempt["service_stopped_at"] = utc_now()
                    write(root / "suite.json", suite)
        except KeyboardInterrupt:
            interrupted = True
            failure = "Interrupted by the user; completed cases can be resumed"
        except Exception as error:
            failure = str(error)
            (root / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        suite.update(
            status=(
                "interrupted" if interrupted else "failed" if failure else "measured"
            ),
            error=failure,
        )
        write(root / "suite.json", suite)
        entries, _ = load_runs(root)
        if (
            not interrupted
            and suite["service_stopped"]
            and entries
            and profile["visualization"] == "full"
        ):
            suite["status"] = "rendering"
            write(root / "suite.json", suite)
            try:
                code = render_cpu(
                    profile,
                    root,
                    suite["image_id"],
                    suite.get("runtime_environment", {}),
                )
                if code:
                    raise RuntimeError(
                        f"Visualization exited with code {code}; see render.log"
                    )
            except Exception as error:
                failure = failure or str(error)
        progress = read(root / "progress.json")
        complete = (
            len(progress["completed"]) == len(suite["case_ids"])
            and not progress["failed"]
        )
        suite.update(
            status=(
                "interrupted"
                if interrupted
                else "completed" if complete and failure is None else "failed"
            ),
            error=failure,
            finished_at=utc_now(),
        )
        write(root / "suite.json", suite)
        report(root)
        (root / "README.md").write_text(
            "# SAM3评测记录\n\n[结果汇总及原始输出](report/README.md)\n",
            encoding="utf-8",
        )
        print(f"Report: {root / 'report/README.md'}", flush=True)
        if failure:
            print(f"Run status: {suite['status']}: {failure}", flush=True)
        return 130 if interrupted else 0 if complete and failure is None else 1


def resume(root, gpu=None, wait_gpu=0):
    root = Path(root).resolve(strict=True)
    suite, profile = read(root / "suite.json"), read(root / "profile.json")
    if suite.get("kind") != "sam3_eval_suite":
        raise ValueError("Resume expects a standard evaluation suite")
    validate(profile)
    with run_lock(root):
        DockerService(profile, root, suite["suite_id"], suite["image_id"], 6).close()
        suite["service_stopped"] = True
        write(root / "suite.json", suite)
    progress = read(root / "progress.json")
    if len(progress["completed"]) == len(suite["case_ids"]) and not progress["failed"]:
        return regenerate_report(root, profile, suite)
    # Use the recorded immutable image even if the tag now points elsewhere.
    inspect_image(suite["image_id"])
    key, _, _, _ = identity(profile, suite["cases"], suite["image_id"])
    if key != suite["identity"]:
        raise ValueError(
            "Source, inputs, checkpoint or protocol changed; start a new labeled run"
        )
    if gpu is not None:
        profile["gpu_candidates"] = [gpu]
    return run_suite(root, profile, suite, wait_gpu)


def regenerate_report(root, profile=None, suite=None, visualization=None, output=None):
    root = Path(root).resolve(strict=True)
    if (root / "suite.json").is_file():
        profile = profile or read(root / "profile.json")
        suite = suite or read(root / "suite.json")
        mode = visualization or profile["visualization"]
        if output and Path(output).resolve() != root / "report" and mode == "full":
            raise ValueError(
                "Full visualizations use the suite's report directory; omit --output or use --visualization none"
            )
        if mode == "full":
            code = render_cpu(
                profile, root, suite["image_id"], suite.get("runtime_environment", {})
            )
            if code:
                raise RuntimeError("Visualization failed; see render.log")
        progress = read(root / "progress.json")
        if (
            len(progress["completed"]) == len(suite["case_ids"])
            and not progress["failed"]
            and suite.get("service_stopped", False)
        ):
            suite.update(status="completed", error=None)
            write(root / "suite.json", suite)
    elif visualization == "full":
        raise ValueError(
            "Historical runs support metadata reports here; render their saved RLE with render_outputs.py"
        )
    report(root, output)
    print(f"Report: {Path(output) if output else root / 'report'}/README.md")
    return 0


def compare_masks(profile, reference, candidate, output):
    ref, cand, out = (Path(p).resolve() for p in (reference, candidate, output))
    suite = read(cand / "suite.json") if (cand / "suite.json").is_file() else {}
    image = suite.get("image_id") or inspect_image(profile["docker"]["image"])
    runtime = suite.get("runtime_environment", {})
    args = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--entrypoint",
        profile["docker"]["client_python"],
        "-e",
        "CUDA_VISIBLE_DEVICES=",
        "-e",
        "NVIDIA_VISIBLE_DEVICES=void",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        str(Path(profile["repo_root"]) / "python") + ":/work/python:ro",
        "-v",
        str(ref) + ":/reference:ro",
        "-v",
        str(cand) + ":/candidate:ro",
        "-v",
        str(out) + ":/comparison",
    ]
    for key, value in runtime.items():
        args += ["-e", key + "=" + value]
    args += [
        image,
        "-u",
        "/work/python/sglang/multimodal_gen/runtime/sam3/evaluation/suite_worker.py",
        "compare-masks",
        "--reference",
        "/reference",
        "--candidate",
        "/candidate",
        "--output",
        "/comparison",
        "--alias",
        str(ref) + "=/reference",
        "--alias",
        str(cand) + "=/candidate",
    ]
    return stream_command(args, out / "masks.log")


def run_sam2(profile, output, wait_gpu):
    samples = read(profile["manifest"])["samples"]
    checkpoint, assets = check_inputs(profile, {s["id"]: s for s in samples})
    if wait_gpu < 0 or not math.isfinite(wait_gpu):
        raise ValueError("--wait-gpu must be finite and nonnegative")
    image = inspect_image(profile["docker"]["image"])
    run_id = uuid4().hex
    root = (output or Path(profile["output_root"]) / f"sam2_{run_id[:12]}").resolve()
    root.mkdir(parents=True, exist_ok=False)
    print(f"Output: {root}", flush=True)
    write(root / "samples.json", samples)
    write(root / "profile.json", profile)
    record = {
        "kind": "sam2_http_compatibility",
        "started_at": utc_now(),
        "image_id": image,
        "source": source_record(Path(profile["repo_root"])),
        "checkpoint": file_record(checkpoint),
        "assets": [file_record(p) for p in assets],
        "status": "running",
    }
    write(root / "suite.json", record)
    try:
        with GpuLease(profile["repo_root"], profile["gpu_candidates"], wait_gpu) as gpu:
            service = DockerService(profile, root, run_id, image, gpu)
            try:
                record["docker"] = service.start()
                service.wait_ready()
                case_file = "/work/python/sglang/multimodal_gen/runtime/sam3/evaluation/tests/sam2_http_cases.py"
                code = service.run_client(
                    [
                        "-m",
                        "pytest",
                        "-v",
                        "--tb=short",
                        "-p",
                        "no:cacheprovider",
                        "--junitxml=/evaluation/results.xml",
                        case_file,
                    ]
                )
            finally:
                service.close()
        if (root / "results.xml").exists():
            sam2_report(root, record)
        record["status"] = "completed" if code == 0 else "failed"
        return code
    except BaseException as error:
        record.update(status="failed", error=str(error))
        raise
    finally:
        write(root / "suite.json", {**record, "finished_at": utc_now()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    for name in ("run", "list"):
        item = commands.add_parser(name)
        item.add_argument("--profile", type=Path, required=True)
        item.add_argument("--repo-root", type=Path)
        item.add_argument("--case", nargs="+")
        item.add_argument("--task", nargs="+")
        item.add_argument("--sample", nargs="+")
        item.add_argument("--media", choices=["image", "video"])
        if name == "run":
            item.add_argument("--label", default="baseline")
            item.add_argument("--output", type=Path)
            item.add_argument("--gpu", type=int, choices=[6, 7])
            item.add_argument("--wait-gpu", type=float, default=0)
            item.add_argument("--image-repeats", type=int)
            item.add_argument("--video-repeats", type=int)
            item.add_argument("--warmup", type=int)
            item.add_argument("--visualization", choices=["full", "none"])
            item.add_argument("--dry-run", action="store_true")
    item = commands.add_parser(
        "sam2", help="Run the SAM2-compatible HTTP contract and timing suite"
    )
    item.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    item.add_argument("--output", type=Path)
    item.add_argument("--gpu", type=int, choices=[6, 7])
    item.add_argument("--wait-gpu", type=float, default=0)
    item = commands.add_parser("resume")
    item.add_argument("--run", required=True, type=Path)
    item.add_argument("--gpu", type=int, choices=[6, 7])
    item.add_argument("--wait-gpu", type=float, default=0)
    item = commands.add_parser("report")
    item.add_argument("--run", required=True, type=Path)
    item.add_argument("--output", type=Path)
    item.add_argument("--visualization", choices=["full", "none"])
    item = commands.add_parser("compare")
    item.add_argument("--reference", required=True, type=Path)
    item.add_argument("--candidate", required=True, type=Path)
    item.add_argument("--output", required=True, type=Path)
    item.add_argument("--check-masks", action="store_true")
    item.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    item.add_argument("--repo-root", type=Path)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == "sam2":
            profile = load_profile(args.profile)
            if args.gpu is not None:
                profile["gpu_candidates"] = [args.gpu]
            return run_sam2(profile, args.output, args.wait_gpu)
        if args.command in ("run", "list"):
            profile = load_profile(args.profile, args.repo_root)
            cases = select_cases(
                profile,
                case_ids=args.case,
                tasks=args.task,
                samples=args.sample,
                media=args.media,
            )
            if args.command == "list":
                for cid, case in cases.items():
                    print(f"{cid:48} {case['target']}")
                return 0
            for field in ("image_repeats", "video_repeats", "warmup"):
                value = getattr(args, field)
                if value is not None:
                    profile["protocol"][field] = value
            if args.visualization:
                profile["visualization"] = args.visualization
            if args.gpu is not None:
                profile["gpu_candidates"] = [args.gpu]
            validate(profile)
            if args.wait_gpu < 0 or not math.isfinite(args.wait_gpu):
                raise ValueError("--wait-gpu must be nonnegative")
            if args.dry_run:
                check_inputs(profile, cases)
                import json

                print(
                    json.dumps(
                        {"case_ids": list(cases), "profile": profile},
                        indent=2,
                        ensure_ascii=False,
                    )
                )
                return 0
            root, suite = prepare(profile, cases, args.label, args.output)
            print(f"Output: {root}", flush=True)
            return run_suite(root, profile, suite, args.wait_gpu)
        if args.command == "resume":
            if args.wait_gpu < 0 or not math.isfinite(args.wait_gpu):
                raise ValueError("--wait-gpu must be finite and nonnegative")
            return resume(args.run, args.gpu, args.wait_gpu)
        if args.command == "report":
            return regenerate_report(
                args.run, visualization=args.visualization, output=args.output
            )
        if args.command == "compare":
            args.output.mkdir(parents=True, exist_ok=False)
            code = 0
            if args.check_masks:
                profile = load_profile(args.profile, args.repo_root)
                code = compare_masks(
                    profile, args.reference, args.candidate, args.output
                )
            compare_reports(
                args.reference,
                args.candidate,
                args.output,
                mask_requested=args.check_masks,
            )
            print(f"Comparison: {args.output / 'README.md'}")
            return code
    except (
        OSError,
        ValueError,
        RuntimeError,
        TimeoutError,
        subprocess.SubprocessError,
    ) as error:
        parser.exit(1, f"ERROR: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
