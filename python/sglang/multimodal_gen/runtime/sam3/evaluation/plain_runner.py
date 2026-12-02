"""Run explicitly selected direct-inference cases with persistent model ownership."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

if __package__:
    from . import common
    from .bench_plain import create_owner, run_one, source_identity
    from .runner import describe
else:
    import common
    from bench_plain import create_owner, run_one, source_identity
    from runner import describe


def environment():
    import torch

    packages = {}
    for name in (
        "torch",
        "torchvision",
        "torchcodec",
        "sglang-kernel",
        "triton",
        "numpy",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version,
        "packages": packages,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def source(repo, edition):
    record = common.source_record(repo)
    if edition == "origin":
        digest = hashlib.sha256()
        count = 0
        for folder in (repo / "sam3", repo / "deploy"):
            for path in sorted(folder.rglob("*.py")):
                digest.update(path.relative_to(repo).as_posix().encode() + b"\0")
                digest.update(bytes.fromhex(common.sha256(path)))
                count += 1
        record.update(
            original_tree_sha256=digest.hexdigest(), original_source_files=count
        )
    return record


def benchmark_case(
    owner, edition, case, assets, output, repo, original_root, checkpoint_record
):
    """Measure one case. Caller may reuse Owner across explicitly chosen cases."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    media = (Path(assets) / case["asset"]).resolve(strict=True)
    metadata = common.inspect_media(media, case["media"])
    common.check_media(metadata, case["expected_input"])
    repeats = 10 if case["media"] == "image" else 3
    manifest = {
        "schema_version": 1,
        "status": "running",
        "case_id": case["id"],
        "case_sha256": common.case_fingerprint(case),
        "mode": "direct",
        "edition": edition,
        "created_at": common.utc_now(),
        "input": {**common.file_record(media), "metadata": metadata},
        "checkpoint": checkpoint_record,
        "source": source(
            Path(original_root) if edition == "origin" else Path(repo), edition
        ),
        "source_identity": source_identity(owner, edition),
        "actual_environment": environment(),
        "owner_status": owner.status(),
        "repeat": repeats,
        "warmup_requests": 1,
        "artifacts": {},
        "protocol": "NPZ only; direct wall includes session cleanup; no PNG, JSONL or pixel-count statistics in timed path",
    }
    if edition == "origin" and manifest["source_identity"]["sglang_imported"]:
        raise RuntimeError("Origin process unexpectedly imported SGLang")
    common.write_json(output / "case.json", case)
    common.write_json(output / "manifest.json", manifest)
    measurements = []
    try:
        for index in range(repeats + 1):
            attempt = output / ("warmup_001" if index == 0 else f"repeat_{index:03d}")
            attempt.mkdir()
            result, record, artifact = run_one(
                owner, edition, case, assets, attempt / "artifacts"
            )
            common.write_json(attempt / "response.json", result)
            record["validation"] = common.inspect_artifact(artifact, case)
            record["artifact"] = artifact.relative_to(output).as_posix()
            common.write_json(attempt / "measurement.json", record)
            if index:
                measurements.append(record)
                if index == 1:
                    manifest["artifacts"]["npz"] = record["artifact"]
                    manifest["artifact_sha256"] = common.sha256(artifact)
            print(
                f"{edition} {case['id']} {'warmup' if index == 0 else 'repeat '+str(index)}: {record['wall_seconds']:.4f} s",
                flush=True,
            )
        summary = {
            "schema_version": 1,
            "status": "completed",
            "case_id": case["id"],
            "media": case["media"],
            "edition": edition,
            "repeats": repeats,
            "warmup_requests": 1,
            "target": case["target"],
            "objects_per_frame": {
                "min": min(
                    m["validation"]["objects_per_frame_min"] for m in measurements
                ),
                "max": max(
                    m["validation"]["objects_per_frame_max"] for m in measurements
                ),
            },
            "frames": measurements[0]["validation"]["frames"],
        }
        for name in (
            "wall_seconds",
            "runtime_seconds",
            "first_frame_ready_seconds",
            "frame_write_seconds",
            "native_next_seconds",
        ):
            summary[name] = describe([row[name] for row in measurements])
        summary["cuda_memory"] = {
            key: max(row["cuda_memory"][key] for row in measurements)
            for key in measurements[0]["cuda_memory"]
        }
        common.write_json(output / "summary.json", summary)
        manifest.update(status="completed", completed_at=common.utc_now())
        common.write_json(output / "manifest.json", manifest)
        return output
    except BaseException as error:
        manifest.update(status="failed", error=str(error))
        common.write_json(output / "manifest.json", manifest)
        raise


def main():
    cases = common.load_cases()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edition", choices=("origin", "current"), required=True)
    parser.add_argument("--case", choices=list(cases), required=True)
    parser.add_argument(
        "--original-root", type=Path, default=Path("/data/cheze/sam3_origin")
    )
    parser.add_argument("--repo-root", type=Path, default=common.default_repo())
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    checkpoint = args.repo_root / "resources/sam3/checkpoints/sam3.pt"
    checkpoint_record = common.file_record(checkpoint)
    owner = create_owner(args.edition, args.original_root, checkpoint)
    try:
        benchmark_case(
            owner,
            args.edition,
            cases[args.case],
            args.repo_root / "resources/sam3/assets",
            args.output,
            args.repo_root,
            args.original_root,
            checkpoint_record,
        )
    finally:
        owner.close()


if __name__ == "__main__":
    main()
