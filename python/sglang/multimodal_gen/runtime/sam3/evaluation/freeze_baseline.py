"""Copy one completed run into a named baseline without overwriting older results."""

import argparse
import re
import shutil
from pathlib import Path

if __package__:
    from .common import default_repo, read_json, sha256, utc_now, write_json
else:
    from common import default_repo, read_json, sha256, utc_now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--baseline-root",
        type=Path,
        default=default_repo() / "resources/sam3/benchmarks/baselines",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.name):
        parser.error("Use a simple baseline name")
    run = args.run.resolve(strict=True)
    manifest = read_json(run / "manifest.json")
    summary = read_json(run / "summary.json")
    if manifest.get("status") != "completed" or summary.get("status") != "completed":
        raise ValueError("Only completed measured runs can become baselines")
    artifact_name = manifest["artifacts"].get("rle") or manifest["artifacts"].get("npz")
    if not artifact_name:
        raise ValueError("No representative RLE/NPZ artifact")
    artifact = (run / artifact_name).resolve(strict=True)
    if (
        not artifact.is_relative_to(run)
        or sha256(artifact) != manifest["artifact_sha256"]
    ):
        raise ValueError("Representative artifact is missing or has changed")
    target = args.baseline_root.resolve() / args.name
    if target.exists():
        raise FileExistsError(f"Baseline already exists: {target}")
    if target.is_relative_to(run):
        raise ValueError("Baseline destination must not be inside its source run")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(run, target)
    write_json(
        target / "baseline.json",
        {"name": args.name, "source_run": str(run), "frozen_at": utc_now()},
    )
    print(target)


if __name__ == "__main__":
    main()
