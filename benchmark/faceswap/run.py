# SPDX-License-Identifier: Apache-2.0
"""Offline checks, original H3 baselines, and single-worker SGLang batches."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import bench
import parity
from runtime.faceswap.cli import (
    add_deployment_args,
    add_preload_args,
    build_pipeline,
    validate_preload_args,
)
from runtime.faceswap.image_worker import ENGINE_PYTHON, model_env


def baseline(args, cases):
    """Use the original 3-process CLI in a fresh directory, never in datas/."""
    root = Path(tempfile.mkdtemp(prefix="baseline-", dir=args.output_root))
    print(f"Original outputs in {root}", flush=True)
    for name in cases:
        data = bench.inspect_case(args.data_root, name)
        run = root / "_runs" / name
        run.mkdir(parents=True)
        cmd = [
            os.environ.get(ENGINE_PYTHON, sys.executable), str(args.faceswap_root / "infer_headswap.py"),
            "--video", str(args.data_root / data["video"]),
            "--head-image", str(args.data_root / data["head_image"]),
            "--out", str(run), "--model-path", str(args.model_path),
            "--qwen-path", str(args.qwen_path), "--lora", str(args.lora),
            "--strength", "2.0", "--lora-alpha", "128", "--steps", "29",
            "--num-frames", "auto", "--offload", "block", "--seed", "42", "--gpu", "0",
        ]  # fmt: skip
        start = perf_counter()
        subprocess.run(cmd, check=True, env=model_env())
        elapsed = perf_counter() - start
        (pair,) = [p.parent for p in run.glob("*/result.mp4")]
        if not all((pair / f).stat().st_size for f in parity.ARTIFACTS):
            raise RuntimeError(f"Incomplete baseline for {name}")
        (run / "wall_time.json").write_text(json.dumps({"total_s": elapsed}))
        (root / name).symlink_to(pair.relative_to(root), target_is_directory=True)
    return root


def doctor(args):
    """Probe both runtimes in a disposable container, without loading the DiT."""
    import torch

    print(f"Python {sys.version} Torch {torch.__version__} CUDA {torch.version.cuda}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("FaceSwap requires exactly one visible GPU")
    print("GPU", torch.cuda.get_device_name())
    if not os.environ.get(ENGINE_PYTHON):
        engine = build_pipeline(args)
        from runtime.faceswap.runner import FaceSwapRunner

        print("Direct engine imports OK", FaceSwapRunner.__name__, flush=True)
        engine.close()
    from runtime.faceswap.native import OfflinePipeline
    from sglang.multimodal_gen.runtime.entrypoints.http_server import create_app
    from sglang.multimodal_gen.runtime.launch_server import launch_server

    offline = OfflinePipeline(args)
    try:
        create_app(offline.args)
        print("Native server imports OK", launch_server.__name__)
        print("Registered stages", [type(s).__name__ for s in offline.pipeline.stages])
    finally:
        offline.close()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["check", "doctor", "batch", "verify", "baseline", "replay"]
    )
    add_deployment_args(parser)
    add_preload_args(parser, default=False)
    parser.add_argument("--case", action="append")
    parser.add_argument("--frame-strategy", choices=bench.FRAME_STRATEGIES)
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="For replay of one case, use a saved FaceSwap job instead of CASE/output",
    )
    parser.add_argument("--repeat", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark-only", action="store_true")
    mode.add_argument("--check-quality", action="store_true")
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument(
        "--via-pipeline", action="store_true", help="Use SGLang's registered stages"
    )
    args = parser.parse_args()
    validate_preload_args(parser, args)
    if args.input_dir is not None and (
        args.action != "replay" or len(args.case or []) > 1
    ):
        parser.error("--input-dir applies to replay of a single case")
    if args.preload and args.action not in ("batch", "verify"):
        parser.error("--preload applies to batch and verify")
    if args.check_quality and args.action not in ("batch", "verify"):
        parser.error("--check-quality applies to batch and verify")
    if args.action != "batch" and (args.benchmark_only or args.reference_root):
        parser.error("--benchmark-only and --reference-root apply to batch")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.via_pipeline and args.action not in ("batch", "verify"):
        parser.error("--via-pipeline applies to batch and verify")
    if args.frame_strategy and args.action not in ("batch", "check"):
        parser.error("--frame-strategy applies to batch and check")
    if args.action == "doctor":
        return doctor(args)
    # The independent CLI must release its GPU before the server preloads H3.
    if args.action in ("verify", "baseline"):
        cases = args.case or sorted(
            p.name
            for p in args.data_root.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )
        if not cases or len(cases) != len(set(cases)):
            parser.error("Expected distinct cases")
        args.output_root.mkdir(parents=True, exist_ok=True)
        args.reference_root = baseline(args, cases)
        if args.action == "baseline":
            return 0
    if args.via_pipeline:
        from runtime.faceswap.native import OfflinePipeline

        pipeline = OfflinePipeline(args)
    else:
        pipeline = build_pipeline(args)
    options = [
        "--data-root", str(args.data_root), "--output-root", str(args.output_root),
        "--repeat", str(args.repeat),
    ]  # fmt: skip
    for name in args.case or []:
        options.extend(["--case", name])
    if args.frame_strategy:
        options.extend(["--frame-strategy", args.frame_strategy])
    if args.action == "replay":
        from replay import replay

        return int(
            not all(
                replay(pipeline, name, args.input_dir)
                for name in args.case or ["case1_022f"]
            )
        )
    if args.action == "check":
        return bench.main([*options, "--check-inputs"])
    if args.reference_root:
        options.extend(["--reference-root", str(args.reference_root)])
    if args.benchmark_only:
        options.append("--benchmark-only")
    if args.check_quality:
        options.append("--check-quality")
    try:
        return bench.main(options, pipeline=pipeline)
    finally:
        pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())
