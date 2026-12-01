"""Repeatable reference/native acceptance driver (run as a standalone script).

The reference branch imports upstream files directly, without SGLang. Cases
never substitute a diagnostic resolution for a formal full-video result.
"""

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def cache_files():
    files = set()
    for name in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        if os.environ.get(name):
            root = Path(os.environ[name])
            files.update(
                f"{name}/{p.relative_to(root)}" for p in root.rglob("*") if p.is_file()
            )
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["reference", "native"])
    p.add_argument("--decode", choices=["none", "decode"], default="none")
    p.add_argument(
        "--cases",
        default="diagnostics",
        help="diagnostics,full,repeat,smoke,benchmark (comma-separated)",
    )
    p.add_argument("--no-trace", action="store_true")
    p.add_argument("--output", required=True)
    p.add_argument("--source", default="/workspace/vsr-source")
    p.add_argument("--model", default="/models/wan21")
    p.add_argument("--teacher", default="/models/teacher")
    p.add_argument("--student", default="/models/student")
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    source = str(Path(args.source) / "test-data-v1/wechat_20260806_140526.mp4")
    cases = []
    for group in args.cases.split(","):
        if group == "diagnostics":
            cases += [
                (f"frames{n}", n, "320x576", False)
                for n in (1, 2, 10, 32, 33, 34, 61, 62, 121)
            ]
            cases += [
                ("state_a", 33, "320x576", False),
                ("state_b", 10, "320x576", False),
                ("state_a_repeat", 33, "320x576", False),
                ("invalid", 33, "320x576", True),
                ("after_failure", 33, "320x576", False),
            ]
        elif group == "smoke":
            cases += [("smoke", 33, "320x576", False)]
        elif group in ("full", "repeat"):
            cases += [(group, None, None, False)]
        elif group == "benchmark":
            if not args.no_trace:
                p.error("benchmark requires --no-trace")
            cases += [("warmup", None, None, False)]
            cases += [(f"benchmark_{i}", None, None, False) for i in range(3)]
        else:
            raise ValueError(f"Unknown cases: {group}")
    if args.no_trace:
        os.environ.pop("VSR21_TRACE_DIR", None)
    else:
        os.environ["VSR21_TRACE_DIR"] = str(root / "trace")
    records = []
    startup = time.monotonic()
    if args.kind == "reference":
        sys.path.insert(0, args.source)
        module = load(
            "reference_infer", Path(args.source) / "scripts_wan21/infer_sr_ar.py"
        )
        trace = load("alignment_trace", Path(__file__).with_name("trace.py")).install(
            module
        )
        import torch

        # parse_args reads argv in upstream, so supply only valid source options.
        sys.argv = [
            "reference",
            "--model_path",
            args.model,
            "--base_transformer",
            args.teacher,
            "--lora_dir",
            str(Path(args.student) / "lora"),
            "--train_args",
            str(Path(args.student) / "train_args.json"),
            "--input",
            source,
            "--output",
            str(root),
            "--dit_offload",
            "block",
            "--vae_cache_offload",
            "cpu",
            "--vae_stream_tiling",
            args.decode,
        ]
        config = module.parse_args()
        config.res_bucket = "2k"
        module.resolve_recipe(config)
        engine = module.Engine(config, torch.device("cuda:0"))
        buckets = engine.buckets

        def restore(name, frames, target, invalid):
            if trace:
                trace.begin_request(name, engine.prompt_embeds)
            engine.args.max_frames, engine.args.target_size = frames, target
            engine.buckets = None if target else buckets
            engine.run(
                source + ".missing" if invalid else source, str(root / f"{name}.mp4")
            )

        def close():
            pass
    else:
        from sglang.multimodal_gen.runtime.wan21_vsr.api import Wan21VSR
        from sglang.multimodal_gen.configs.pipeline_configs.wan21_vsr import (
            Wan21VSRPipelineConfig,
        )

        config = Wan21VSRPipelineConfig(
            lora_dir=str(Path(args.student) / "lora"),
            base_transformer=args.teacher,
            train_args=str(Path(args.student) / "train_args.json"),
            vae_stream_tiling=args.decode,
            vae_cache_offload="cpu",
        )
        engine = Wan21VSR(args.model, config, str(root))

        def restore(name, frames, target, invalid):
            engine.restore(
                source + ".missing" if invalid else source,
                root / f"{name}.mp4",
                request_id=name,
                max_frames=frames,
                target_size=target,
            )

        close = engine.close
    (root / "run.json").write_text(
        json.dumps(
            dict(
                kind=args.kind,
                decode=args.decode,
                cases=args.cases,
                trace_enabled=not args.no_trace,
                startup_seconds=time.monotonic() - startup,
            ),
            indent=2,
        )
        + "\n"
    )
    try:
        for name, frames, target, invalid in cases:
            before_cache = cache_files() if args.no_trace else set()
            started = time.monotonic()
            try:
                restore(name, frames, target, invalid)
                result = dict(case=name, status="completed", expected_failure=invalid)
            except Exception as error:
                import traceback

                traceback.print_exc()
                result = dict(
                    case=name,
                    status="failed",
                    error=str(error),
                    expected_failure=invalid,
                )
            result["elapsed"] = time.monotonic() - started
            if args.no_trace:
                result["new_cache_files"] = sorted(cache_files() - before_cache)
            if name.startswith("benchmark_") and result["status"] == "completed":
                result["frames_per_second"] = 121 / result["elapsed"]
                result["windows_per_second"] = 5 / result["elapsed"]
            records.append(result)
            (root / "results.json").write_text(json.dumps(records, indent=2) + "\n")
            print(json.dumps(result), flush=True)
        measured = [
            r["elapsed"]
            for r in records
            if r["case"].startswith("benchmark_") and r["status"] == "completed"
        ]
        if measured:
            (root / "benchmark.json").write_text(
                json.dumps(
                    dict(
                        repeats=len(measured),
                        seconds=measured,
                        mean_seconds=statistics.mean(measured),
                        stdev_seconds=statistics.stdev(measured)
                        if len(measured) > 1
                        else 0,
                        min_seconds=min(measured),
                        max_seconds=max(measured),
                    ),
                    indent=2,
                )
                + "\n"
            )
    finally:
        close()
    return int(any((r["status"] == "failed") != r["expected_failure"] for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
