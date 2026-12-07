"""Repeatable reference/native acceptance driver (run as a standalone script).

The reference branch imports upstream files directly, without SGLang. Cases
never substitute a diagnostic resolution for a formal full-video result.
"""

import argparse
import hashlib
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
    p.add_argument("--x264-preset", default="slow", help="Native request's libx264 preset")
    p.add_argument("--expected-mp4-sha256", help="Check each completed clip before the next request")
    p.add_argument("--candidate-quality-reference", type=Path,
                   help="Native benchmark: align every timed RGB stream and MP4 against this frozen reference")
    p.add_argument("--output", required=True)
    p.add_argument("--source", default="/workspace/vsr-source")
    p.add_argument("--model", default="/models/wan21")
    p.add_argument("--teacher", default="/models/teacher")
    p.add_argument("--student", default="/models/student")
    args = p.parse_args()
    if args.kind == "reference" and args.x264_preset != "slow":
        p.error("--x264-preset is a native request option")
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    quality_file = os.environ.get("VSR21_BENCHMARK_RGB_QUALITY")
    if args.candidate_quality_reference:
        if (args.kind, args.cases, args.no_trace) != ("native", "benchmark", True):
            p.error("--candidate-quality-reference requires native --cases benchmark --no-trace")
        if args.expected_mp4_sha256 or quality_file:
            p.error("Use either candidate per-request alignment or the strict expected-hash checks")
    if quality_file:
        quality_path = Path(quality_file)
        approved_frames = len(json.loads(quality_path.read_text())["trace"]["rgb_frames"])
        rgb_audit = quality_path.parent / "light-rgb-checks.jsonl"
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
    audit = None
    if args.candidate_quality_reference:
        from sglang.multimodal_gen.runtime.wan21_vsr.candidate_alignment import CandidateQualityAudit

        audit = CandidateQualityAudit(root, args.candidate_quality_reference)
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
                x264_preset=args.x264_preset,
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
                x264_preset=args.x264_preset,
                candidate_quality_reference=str(args.candidate_quality_reference) if audit else None,
                startup_seconds=time.monotonic() - startup,
            ),
            indent=2,
        )
        + "\n"
    )
    try:
        for name, frames, target, invalid in cases:
            before_cache = cache_files() if args.no_trace else set()
            if audit:
                audit.begin(name)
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
            if audit:
                try:
                    if result["status"] == "completed":
                        result.update(audit.verify(name))
                except Exception as error:
                    import traceback

                    traceback.print_exc()
                    result.update(status="failed", candidate_alignment_error=str(error))
                finally:
                    audit.release()
            if quality_file:
                checks = ([json.loads(line) for line in rgb_audit.read_text().splitlines()]
                          if rgb_audit.exists() else [])
                result["pre_encode_rgb_exact"] = (
                    len(checks) == len(records) + 1 and checks[-1]["frames"] == approved_frames > 0
                )
                result["pre_encode_frames_verified"] = checks[-1]["frames"] if result["pre_encode_rgb_exact"] else 0
            if args.expected_mp4_sha256 and result["status"] == "completed":
                with (root / f"{name}.mp4").open("rb") as video:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: video.read(1024 * 1024), b""):
                        digest.update(chunk)
                result["mp4_sha256"] = digest.hexdigest()
                result["mp4_exact"] = digest.hexdigest() == args.expected_mp4_sha256
            if args.no_trace:
                result["new_cache_files"] = sorted(cache_files() - before_cache)
            if name.startswith("benchmark_") and result["status"] == "completed":
                result["frames_per_second"] = 121 / result["elapsed"]
                result["windows_per_second"] = 5 / result["elapsed"]
            records.append(result)
            (root / "results.json").write_text(json.dumps(records, indent=2) + "\n")
            print(json.dumps(result), flush=True)
            if quality_file and not result["pre_encode_rgb_exact"]:
                return 1
            if args.expected_mp4_sha256 and (
                result["status"] != "completed" or not result["mp4_exact"]
            ):
                return 1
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
        try:
            close()
        finally:
            if audit:
                audit.close()
    return int(any((r["status"] == "failed") != r["expected_failure"] for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
