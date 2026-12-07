"""Same-worker boundary, orientation, seed and independent-scene acceptance."""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

from sglang.multimodal_gen.configs.pipeline_configs.wan21_vsr import Wan21VSRPipelineConfig
from sglang.multimodal_gen.runtime.wan21_vsr.api import Wan21VSR
from sglang.multimodal_gen.runtime.wan21_vsr.compare import compare_trace

# The repeated first request follows both a new seed and a new orientation.
CASES = [
    ("single", "dog2", 1, 42), ("two", "Scene_00006", 2, 17),
    ("dark32", "Scene_00002_first3s", 32, 42),
    ("texture33", "Scene_00006", 33, 42),
    ("caption34", "vcr_270_crf30_4k", 34, 42),
    ("action61", "dog2", 61, 42), ("caption62", "vcr_270_crf30_4k", 62, 43),
    ("portrait150", "portrait", 150, 31), ("single_again", "dog2", 1, 42),
]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextlib.contextmanager
def source_runner(args):
    """Freeze new RGB references with the unchanged SwiftVR engine, without timing it."""
    import torch
    from sglang.multimodal_gen.runtime.wan21_vsr.trace import install

    src = args.swiftvr
    sys.path.insert(0, str(src))
    spec = importlib.util.spec_from_file_location("reference_infer", src / "scripts_wan21/infer_sr_ar.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    trace = install(module)
    saved = sys.argv
    try:
        sys.argv = ["reference", "--model_path", "/models/wan21", "--base_transformer", "/models/teacher",
                    "--lora_dir", "/models/student/lora", "--train_args", "/models/student/train_args.json",
                    "--input", str(args.input / "dog2.mp4"), "--output", str(args.output),
                    "--dit_offload", "block", "--vae_cache_offload", "cpu", "--vae_stream_tiling", "decode"]
        config = module.parse_args()
    finally:
        sys.argv = saved
    config.res_bucket = "2k"
    module.resolve_recipe(config)
    engine = module.Engine(config, torch.device("cuda:0"))
    engine.buckets = None

    def restore(clip, output, name, target, limit, seed):
        config.target_size, config.max_frames, config.seed = target, limit, seed
        trace.begin_request(name, engine.prompt_embeds)
        engine.run(str(clip), str(output))
        return dict(frames_written=trace.counts["rgb"], generation_size=list(map(int, target.split("x"))))

    yield restore


@contextlib.contextmanager
def native_runner(args):
    config = Wan21VSRPipelineConfig(
        lora_dir="/models/student/lora", base_transformer="/models/teacher",
        train_args="/models/student/train_args.json", vae_stream_tiling="decode",
        vae_cache_offload="cpu",
    )
    with Wan21VSR("/models/wan21", config, str(args.output)) as worker:
        def restore(clip, output, name, target, limit, seed):
            worker.restore(clip, output, request_id=name, target_size=target, max_frames=limit, seed=seed)
            return json.loads(output.with_suffix(".json").read_text())

        yield restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--production-size", action="store_true",
                        help="Use 1440x2560 (transposed for portrait) for 2K-only kernels")
    parser.add_argument("--light", action="store_true",
                        help="Require per-frame pre-encode and delivered RGB quality against --reference")
    parser.add_argument("--swiftvr", type=Path, help="Freeze a quality-only reference with this SwiftVR checkout")
    args = parser.parse_args()
    if args.light and not args.reference:
        parser.error("--light requires --reference")
    if args.swiftvr and args.reference:
        parser.error("--swiftvr creates the reference; --reference compares a candidate")
    for line in (args.input / "inputs.sha256").read_text().splitlines():
        digest, name = line.split()
        if sha(args.input / name) != digest:
            raise ValueError(f"Changed fixture {name}")
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["VSR21_TRACE_DIR"] = str(args.output / "trace")
    rows = []
    runner = source_runner if args.swiftvr else native_runner
    with runner(args) as restore:
        for name, clip, limit, seed in CASES:
            height, width = (1440, 2560) if args.production_size else (576, 1024)
            target = f"{width}x{height}" if clip == "portrait" else f"{height}x{width}"
            output = args.output / f"{name}.mp4"
            info = restore(args.input / f"{clip}.mp4", output, name, target, limit, seed)
            row = dict(case=name, seed=seed, input=clip, frames=info["frames_written"],
                       generation_size=info["generation_size"], sha256=sha(output))
            passed = info["frames_written"] == limit
            if name == "single_again":
                passed &= row["sha256"] == rows[0]["sha256"]
            if args.reference:
                from sglang.multimodal_gen.runtime.wan21_vsr.compare import compare_light

                ref = args.reference / output.name
                row["mp4_exact"] = sha(ref) == row["sha256"]
                if args.light:
                    quality = compare_light(args.reference, args.output, name)
                    (args.output / f"{name}-quality.json").write_text(json.dumps(quality))
                    row["light_passed"] = quality["passed"]
                    passed &= row["light_passed"]
                    trace_dir = args.output / "trace" / name
                    steps = info["steps"]
                    mode = os.environ.get("VSR21_TRACE_LIGHT_MODE")
                    if mode:
                        from sglang.multimodal_gen.runtime.wan21_vsr.verify_light_hits import verify
                        verify(trace_dir / "light-hits.jsonl", mode, steps)
                    elif os.environ.get("SGLANG_WAN21_VSR_FUSED_NORM1") == "1":
                        hits = [json.loads(s) for s in (trace_dir / "norm1-hits.jsonl").read_text().splitlines()]
                        if len(hits) != steps or any(r["step"] != i or not 0 < r["blocks"] <= 40
                                                      for i, r in enumerate(hits)):
                            raise ValueError(f"Fused Norm1 did not run on each DiT step of {name}")
                    trace = quality["trace"]
                else:
                    trace = compare_trace(args.reference / "trace" / name, args.output / "trace" / name)
                    passed &= row["mp4_exact"] and trace["pass_exact"]
                (args.output / f"{name}-trace.json").write_text(json.dumps(trace))
                row["events"] = trace["compared_events"]
                row["trace_exact"] = trace["pass_exact"]
            row["passed"] = passed
            rows.append(row)
            (args.output / "quality.json").write_text(json.dumps(rows, indent=2))
            print(json.dumps(row), flush=True)
            if args.light and not passed:
                break
    return int(any(not r["passed"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
