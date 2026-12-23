# SPDX-License-Identifier: Apache-2.0
"""Pair native and prefetched H3 conditioning on saved jobs, without denoising."""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import torch
from infer_headswap import CONFIG_TEMPLATE
from PIL import Image
from runtime.faceswap.parallel_vae import ParallelVAE
from runtime.faceswap.runner import FaceSwapRunner, build_startup_config
from runtime.faceswap.vl_overlap import discard, prefetch
from verify_inputs import check_tensors, measure, prepare


def _random_state():
    return [torch.get_rng_state(), *torch.cuda.get_rng_state_all()]


def _compare(runner, worker, folder, size, args):
    frames = prepare(runner, folder)
    with Image.open(runner.input_info.image_path) as source:
        image = source.convert("RGB")
    runner.execution.update(dit_sp=size, vae_parallel_size=size, prefetch_vl=True)
    media = runner.parallel_vae = ParallelVAE(runner.video_vae, size)
    media.install()
    samples = {"native": [], **{str(n): [] for n in args.layers}}
    try:
        _, expected = measure(runner, [], True, "miss")
        for i in range(args.samples):
            for key in reversed(samples) if i % 2 else samples:
                plan = None
                if key != "native":
                    runner.execution["vl_prefetch_layers"] = int(key)
                    before = _random_state()
                    # Simulate the cuDNN settings of the concurrent 4B branch.
                    with torch.backends.cudnn.flags(
                        enabled=True,
                        benchmark=False,
                        deterministic=False,
                        allow_tf32=torch.backends.cudnn.allow_tf32,
                    ):
                        plan = worker.submit(prefetch, runner, image).result()
                    if not all(
                        torch.equal(a, b)
                        for a, b in zip(before, _random_state(), strict=True)
                    ):
                        raise AssertionError("Prefetch changed RNG state")
                    if plan is None or (int(key) and not plan.layers):
                        raise AssertionError("VL prefetch did not execute")
                    runner.vl_plan = plan
                try:
                    row, actual = measure(runner, [], True, "miss")
                    if plan is not None:
                        row["prefetch"] = plan.stats
                        if not plan.stats["vision_hit"]:
                            raise AssertionError("H3 recomputed the vision tower")
                    check_tensors(expected, actual, f"{size} GPUs, {key} layers")
                    samples[key].append(row)
                    print(size, key, row, flush=True)
                finally:
                    discard(runner)
    finally:
        media.close()
        runner.parallel_vae = None
    return {
        "frames": frames,
        "devices": size,
        "same_bits": True,
        "samples": samples,
        "median_encoder_s": {
            key: median(r["encoder_s"] for r in runs) for key, runs in samples.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--parallel-sizes", type=int, nargs="+", choices=(2, 4, 8))
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 8])
    parser.add_argument("--samples", type=int, default=2)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--stage-conditioner", action="store_true")
    group.add_argument("--pin-conditioner", action="store_true")
    args = parser.parse_args()
    sizes = args.parallel_sizes or [torch.cuda.device_count()]
    if min(sizes) < 2 or max(sizes) > torch.cuda.device_count():
        parser.error("Expected enough visible devices for all parallel sizes")
    if args.samples < 1 or min(args.layers) < 0 or max(args.layers) > 50:
        parser.error("Expected positive samples and layer counts in 0..50")
    out = Path(tempfile.mkdtemp(prefix="vl-", dir=args.output_root))
    print("Verification directory", out, flush=True)
    cfg = build_startup_config(
        dict(
            CONFIG_TEMPLATE,
            model_path=args.model_path,
            text_encoder_host_pinned=args.pin_conditioner,
            model_cls="minimax_h3",
            model_variant="ref2av",
            task="ref2av",
        )
    )
    runner = FaceSwapRunner(cfg, False)
    try:
        runner.execution = {
            "cache_guide": True,
            "stage_conditioner": args.stage_conditioner,
        }
        runner.execution_stats = {"gpu_guide": True}
        runner.text_encoders = runner.load_text_encoder()
        runner.video_vae, runner.audio_vae = runner.load_vae()
        with ThreadPoolExecutor(max_workers=1) as worker:
            for size in sizes:
                result = _compare(runner, worker, args.input_dir, size, args)
                (out / f"vl-{size}.json").write_text(
                    json.dumps(result, indent=2) + "\n"
                )
    finally:
        runner.close()


if __name__ == "__main__":
    main()
