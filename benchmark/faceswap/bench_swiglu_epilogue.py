# SPDX-License-Identifier: Apache-2.0
"""Compare the H3 FFN against an interleaved BF16 GEMM + SwiGLU epilogue.

Run in the FaceSwap model environment with python/sglang/multimodal_gen on
PYTHONPATH. Use --model-path /path/to/MiniMax-H3 --output-root /path/to/out.
The checkpoint is read-only. Packing and compilation are outside CUDA timings.
This benchmarks transformer_ref block 0 with seeded inputs and no LoRA.
The tiled path uses the requested fixed slice size even for short sequences.
With --up-only its timings include gathering the slices into a contiguous tensor.
--fused-tile-rows 16384 32000 adds both combined paths on long FFNs.
--ffn-epilogue-tuned compares the SM89 shape settings with the default.
--ffn-epilogue-mid adds the mid-length variant where it is enabled.
"""

import argparse
import json
import math
import tempfile
from functools import partial
from pathlib import Path
from statistics import median

import torch
import triton
from runtime.faceswap.swiglu import _activate, _checked_table
from runtime.faceswap.swiglu_epilogue import (
    CONFIG,
    LONG_ROWS,
    D,
    F,
    fused_up,
    mid_config,
    tiled_fused_ff,
    tuned_config,
)
from safetensors import safe_open


def load_weights(root, prepack):
    root = root / "transformer_ref"
    index = root / "diffusion_pytorch_model.safetensors.index.json"
    files = json.loads(index.read_text())["weight_map"]
    weights = []
    for suffix in ("0.proj", "2"):
        name = f"transformer_blocks.0.ff.net.{suffix}.weight"
        with safe_open(root / files[name], framework="pt", device="cpu") as f:
            weights.append(f.get_tensor(name).to("cuda", torch.bfloat16))
    up, down = weights
    if up.shape != (2 * F, D) or down.shape != (D, F):
        raise ValueError("Unexpected H3 block 0 weights")
    # One prepack per merged weight in a potential runtime implementation.
    weight = up
    if prepack:
        weight = up.view(2, F, D).transpose(0, 1).contiguous().view(2 * F, D)
    return up.T, down.T, weight


def compare(ref, actual):
    if ref.shape != actual.shape or ref.dtype != actual.dtype:
        raise AssertionError("Inconsistent FFN output shape or dtype")
    error = norm = peak = 0.0
    for a, b in zip(ref.split(2048), actual.split(2048), strict=True):
        diff = a.float() - b.float()
        error += diff.square().sum().item()
        norm += a.float().square().sum().item()
        peak = max(peak, diff.abs().max().item())
    relative = math.sqrt(error / norm)
    if not math.isfinite(relative):
        raise ValueError("Non-finite FFN error")
    return {
        "relative_l2": relative,
        "max_abs": peak,
        "same_bits": peak == 0
        and torch.equal(ref.view(torch.int16), actual.view(torch.int16)),
    }


def measure(args, x, weights, table):
    up, down, weight = weights
    tile = args.tile_rows

    def full():
        projected = x @ up
        hidden = _activate(projected, table)
        return hidden if args.up_only else hidden @ down

    def tiled():
        y = x.new_empty((len(x), F if args.up_only else D))
        for start in range(0, len(x), tile):
            rows = slice(start, start + tile)
            if args.up_only:
                y[rows].copy_(_activate(x[rows] @ up, table))
            else:
                torch.mm(_activate(x[rows] @ up, table), down, out=y[rows])
        return y

    def fused(config=args.config):
        hidden = fused_up(x, weight, table, config, args.prepack)
        return hidden if args.up_only else hidden @ down

    paths = {"full": full, "tiled": tiled, "fused": fused}
    tuned = {}
    if args.ffn_epilogue_mid and (config := mid_config(len(x))):
        paths["fused_mid"] = partial(fused, config)
        tuned["fused_mid"] = ("fused", config)
    if args.ffn_epilogue_tuned:
        config = tuned_config(len(x))
        paths["fused_tuned"] = partial(fused, config)
        tuned["fused_tuned"] = ("fused", config)
    if len(x) >= LONG_ROWS:
        for limit in args.fused_tile_rows:
            paths[f"fused_{limit}"] = partial(
                tiled_fused_ff, x, weight, down, table, limit, args.config, args.prepack
            )
            if args.ffn_epilogue_tuned:
                config = tuned_config(limit)
                paths[f"fused_tuned_{limit}"] = partial(
                    tiled_fused_ff, x, weight, down, table, limit, config, args.prepack
                )
                tuned[f"fused_tuned_{limit}"] = (f"fused_{limit}", config)
    results = {k: {"samples_ms": []} for k in paths}
    # Verify and warm up on the exact shape outside the timing loop.
    ref = full()
    names = list(paths)
    for name in names[1:]:
        output = paths[name]()
        results[name].update(compare(ref, output))
        if name in tuned:
            base, config = tuned[name]
            results[name]["config"] = config
            results[name][f"vs_{base}"] = compare(paths[base](), output)
        del output
    del ref
    for i in range(args.samples):
        # Rotate which path runs first for each consecutive AB/BA pair.
        shift = (i // 2) % len(names)
        order = names[shift:] + names[:shift]
        for name in order[:: (-1 if i % 2 else 1)]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            out = paths[name]()
            end.record()
            end.synchronize()
            peak = (torch.cuda.max_memory_allocated() - before) / 2**30
            record = results[name]
            record["peak_extra_gib"] = max(record.get("peak_extra_gib", 0), peak)
            record["samples_ms"].append(start.elapsed_time(end))
            del out
    for record in results.values():
        record["median_ms"] = median(record["samples_ms"])
    for candidate in names[2:]:
        result = results[candidate]
        baselines = ["full", "tiled", "fused"]
        if candidate in tuned and tuned[candidate][0] != "fused":
            baselines.append(tuned[candidate][0])
        for name in baselines:
            if name == candidate:
                continue
            ratios = [
                f / b
                for f, b in zip(
                    result["samples_ms"], results[name]["samples_ms"], strict=True
                )
            ]
            result[f"vs_{name}_saved_pct"] = (1 - median(ratios)) * 100
            result[f"vs_{name}_wins"] = sum(r < 1 for r in ratios)
    return {"rows": len(x), **results}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--rows", nargs="+", type=int, default=[33739, 127711])
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--tile-rows", type=int, default=32000)
    parser.add_argument(
        "--fused-tile-rows",
        "--ffn-epilogue-tile-rows",
        nargs="+",
        type=int,
        default=[],
        help="Add fixed-row fused FFNs for lengths >= 98304 (e.g. 16384 32000).",
    )
    parser.add_argument("--up-only", action="store_true")
    parser.add_argument("--prepack", action="store_true")
    parser.add_argument("--ffn-epilogue-mid", action="store_true")
    parser.add_argument(
        "--ffn-epilogue-tuned",
        action="store_true",
        help="Also time the SM89 row-group setting selected for each shape.",
    )
    parser.add_argument(
        "--config",
        nargs=6,
        type=int,
        default=CONFIG,
        metavar=("BM", "BN", "BK", "WARPS", "STAGES", "GROUP"),
    )
    args = parser.parse_args()
    if args.fused_tile_rows and args.up_only:
        parser.error("--fused-tile-rows requires both FFN projections")
    if any(n % 256 or not 4096 <= n <= 65536 for n in args.fused_tile_rows):
        parser.error("Fused tile rows must be multiples of 256 in [4096, 65536]")
    if min(*args.rows, args.samples, args.tile_rows, *args.config) <= 0:
        parser.error("Lengths and kernel parameters must be positive")
    if max(args.rows) * D >= 2**31:
        parser.error("The complete input must fit signed 32-bit element offsets")
    bm, bn, bk, warps, _, _ = args.config
    if min(bm, bn, bk) < 16:
        parser.error("BF16 dot requires BM, BN and BK of at least 16")
    if any(t & (t - 1) for t in (bm, bn, bk, warps)) or 2 * F % bn or D % bk:
        parser.error("Use power-of-two tiles dividing the projection widths")
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "seed": 974,
        "input": "random BF16, transformer_ref block 0 without LoRA",
        "config": args.config,
        "tile_rows": args.tile_rows,
        "fused_tile_rows": args.fused_tile_rows,
        "up_only": args.up_only,
        "prepack": args.prepack,
        "ffn_epilogue_tuned": args.ffn_epilogue_tuned,
        "ffn_epilogue_mid": args.ffn_epilogue_mid,
        "results": [],
    }
    output = (
        Path(tempfile.mkdtemp(prefix="swiglu-", dir=args.output_root)) / "results.json"
    )
    print(output, flush=True)
    torch.manual_seed(report["seed"])
    table = _checked_table()
    weights = load_weights(args.model_path, args.prepack)
    for n in args.rows:
        x = torch.randn((n, D), dtype=torch.bfloat16, device="cuda")
        result = measure(args, x, weights, table)
        report["results"].append(result)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(result, flush=True)
        del x


if __name__ == "__main__":
    main()
