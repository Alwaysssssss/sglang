# SPDX-License-Identifier: Apache-2.0
"""Measure a single H3 FFN on seeded inputs with checkpoint weights, without LoRA."""

import argparse
import json
import math
import tempfile
from functools import partial
from pathlib import Path
from statistics import median

import torch
from lightx2v.common import ops  # noqa: F401 - register H3 operators
from lightx2v.models.networks.minimax_h3.weights.transformer_weights import (
    MiniMaxH3FeedForwardWeights,
)
from runtime.faceswap.offload import ffn_policy
from runtime.faceswap.swiglu import _checked_table, _ff, _tile_rows, tiled_ff
from safetensors import safe_open


def load_weights(root):
    root = root / "transformer_ref"
    index = root / "diffusion_pytorch_model.safetensors.index.json"
    files = json.loads(index.read_text())["weight_map"]
    ff = MiniMaxH3FeedForwardWeights("transformer_blocks.0.ff", {})
    for p in (ff.in_proj, ff.out_proj):
        name = p.weight_name
        with safe_open(root / files[name], framework="pt", device="cpu") as f:
            p.weight = f.get_tensor(name).to("cuda", torch.bfloat16).t()
    return ff


def _compare(ref, actual):
    error = norm = max_abs = 0.0
    for a, b in zip(ref.split(4096), actual.split(4096), strict=True):
        diff = a.float() - b.float()
        error += diff.square().sum().item()
        norm += a.float().square().sum().item()
        max_abs = max(max_abs, diff.abs().max().item())
    relative = math.sqrt(error / norm)
    if not math.isfinite(relative):
        raise ValueError("Non-finite FFN output")
    return {"relative_l2": relative, "max_abs": max_abs}


def measure(weights, n, samples):
    x = torch.randn((n, 5376), dtype=torch.bfloat16, device="cuda")
    stats = {"tiled_calls": 0}
    normal = partial(_ff, None)
    adaptive = partial(tiled_ff, normal, stats)
    paths = {"full": normal, "adaptive": adaptive}
    ref = normal(weights, x)
    diff = _compare(ref, adaptive(weights, x))
    del ref

    results = {name: {"samples_ms": []} for name in paths}
    for i in range(samples):
        for name in list(paths)[:: (-1 if i % 2 else 1)]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            out = paths[name](weights, x)
            end.record()
            end.synchronize()
            peak = (torch.cuda.max_memory_allocated() - before) / 2**30
            record = results[name]
            record["peak_extra_gib"] = max(record.get("peak_extra_gib", 0), peak)
            record["samples_ms"].append(start.elapsed_time(end))
            del out
    if stats["tiled_calls"] != (samples + 1 if ffn_policy(n) == "stream_tiled" else 0):
        raise ValueError(f"Unexpected FFN dispatch: {stats}")
    for record in results.values():
        record["median_ms"] = median(record["samples_ms"])
    return {
        "rows": n,
        "tile_rows": _tile_rows(n) if stats["tiled_calls"] else None,
        "speedup": results["full"]["median_ms"] / results["adaptive"]["median_ms"],
        **diff,
        **results,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--rows", nargs="+", type=int, default=[33739, 98347, 127711, 224031]
    )
    parser.add_argument("--samples", type=int, default=6)
    args = parser.parse_args()
    if min(args.rows) < 1 or args.samples < 1:
        parser.error("Expected positive row and sample counts")
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "seed": 77,
        "input": "random BF16, transformer_ref block 0 without LoRA",
        "results": [],
    }
    output = (
        Path(tempfile.mkdtemp(prefix="ffn-", dir=args.output_root)) / "results.json"
    )
    torch.manual_seed(report["seed"])
    _checked_table(online=True)
    weights = load_weights(args.model_path)
    for n in args.rows:
        result = measure(weights, n, args.samples)
        print(n, result["speedup"], result["relative_l2"], flush=True)
        report["results"].append(result)
        output.write_text(json.dumps(report, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
