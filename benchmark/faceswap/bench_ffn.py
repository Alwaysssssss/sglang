# SPDX-License-Identifier: Apache-2.0
"""Measure a single H3 FFN on seeded inputs with checkpoint weights, without LoRA."""

import argparse
import json
import math
import tempfile
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
from lightx2v.common import ops  # noqa: F401 - register H3 operators
from lightx2v.models.networks.minimax_h3.weights.transformer_weights import (
    MiniMaxH3FeedForwardWeights,
)
from runtime.faceswap.offload import ffn_policy
from runtime.faceswap.swiglu import _checked_table, _ff, tiled_ff, tiled_ffn_scope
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


def _measure(weights, x, samples, paths):
    ref = paths["full"](weights, x)
    results = {name: {"samples_ms": []} for name in paths}
    for name, path in paths.items():
        if name != "full":
            results[name].update(_compare(ref, path(weights, x)))
    del ref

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
    for record in results.values():
        record["median_ms"] = median(record["samples_ms"])
    return results


def measure(weights, n, samples, *, limits=None, table=None):
    x = torch.randn((n, 5376), dtype=torch.bfloat16, device="cuda")
    normal = partial(_ff, table)
    paths = {"full": normal}
    dispatch = {}
    with ExitStack() as scopes:
        if limits:
            # Give each limit its own request scope, sharing the exact same
            # BF16 table, checkpoint weights and hidden states as the baseline.
            for limit in limits:
                name = f"tiled_{limit}"
                tr = SimpleNamespace(_ff=normal)
                runner = SimpleNamespace(
                    model=SimpleNamespace(transformer_infer=tr),
                    denoise_stats={"rows": n},
                )
                scopes.enter_context(tiled_ffn_scope(runner, limit))
                paths[name] = tr._ff
                dispatch[name] = runner.denoise_stats["ffn_tiling"]
        else:
            dispatch["adaptive"] = {"tiled_calls": 0}
            paths["adaptive"] = partial(tiled_ff, normal, dispatch["adaptive"])
        results = _measure(weights, x, samples, paths)

    expected = samples + 1 if ffn_policy(n) == "stream_tiled" else 0
    for name, stats in dispatch.items():
        if stats["tiled_calls"] != expected:
            raise ValueError(f"Unexpected FFN dispatch: {stats}")
        if limits:
            if expected and not stats.get("lookup_table"):
                raise ValueError(f"Missing SiLU table: {stats}")
            results[name]["dispatch"] = stats
            results[name]["speedup"] = (
                results["full"]["median_ms"] / results[name]["median_ms"]
            )
    if limits:
        return {"rows": n, **results}

    # Keep the original online benchmark's report schema.
    adaptive = results["adaptive"]
    return {
        "rows": n,
        "tile_rows": dispatch["adaptive"].get("max_tile_rows"),
        "speedup": results["full"]["median_ms"] / adaptive["median_ms"],
        "relative_l2": adaptive.pop("relative_l2"),
        "max_abs": adaptive.pop("max_abs"),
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
    parser.add_argument(
        "--tile-rows",
        nargs="+",
        type=int,
        help="Compare cached SiLU with these FFN tile limits. Omit for online adaptive FFN.",
    )
    args = parser.parse_args()
    if min(args.rows) < 1 or args.samples < 1:
        parser.error("Expected positive row and sample counts")
    if args.tile_rows and (
        len(set(args.tile_rows)) != len(args.tile_rows)
        or any(not 4096 <= n <= 65536 or n % 256 for n in args.tile_rows)
    ):
        parser.error("Tile limits must be distinct multiples of 256 in [4096, 65536]")
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "seed": 77,
        "input": "random BF16, transformer_ref block 0 without LoRA",
        "lookup_table": bool(args.tile_rows),
        "tile_limits": args.tile_rows,
        "samples": args.samples,
        "results": [],
    }
    output = (
        Path(tempfile.mkdtemp(prefix="ffn-", dir=args.output_root)) / "results.json"
    )
    torch.manual_seed(report["seed"])
    table = _checked_table(online=not args.tile_rows)
    weights = load_weights(args.model_path)
    for n in args.rows:
        result = measure(weights, n, args.samples, limits=args.tile_rows, table=table)
        if args.tile_rows:
            for limit in args.tile_rows:
                row = result[f"tiled_{limit}"]
                print(n, limit, row["speedup"], row["relative_l2"], flush=True)
        else:
            print(n, result["speedup"], result["relative_l2"], flush=True)
        report["results"].append(result)
        output.write_text(json.dumps(report, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
