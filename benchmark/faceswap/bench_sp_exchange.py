# SPDX-License-Identifier: Apache-2.0
"""Time H3 SP QKV exchange, dense FA2 and output redistribution on synthetic BF16.

Run directly in the FaceSwap image with the selected GPUs visible, for example
python bench_sp_exchange.py --sp 4 --rows 33739 --suffix 15852 --output /tmp/sp.json
"""

import argparse
import json
import math
import os
import sys
from importlib import import_module
from itertools import accumulate, pairwise
from pathlib import Path
from statistics import median
from time import perf_counter

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)

import torch
from flash_attn import __version__ as fa_version
from flash_attn import flash_attn_func
from runtime.faceswap.parallel_exchange import Exchange
from runtime.faceswap.parallel_weights import row_slices


def sync(sp):
    for rank in range(sp):
        torch.cuda.synchronize(rank)


def variants(args):
    classes = {"current": Exchange}
    if args.candidate:
        module, name = args.candidate.split(":", 1)
        classes["candidate"] = getattr(import_module(module), name)
    cases = {}
    for group in args.groups:
        for label, cls in classes.items():
            exchange = cls(1, args.sp)
            if group != "auto":
                size = 56 // args.sp if group == "full" else int(group)
                exchange._group_heads = lambda rows, start, n=size: n
            cases[f"{label}/{group}"] = exchange
    return cases


def compare(outputs, expected):
    # Use small FP32 slices to bound verification memory on long sequences.
    error = norm = maximum = 0.0
    passed = True
    for rank, (out, ref) in enumerate(zip(outputs, expected, strict=True)):
        if out.shape != ref.shape or out.dtype != ref.dtype or out.device != ref.device:
            raise ValueError(
                f"Invalid local BF16 output shape, dtype or device on rank {rank}"
            )
        for i in range(0, len(out), 4096):
            x = out[i : i + 4096].float()
            y = ref[i : i + 4096].float()
            delta = (x - y).abs()
            error += delta.square().sum().item()
            norm += y.square().sum().item()
            maximum = max(maximum, delta.max().item())
            passed &= torch.allclose(x, y, atol=0.002, rtol=0.01)
    if not math.isfinite(error + norm):
        raise ValueError("Nonfinite SP attention prediction")
    return {
        "passed": passed,
        "relative_l2": math.sqrt(error / max(norm, 1e-30)),
        "max_abs": maximum,
    }


def measure(args, slices, start):
    rows = slices[-1].stop
    cases = variants(args)
    gen = torch.Generator(device="cuda:0").manual_seed(args.seed)
    q, k, v = [
        torch.randn((rows, 56, 128), generator=gen, device=0, dtype=torch.bfloat16)
        for _ in range(3)
    ]
    # Independent, unsharded FA2 reference. A target-only query still sees
    # every key and value. Some ranks can have no output rows in this case.
    ref = flash_attn_func(q[None, start:], k[None], v[None], causal=False)[0]
    shards, expected = [], []
    for rank, s in enumerate(slices):
        shards.append(tuple(t[s].to(rank, copy=True) for t in (q, k, v)))
        lo, hi = max(0, s.start - start), max(0, s.stop - start)
        expected.append(ref[lo:hi].to(rank, copy=True))
    del q, k, v, ref
    sync(args.sp)

    stats = {
        name: {"group_heads": ex._group_heads(rows, start), "samples_ms": []}
        for name, ex in cases.items()
    }
    for i in range(-args.warmup, args.samples):
        # Reverse both the group order and current/candidate order each round.
        for name in list(cases)[:: -1 if i % 2 else 1]:
            ex = cases[name]
            sync(args.sp)
            t0 = perf_counter()
            out = ex.attend(shards, query_start=start)
            sync(args.sp)
            elapsed = (perf_counter() - t0) * 1000
            if i == -args.warmup:
                stats[name].update(compare(out, expected))
            if i >= 0:
                stats[name]["samples_ms"].append(elapsed)
            del out
        if i == -args.warmup:
            del expected
    for data in stats.values():
        data["median_ms"] = median(data["samples_ms"])
    baseline = next(iter(stats))
    for name, data in stats.items():
        data["speedup"] = stats[baseline]["median_ms"] / data["median_ms"]
        print(
            f"SP{args.sp} Q={rows - start} KV={rows} {name} "
            f"{data['median_ms']:.3f} ms {data['speedup']:.3f}x "
            f"L2={data['relative_l2']:.3g} pass={data['passed']}",
            flush=True,
        )
    return {
        "query_start": start,
        "query_rows": rows - start,
        "baseline": baseline,
        "variants": stats,
    }


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sp", type=int, choices=(2, 4, 8), required=True)
    layout = p.add_mutually_exclusive_group()
    layout.add_argument("--rows", type=int, default=33739)
    layout.add_argument(
        "--lengths", type=int, nargs="+", help="Explicit rows per SP rank"
    )
    p.add_argument("--suffix", type=int, help="Also measure this many final query rows")
    p.add_argument("--groups", nargs="+", default=["auto", "full", "1", "2", "4", "7"])
    p.add_argument(
        "--candidate", metavar="MODULE:CLASS", help="Additional Exchange implementation"
    )
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.lengths:
        if len(args.lengths) != args.sp or min(args.lengths) < 1:
            p.error("--lengths must contain one positive row count per SP rank")
        offsets = accumulate(args.lengths, initial=0)
        slices = [slice(i, j) for i, j in pairwise(offsets)]
    else:
        if args.rows < args.sp:
            p.error("Expected at least one row per SP rank")
        slices = row_slices(args.rows, 1, args.sp)
    rows = slices[-1].stop
    if args.suffix is not None and not 0 < args.suffix < rows:
        p.error("--suffix must be positive and smaller than the total row count")
    if args.candidate and args.candidate.count(":") != 1:
        p.error("--candidate must be MODULE:CLASS")
    if min(args.warmup, args.samples) < 1:
        p.error("--warmup and --samples must be positive")
    for g in args.groups:
        if g not in ("auto", "full") and not (
            g.isdecimal() and 0 < int(g) <= 56 // args.sp
        ):
            p.error(f"--groups accepts auto, full or 1..{56 // args.sp} heads per rank")
    if torch.cuda.device_count() < args.sp:
        p.error(f"Expected at least {args.sp} visible CUDA devices")

    report = {
        "sp": args.sp,
        "rows": rows,
        "lengths": [s.stop - s.start for s in slices],
        "candidate": args.candidate,
        "seed": args.seed,
        "warmup": args.warmup,
        "samples": args.samples,
        "torch": torch.__version__,
        "flash_attn": fa_version,
        "gpus": [torch.cuda.get_device_name(i) for i in range(args.sp)],
        "reference": "single GPU BF16 FA2, atol=0.002, rtol=0.01",
        "results": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    passed = True
    for start in [0, rows - args.suffix] if args.suffix else [0]:
        result = measure(args, slices, start)
        report["results"].append(result)
        passed &= all(v["passed"] for v in result["variants"].values())
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
