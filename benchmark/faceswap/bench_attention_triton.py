# SPDX-License-Identifier: Apache-2.0
"""Benchmark exact dense H3 BF16 attention against varlen FA2 on one GPU.

Use the FaceSwap service image with one GPU visible. Timings cover complete
attention with synthetic BF16 Q/K/V. Projections and normalization are excluded.

python bench_attention_triton.py --sm89 --rows 33739 --suffix 15852 --samples 12 --output /tmp/sm89.json
python bench_attention_triton.py --rows 10248 --suffix 4106 --seed 1931 --samples 48 --specs 128x64x8x3 --output /tmp/22verify.json
python bench_attention_triton.py --rows 33739 --suffix 15852 --samples 8 --output /tmp/90.json
python bench_attention_triton.py --rows 127711 --suffix 62838 --samples 6 --specs 128x32x4x2 128x64x8x3 --output /tmp/362.json
"""

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import median

import flash_attn
import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources


@triton.jit
def _attend(
    Q,
    K,
    V,
    O,
    nq,
    nk,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # Q, K, V: [rows, 56, 128]. The suffix Q may be shorter than K,V.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    d = tl.arange(0, 128)
    h = tl.program_id(1) * 128
    qo = m[:, None] * 7168 + h + d[None, :]
    q = tl.load(Q + qo, m[:, None] < nq, 0.0)
    scale: tl.constexpr = 0.12751743082459868  # log2(e)/sqrt(128)

    # Peel off the final tile so the main loop needs no key masks.
    tail = (nk - 1) // BN * BN
    n = tl.arange(0, BN)
    kn = n[:, None] * 7168 + h + d[None, :]
    active = n + tail < nk
    k = tl.load(K + tail * 7168 + kn, active[:, None], 0.0)
    v = tl.load(V + tail * 7168 + kn, active[:, None], 0.0)
    scores = tl.dot(q, tl.trans(k))
    scores = tl.where(active[None, :], scores, -float("inf"))
    maxima = tl.max(scores, 1) * scale
    probs = tl.exp2(scores * scale - maxima[:, None])
    denom = tl.sum(probs, 1)
    nums = tl.dot(probs.to(tl.bfloat16), v)

    # Both reductions accumulate in FP32. Like FA2, the second tensor-core
    # multiply takes BF16 probabilities, while the denominator uses FP32.
    for b in range(0, tail, BN):
        start = tail - BN - b
        k = tl.load(K + start * 7168 + kn)
        scores = tl.dot(q, tl.trans(k))
        peak = tl.maximum(maxima, tl.max(scores, 1) * scale)
        probs = tl.exp2(scores * scale - peak[:, None])
        factors = tl.exp2(maxima - peak)
        v = tl.load(V + start * 7168 + kn)
        nums = tl.dot(probs.to(tl.bfloat16), v, nums * factors[:, None])
        denom = tl.sum(probs, 1) + denom * factors
        maxima = peak
    tl.store(O + qo, (nums / denom[:, None]).to(tl.bfloat16), m[:, None] < nq)


def _triton_attention(q, k, v, spec):
    bm, bn, warps, stages = spec
    out = torch.empty_like(q)
    kernel = _attend[(triton.cdiv(len(q), bm), 56)](
        q, k, v, out, len(q), len(k), bm, bn, num_warps=warps, num_stages=stages
    )
    return out, kernel


def compare(x, y):
    error = norm = maximum = 0.0
    for a, b in zip(x.split(2048), y.split(2048), strict=True):
        delta = a.float() - b.float()
        maximum = max(maximum, delta.abs().max().item())
        error += delta.square().sum().item()
        norm += b.float().square().sum().item()
    if not math.isfinite(error + norm):
        raise ValueError("Non-finite attention outputs")
    return {
        "relative_l2": math.sqrt(error / max(norm, 1e-30)),
        "max_abs": maximum,
        "bitwise_equal": torch.equal(x.view(torch.int16), y.view(torch.int16)),
    }


def measure(q, k, v, specs, samples, sm89=None, wide=None, *, variants=None):
    cu_q, cu_k = [
        torch.tensor((0, n), device=q.device, dtype=torch.int32)
        for n in (len(q), len(k))
    ]

    def fa2():
        return flash_attn.flash_attn_varlen_func(
            q, k, v, cu_q, cu_k, len(q), len(k), causal=False
        )

    ref = fa2()
    runs = {"fa2": fa2}
    results = {"fa2": {"samples_ms": []}}
    for name, kernel in (variants or {"sm89": sm89, "wide": wide}).items():
        if kernel is None:
            continue

        def native(kernel=kernel):
            out = kernel(q, k, v)
            if out is None:
                raise RuntimeError("SM89 kernel declined this shape or device")
            return out

        runs[name] = native
        results[name] = {**compare(native(), ref), "samples_ms": []}
        print(name, results[name])

    for spec in specs:
        name = "x".join(map(str, spec))
        try:
            out, kernel = _triton_attention(q, k, v, spec)
        except OutOfResources as e:
            print(name, str(e))
            continue
        row = {
            **compare(out, ref),
            "shared_bytes": kernel.metadata.shared,
            "regs": kernel.n_regs,
            "spills": kernel.n_spills,
            "samples_ms": [],
        }
        print(name, row)
        del out
        results[name] = row
        runs[name] = lambda spec=spec: _triton_attention(q, k, v, spec)[0]
    del ref
    if len(runs) == 1:
        raise RuntimeError("All proposed Triton configurations exceeded GPU resources")
    # Compilations and correctness checks are outside the timed region.
    # Reverse the order every round to reduce bias from clock changes.
    for i in range(samples):
        for name in list(runs)[:: -1 if i % 2 else 1]:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            runs[name]()
            end.record()
            end.synchronize()
            results[name]["samples_ms"].append(start.elapsed_time(end))
    for name, row in results.items():
        ms = row["median_ms"] = median(row["samples_ms"])
        row["speedup"] = results["fa2"]["median_ms"] / ms
        if name != "fa2":
            row["wins_vs_fa2"] = sum(
                candidate < baseline
                for candidate, baseline in zip(
                    row["samples_ms"], results["fa2"]["samples_ms"], strict=True
                )
            )
        print(f"{len(q)}x{len(k)} {name:18} {ms:8.3f} ms {row['speedup']:.3f}x")
    return results


def parse_spec(value):
    try:
        bm, bn, warps, stages = map(int, value.split("x"))
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            "Expected four numbers, e.g. 128x32x4x2"
        ) from e
    if bm not in (64, 128, 256) or bn not in (16, 32, 64, 128):
        raise argparse.ArgumentTypeError("Unsupported tile size")
    if warps not in (4, 8) or not 1 <= stages <= 5:
        raise argparse.ArgumentTypeError("Expected 4 or 8 warps and 1 to 5 stages")
    return bm, bn, warps, stages


def parse_shape(value):
    try:
        rows, suffix = map(int, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected KV_rows:target_rows") from exc
    if not 0 < suffix < rows <= 262144:
        raise argparse.ArgumentTypeError("Expected 0 < target_rows < KV_rows <= 262144")
    return rows, suffix


def sweep(args, kernel_type):
    modes = (False, True) if args.sm89_static else (False,)
    variants = {
        ("static_" if static else "") + tile: kernel_type(
            path=args.sm89, wide_kv=width, static=static
        )
        for static in modes
        for tile, width in (("128x32", 0), ("256x32", 32), ("256x64", 64))
    }
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "seed": args.seed,
        "samples": args.samples,
        "shapes": [],
    }
    for rows, suffix in args.sm89_sweep:
        q, k, v = [
            torch.randn(
                (rows, 56, 128), dtype=torch.bfloat16, device="cuda", generator=gen
            )
            for _ in range(3)
        ]
        row = {"rows": rows, "suffix": suffix}
        for key, query in (("full", q), ("suffix_q", q[-suffix:])):
            row[key] = measure(query, k, v, [], args.samples, variants=variants)
        report["shapes"].append(row)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        del query, q, k, v


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=33739)
    p.add_argument("--suffix", type=int)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--seed", type=int, default=974)
    p.add_argument("--sm89-wide-kv", choices=(0, 32, 64), type=int, default=0)
    p.add_argument(
        "--sm89-sweep",
        nargs="+",
        type=parse_shape,
        metavar="ROWS:SUFFIX",
        help="Compare all H3 tiles to FA2 for each full and final-layer shape.",
    )
    p.add_argument(
        "--sm89-static",
        action="store_true",
        help="Also compare the specialized layout variants in a sweep.",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--sm89",
        nargs="?",
        const="/opt/faceswap-sm89.so",
        metavar="LIBRARY",
        help="Compare only the SM89 H3 shared library and FA2",
    )
    mode.add_argument(
        "--specs",
        nargs="+",
        type=parse_spec,
        default=[(128, 32, 4, 2), (128, 32, 8, 3), (128, 64, 8, 3), (128, 16, 4, 3)],
        help="Q tile x KV tile x warps x stages, e.g. 128x32x4x2",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if (args.sm89_wide_kv or args.sm89_sweep) and not args.sm89:
        p.error("--sm89-wide-kv and --sm89-sweep require --sm89")
    if args.sm89_static and not args.sm89_sweep:
        p.error("--sm89-static requires --sm89-sweep")
    if args.sm89_sweep and (args.sm89_wide_kv or args.suffix is not None):
        p.error("--sm89-sweep supplies all tile and suffix settings")
    if not 0 < args.rows <= 262144 or args.samples < 1:
        p.error("Use 1-262144 rows and a positive sample count")
    if args.suffix is not None and not 0 < args.suffix < args.rows:
        p.error("Suffix must be shorter than the full sequence")
    specs = [] if args.sm89 else list(dict.fromkeys(args.specs))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    sm89 = None
    wide = None
    if args.sm89:
        sys.path.insert(
            0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
        )
        from runtime.faceswap.sm89_attention import SM89Attention

        if args.sm89_sweep:
            return sweep(args, SM89Attention)
        sm89 = SM89Attention(path=args.sm89)
        if args.sm89_wide_kv:
            wide = SM89Attention(path=args.sm89, wide_kv=args.sm89_wide_kv)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    q, k, v = [
        torch.randn(
            (args.rows, 56, 128), dtype=torch.bfloat16, device="cuda", generator=gen
        )
        for _ in range(3)
    ]
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "flash_attn": flash_attn.__version__,
        "seed": args.seed,
        "rows": args.rows,
        "suffix": args.suffix,
        "samples": args.samples,
        "specs": specs,
        "sm89_library": args.sm89,
        "sm89_wide_kv": args.sm89_wide_kv,
        "full": measure(q, k, v, specs, args.samples, sm89, wide),
    }
    if args.suffix:
        report["suffix_q"] = measure(
            q[-args.suffix :], k, v, specs, args.samples, sm89, wide
        )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
