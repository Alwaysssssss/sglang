# SPDX-License-Identifier: Apache-2.0
"""H3 output GEMM + residual + next RMSNorm and AdaLN in single-GPU BF16.

Run with the H3 worker image and multimodal_gen on PYTHONPATH.
Use --model-path /path/to/MiniMax-H3 --output /path/to/report.json.
Default tiles match the experimental residual_gemm_scope. With --configs,
provide one or more BM,BN,BK,warps,stages,group tuples, e.g. 128,128,32,4,3,24.
The errors describe the gated residual first and then the normalized result.
"""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton
from bench_swiglu_epilogue import compare
from runtime.faceswap.fused_norm import fused_norm
from runtime.faceswap.residual_gemm import ATTN_K, FFN_K, D, config_for, project
from safetensors import safe_open


def weights(root, kind):
    root = root / "transformer_ref"
    files = json.loads(
        (root / "diffusion_pytorch_model.safetensors.index.json").read_text()
    )["weight_map"]

    def load(key):
        with safe_open(root / files[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).to("cuda", torch.bfloat16)

    if kind == "attn":
        return load("transformer_blocks.0.attn.to_out.0.weight"), load(
            "transformer_blocks.0.norm2.weight"
        )
    return load("transformer_blocks.0.ff.net.2.weight"), load(
        "transformer_blocks.1.norm1.weight"
    )


def measure(args, kind, n):
    w, norm = weights(args.model_path, kind)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)

    def rand(r, c):
        return torch.randn((r, c), dtype=torch.bfloat16, device="cuda", generator=gen)

    x = rand(n, ATTN_K if kind == "attn" else FFN_K)
    skip = rand(n, D)
    ids = torch.arange(n, device="cuda", dtype=torch.long) * 9 // n
    shifts, gates, _, _ = rand(9, 6 * D).split((2 * D, D, 2 * D, D), 1)

    def run(config):
        if config is None:
            return fused_norm(x @ w.T, norm, shifts, ids, skip, gates)
        out = project(x, w, skip, gates, ids, config)
        return out, fused_norm(out, norm, shifts, ids)[1]

    paths = {"original": None}
    for cfg in args.configs or [",".join(map(str, config_for(x.shape[1])))]:
        c = tuple(map(int, cfg.split(",")))
        paths[cfg] = c
    ref = run(None)
    stats = {"original": {"ms": []}}
    for name, c in list(paths.items())[1:]:
        try:
            actual = run(c)
            errors = [
                compare(a[: args.check_rows], b[: args.check_rows])
                for a, b in zip(ref, actual)
            ]
            stats[name] = {"ms": [], "errors": errors}
            del actual
        except triton.runtime.errors.OutOfResources as exc:
            print(name, exc)
            del paths[name]
    del ref
    names = list(paths)
    for _ in range(2):
        for k in names:
            run(paths[k])
    for i in range(args.samples):
        shift = (i // 2) % len(names)
        order = names[shift:] + names[:shift]
        for k in order[:: (-1 if i % 2 else 1)]:
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            out = run(paths[k])
            end.record()
            end.synchronize()
            stats[k]["ms"].append(start.elapsed_time(end))
            del out
    for v in stats.values():
        v["median_ms"] = median(v["ms"])
        ratios = [a / b for a, b in zip(v["ms"], stats["original"]["ms"])]
        v["paired_saved_pct"] = 100 * (1 - median(ratios))
        v["wins"] = sum(z < 1 for z in ratios)
    for k, v in sorted(stats.items(), key=lambda kv: kv[1]["median_ms"]):
        print(
            kind,
            n,
            k,
            round(v["median_ms"], 3),
            round(v["paired_saved_pct"], 3),
            v["wins"],
            [z["relative_l2"] for z in v.get("errors", [])],
        )
    return stats


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--kind", nargs="+", choices=("attn", "ffn"), default=["attn", "ffn"]
    )
    p.add_argument("--rows", nargs="+", type=int, default=[33739, 127711])
    p.add_argument("--check-rows", type=int, default=None)
    p.add_argument("--seed", type=int, default=109)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--configs", nargs="+")
    args = p.parse_args()
    if min(*args.rows, args.samples) < 1 or max(args.rows) * FFN_K >= 2**31:
        p.error("Use positive sample and row counts with input offsets below 2^31")
    if args.check_rows is not None and args.check_rows < 1:
        p.error("Use a positive validation row count")
    for cfg in args.configs or []:
        try:
            bm, bn, bk, warps, stages, g = map(int, cfg.split(","))
        except ValueError:
            p.error("Expected six comma-separated integers per configuration")
        if (
            min(bm, bn, bk) < 16
            or min(warps, stages, g) < 1
            or D % bn
            or ATTN_K % bk
            or any(a & (a - 1) for a in (bm, bn, bk, warps))
        ):
            p.error("Invalid tile or warp parameters")
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "input": "random BF16, transformer_ref block 0 without LoRA",
        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "args": vars(args),
        "results": {},
    }
    for n in args.rows:
        for k in args.kind:
            report["results"][f"{k}_{n}"] = measure(args, k, n)
            args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
