# SPDX-License-Identifier: Apache-2.0
"""Single-GPU, paired H3 forward benchmarks with identical BF16 inputs."""

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.sm89_attention import SM89Attention


def _pack(t):
    return t.transpose(0, 1).contiguous().transpose(0, 1)


@torch.inference_mode()
def measure(args, m):
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    q, k, v = (
        torch.randn(
            n, 56, 128, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        for n in (m, args.rows, args.rows)
    )
    variants = list(args.variants)
    if args.width != 32 and "prefetch" in variants:
        variants.remove("prefetch")
    packed_k = _pack(k) if any(x.startswith("packed") for x in variants) else None
    packed_v = _pack(v) if "packed_kv" in variants else None
    jobs = {}
    for name in ["base", *variants]:
        # packed_k measures V packing in the timed region. packed_kv measures
        # the attention kernel alone. head_major includes both transposes.
        variant = "head_major" if name.startswith("packed") else name
        kernel = SM89Attention(
            args.library, wide_kv=args.width, static=True, variant=variant
        )
        key = packed_k if name.startswith("packed") else k
        value = packed_v if name == "packed_kv" else v
        jobs[name] = (kernel, key, value)

    def run(name):
        kernel, key, value = jobs[name]
        y = kernel(q, key, value)
        if y is None:
            raise RuntimeError(f"{name} unexpectedly fell back")
        return y

    ref = run("base")
    data = {}
    print(f"m={m}, n={args.rows}, width={args.width}", flush=True)
    for name in jobs:
        result = run(name)
        if not torch.equal(ref.view(torch.int16), result.view(torch.int16)):
            raise ValueError(f"{name} differs from static baseline")
        data[name] = {"bitwise": True, "samples_ms": []}
        del result
    del ref
    order = list(jobs)
    for i in range(args.samples):
        for name in order if i % 2 == 0 else reversed(order):
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            run(name)
            b.record()
            b.synchronize()
            data[name]["samples_ms"].append(a.elapsed_time(b))
    base = data["base"]
    for name, record in data.items():
        times = record["samples_ms"]
        record["median_ms"] = statistics.median(times)
        record["wins"] = sum(
            t < b for t, b in zip(times, base["samples_ms"], strict=True)
        )
        record["savings_pct"] = 100 * (1 - record["median_ms"] / base["median_ms"])
        print(
            name,
            round(record["median_ms"], 3),
            round(record["savings_pct"], 3),
            record["wins"],
            flush=True,
        )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=33739)
    parser.add_argument("--suffix", type=int)
    parser.add_argument("--width", type=int, choices=(0, 32, 64), default=32)
    parser.add_argument("--library", default="/opt/faceswap-sm89.so")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=731)
    names = ("no_lse", "head_major", "packed_k", "packed_kv", "prefetch", "grouped")
    parser.add_argument("--variants", nargs="+", choices=names, default=names)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not (
        0
        < (args.suffix if args.suffix is not None else args.rows)
        <= args.rows
        <= 1 << 20
    ):
        parser.error("expected 1 <= suffix <= rows <= 2^20")
    if args.samples <= 0:
        parser.error("expected a positive sample count")
    result = {"gpu": torch.cuda.get_device_name(), "options": vars(args)}
    for m in [args.rows] + ([args.suffix] if args.suffix else []):
        result[str(m)] = measure(args, m)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
