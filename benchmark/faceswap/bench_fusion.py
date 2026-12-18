# SPDX-License-Identifier: Apache-2.0
"""Matched CUDA-event measurements for the H3 FaceSwap fusion paths."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from runtime.faceswap import fp8, fused_norm, modulation, sage_v, swiglu


def _compare(before, after, samples):
    # Treat FP8 storage and BF16 signed zero as bits. Compare scales too.
    def bits(x):
        return x.reshape(-1).view(torch.uint8)

    baseline, candidate = before(), after()
    for x, y in zip(baseline, candidate, strict=True):
        if (
            x.shape != y.shape
            or x.dtype != y.dtype
            or not torch.equal(bits(x), bits(y))
        ):
            raise AssertionError("Fused output differs from the unfused path")
    del baseline, candidate
    for _ in range(3):
        before()
        after()
    torch.cuda.synchronize()
    times = {"before": [], "after": []}
    calls = (("before", before), ("after", after))
    for i in range(samples):
        for name, fn in calls if i % 2 == 0 else reversed(calls):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            fn()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end))
    return {
        "equal": True,
        "before_ms": median(times["before"]),
        "after_ms": median(times["after"]),
        "samples_ms": times,
    }


@torch.inference_mode()
def benchmark(rows, samples):
    generator = torch.Generator(device="cuda").manual_seed(42)

    def rand(*size):
        return torch.randn(
            *size, device="cuda", generator=generator, dtype=torch.bfloat16
        )

    x, residual, weight = rand(rows, 5376), rand(rows, 5376), rand(5376)
    shift, _, _, gate = rand(4, 32256).split((10752, 5376, 10752, 5376), 1)
    indices = torch.arange(rows, device="cuda") % 4

    def separate():
        hidden = modulation.modulate(x, gate, indices, residual)
        return hidden, fused_norm.fused_norm(hidden, weight, shift, indices)[1]

    def combined(quantize=None):
        return fused_norm.fused_norm(
            x, weight, shift, indices, residual, gate, quantize=quantize
        )

    stats = {"cross_block": _compare(separate, combined, samples)}
    stats["norm_to_fp8"] = _compare(
        lambda: fp8._quantize(combined()[1]),
        lambda: combined(fp8._quantize)[1],
        samples,
    )
    table = swiglu._checked_table()
    projected = rand(rows, 28672)
    stats["swiglu_to_fp8"] = _compare(
        lambda: fp8._quantize(swiglu._activate(projected, table)),
        lambda: swiglu._activate(projected, table, quantize=fp8._quantize),
        samples,
    )
    projected = None  # Release the wide FFN buffer before allocating QKV.
    from sageattention import sageattn_qk_int8_pv_fp8_cuda as original
    from sageattention.quant import per_channel_fp8

    fused = sage_v.install(original)
    if fused is original:
        raise RuntimeError("SageAttention V fusion unavailable on this device")
    q, k, v = (rand(1, rows, 56, 128) for _ in range(3))
    stats["v_pack"] = _compare(
        lambda: per_channel_fp8(v, tensor_layout="NHD", smooth_v=False)[:2],
        lambda: sage_v._pack(v),
        samples,
    )

    def attention(fn):
        return (
            fn(
                q,
                k,
                v,
                tensor_layout="NHD",
                qk_quant_gran="per_warp",
                pv_accum_dtype="fp32+fp32",
            ),
        )

    stats["attention"] = _compare(
        lambda: attention(original), lambda: attention(fused), samples
    )
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=33739, help="Packed sequence length")
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    if args.rows < 257 or args.rows * 14336 >= 2**31 or args.samples < 2:
        p.error("Use 257–149796 rows and at least two samples")
    results = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "rows": args.rows,
        "synthetic": True,
        "operators": benchmark(args.rows, args.samples),
    }
    for key, stat in results["operators"].items():
        print(f"{key}  {stat['before_ms']:.4f} ms -> {stat['after_ms']:.4f} ms")
    args.output_root.mkdir(parents=True, exist_ok=True)
    path = args.output_root / f"fusion-{args.rows}.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
