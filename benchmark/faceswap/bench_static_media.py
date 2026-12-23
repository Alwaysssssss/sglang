# SPDX-License-Identifier: Apache-2.0
"""Time the hit path of one H3 block-zero attention with a warm media QKV cache."""

import argparse
import json
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

import flash_attn
import torch
from runtime.faceswap.sm89_attention import SM89Attention
from runtime.faceswap.static_attention import StaticMedia, install_static_attention


def compare(ref, result):
    assert ref.shape == result.shape and ref.dtype == result.dtype == torch.bfloat16
    hi = sse = norm = 0.0
    for a, b in zip(ref.split(2048), result.split(2048), strict=True):
        x = a.float()
        err = x - b.float()
        hi = max(hi, err.abs().max().item())
        sse += err.square().sum().item()
        norm += x.square().sum().item()
    assert math.isfinite(sse + norm)
    return {"max_abs": hi, "relative_l2": math.sqrt(sse / norm)}


def event(fn):
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


@torch.no_grad()
def measure(partial, rows, static_rows, target_rows, pairs):
    lo = rows - static_rows - target_rows
    gen = torch.Generator(device="cuda").manual_seed(1701)

    def inputs(n):
        return tuple(
            torch.randn(n, 56, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
            for _ in range(3)
        )

    fixed = inputs(static_rows)
    dynamic = inputs(rows - static_rows)
    kernel = SM89Attention(wide_kv=64, static=True, variant="no_lse")
    media = StaticMedia(partial)
    stats = {"static_attention_builds": 0, "static_attention_hits": 0}

    def join(start):
        return tuple(
            torch.cat((x[:lo], f, x[lo:]))
            for x, f in zip(dynamic[start:], fixed[start:], strict=True)
        )

    def baseline():
        return kernel(*join(0))

    def hit():
        k, v = join(1)
        return media.apply(fixed, dynamic, k, v, lo, stats)

    print(
        f"rows={rows}, media={static_rows}, text={lo}, target={target_rows}", flush=True
    )
    baseline()
    hit()  # Populate the media→media cache. Cold build is excluded.
    ref = baseline()
    out = hit()
    errors = compare(ref, out)
    errors["media_subset"] = compare(
        ref[lo : lo + static_rows], out[lo : lo + static_rows]
    )
    errors["target_subset"] = compare(ref[-target_rows:], out[-target_rows:])
    del ref, out
    print("errors", errors, flush=True)
    event(baseline)
    event(hit)
    a, b = [], []
    for i in range(pairs):
        if i % 2:
            t_b, t_a = event(hit), event(baseline)
        else:
            t_a, t_b = event(baseline), event(hit)
        a.append(t_a)
        b.append(t_b)
        print(
            i, round(t_a, 3), round(t_b, 3), round(100 * (1 - t_b / t_a), 3), flush=True
        )
    assert (
        stats["static_attention_builds"] == 1
        and stats["static_attention_hits"] == pairs + 2
    )
    t_a, t_b = statistics.median(a), statistics.median(b)
    result = {
        "rows": rows,
        "media": static_rows,
        "text": lo,
        "target": target_rows,
        "pairs": pairs,
        "timings_ms": {"a_qkv_sm89": a, "b_kv_media_hit": b},
        "a_median_ms": t_a,
        "b_median_ms": t_b,
        "hit_saved_pct": 100 * (1 - t_b / t_a),
        "wins": sum(y < x for x, y in zip(a, b, strict=True)),
        "stats": stats,
        "errors": errors,
    }
    print(
        "medians",
        round(t_a, 3),
        round(t_b, 3),
        "saved",
        round(result["hit_saved_pct"], 3),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--frames", type=int, choices=(90, 362), nargs="+", default=[90, 362]
    )
    parser.add_argument("--samples", type=int)
    args = parser.parse_args()
    if args.samples is not None and args.samples < 1:
        parser.error("Use a positive number of pairs")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (8, 9):
        parser.error("Select one SM89 device")
    mod = SimpleNamespace()
    if not install_static_attention(mod):
        raise RuntimeError("Partial attention unavailable")
    d = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "flash_attn": flash_attn.__version__,
        "seed": 1701,
        "heads": 56,
        "head_dim": 128,
        "dtype": "bfloat16",
        "order": "ABBA",
        "baseline": "static no_lse width 64",
        "candidate": "StaticMedia.apply warm hit incl. join K/V and output",
        "warmup": True,
    }
    for frames, rows, media, target, pairs in [
        (90, 33739, 16428, 15852, 12),
        (362, 127711, 63414, 62838, 6),
    ]:
        if frames not in args.frames:
            continue
        d[str(frames)] = measure(
            mod._faceswap_partial_attention, rows, media, target, args.samples or pairs
        )
        args.output.write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    main()
