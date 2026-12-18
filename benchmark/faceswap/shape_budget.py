# SPDX-License-Identifier: Apache-2.0
"""Estimate H3 full --no-cache matrix work on one L40S. CSV goes to stdout.

The 29-step estimate covers QKV, QK^T, AV, the output projection and both FFN
projections at dense BF16 peak. It excludes softmax, normalization, other model
work, transfers and media processing. The FFN column counts live BF16 tensors
before chunking. Neither column predicts measured latency or whether a job fits.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.offload import ffn_policy

# NVIDIA L40S dense BF16 peak, https://www.nvidia.com/en-us/data-center/l40s/
PEAK_FLOPS = 362.05e12
FRAMES = range(22, 363, 17)
BLOCKS, STEPS = 50, 29
HIDDEN, ATTENTION, FFN = 5376, 56 * 128, 14336


def fit_canvas(width, height):
    """Match prepare_headswap_inputs.fit_canvas on display-oriented video."""
    if min(width, height) <= 0:
        raise ValueError("Source dimensions must be positive")
    ratio = min(1024 / width, 1024 / height)
    return tuple(max(32, round(d * ratio) // 32 * 32) for d in (width, height))


def estimate(frames, width, height, text_rows):
    """Use the prepared canvas, one matching head and one full silent guide."""
    if frames not in FRAMES:
        raise ValueError("Expected 17k+5 frames in [22, 362]")
    if any(d not in range(32, 1025, 32) for d in (width, height)):
        raise ValueError("Canvas dimensions must be multiples of 32 in [32, 1024]")
    if text_rows <= 0:
        raise ValueError("Expected positive text rows")

    # packing_ref2av.py packs the guide and target with identical geometry.
    patches = (width // 32) * (height // 32)
    latents = (frames - 5) // 17 * 5 + 2
    target = latents * patches + 2 * round(frames / 24 * 40)
    packed = text_rows + patches + 2 * target

    # full slices the last block's queries AFTER Q/K/V projections. K and V
    # always span the full sequence. Count two FLOPs per multiply-add.
    queries = (BLOCKS - 1) * packed + target
    attn = 4 * ATTENTION * packed * queries
    qkv = 2 * HIDDEN * 3 * ATTENTION * BLOCKS * packed
    out_and_ffn = 2 * HIDDEN * (ATTENTION + 3 * FFN) * queries
    total = attn + qkv + out_and_ffn
    # Up projection, SwiGLU output, residual, FFN input and down projection.
    ffn_bytes = 2 * packed * (2 * FFN + FFN + 3 * HIDDEN)
    return {
        "frames": frames,
        "height": height,
        "width": width,
        "text_rows": text_rows,
        "packed_rows": packed,
        "last_q_rows": target,
        "ffn_policy_before_memory_check": ffn_policy(packed),
        "tiled_calls_per_step": (BLOCKS - 1) * (ffn_policy(packed) == "stream_tiled")
        + int(ffn_policy(target) == "stream_tiled"),
        "attention_flops_pct": 100 * attn / total,
        "ideal_matmul_s": STEPS * total / PEAK_FLOPS,
        "unchunked_ffn_gib": ffn_bytes / 2**30,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument(
        "--source-size",
        nargs=2,
        type=int,
        metavar=("W", "H"),
        help="Source video in display orientation, fitted into 1024x1024",
    )
    sizes.add_argument(
        "--canvas",
        nargs=2,
        type=int,
        metavar=("W", "H"),
        help="Already prepared canvas without resizing (default 1024 576)",
    )
    parser.add_argument(
        "--text-rows",
        type=int,
        help="Actual 'text' from the H3 packed layout log, including vision tokens. "
        "Default assumes 1460 for case1 and 1459 for case2.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=FRAMES,
        help="One or more lengths (default all 21 lengths from 22 to 362)",
    )
    args = parser.parse_args(argv)
    try:
        width, height = args.canvas or (1024, 576)
        if args.source_size:
            width, height = fit_canvas(*args.source_size)
        rows = []
        for frames in args.frames:
            text = args.text_rows
            if text is None:
                text = 1460 if frames in (22, 39) else 1459
            rows.append(estimate(frames, width, height, text))
    except ValueError as exc:
        parser.error(str(exc))
    if args.text_rows is None:
        print(
            "Using text rows from the 1024x576 fixtures. Supply --text-rows for "
            "a different prompt, head or canvas.",
            file=sys.stderr,
        )
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
        )


if __name__ == "__main__":
    main()
