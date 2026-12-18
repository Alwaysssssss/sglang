# SPDX-License-Identifier: Apache-2.0
"""Select H3 BF16 GEMM algorithms on synthetic operands, outside serving."""

import argparse
import json
import random
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median

import torch
from runtime.faceswap.blaslt import (
    PROJECTIONS,
    BlasLt,
    LtError,
    Projection,
    environment,
    shape_key,
)


def _time(fn):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    fn()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 2


def _gain(pairs):
    return 100 * (1 - median(candidate / native for native, candidate in pairs))


def _wins(pairs):
    return sum(candidate < native for native, candidate in pairs)


def _gate(pairs):
    return _gain(pairs) >= 1 and _wins(pairs) * 5 >= len(pairs) * 3


def tune_shape(lt, shape, samples, seed):
    plan = Projection(lt, shape)
    m, k, n = shape
    generator = torch.Generator(device="cuda").manual_seed(seed)
    order = random.Random(seed)
    x = torch.empty((m, k), device="cuda", dtype=torch.bfloat16)
    w = torch.empty((n, k), device="cuda", dtype=torch.bfloat16).t()
    baseline = torch.empty((m, n), device="cuda", dtype=x.dtype)
    output = torch.empty_like(baseline)

    def fill():
        x.normal_(generator=generator)
        w.t().normal_(generator=generator)
        torch.mm(x, w, out=baseline)

    def run(key):
        if key is None:
            return torch.mm(x, w, out=output)
        return plan.run(candidates[key], x, w, output)

    def matches(key):
        try:
            run(key)
        except LtError:
            return False
        return torch.equal(output.view(torch.int16), baseline.view(torch.int16))

    candidates = plan.candidates()
    keys = list(candidates)
    for _ in range(2):
        fill()
        keys = [key for key in keys if matches(key)]
    result = {"candidates": len(candidates), "exact": len(keys), "chosen": None}
    if not keys:
        return result

    def measure_pair(key, i):
        # Give each candidate its own adjacent baseline to limit clock drift.
        pair = (None, key) if i % 2 == 0 else (key, None)
        times = {option: _time(partial(run, option)) for option in pair}
        return [times[None], times[key]]

    timings = {key: [] for key in keys}
    for i in range(samples):
        order.shuffle(keys)
        for key in keys:
            timings[key].append(measure_pair(key, i))
    fastest = max(timings, key=lambda key: _gain(timings[key]))
    search = timings[fastest]
    result.update(
        search_ms=[{"config": key, "pairs": values} for key, values in timings.items()],
        finalist=fastest,
        search_gain_pct=_gain(search),
        search_wins=_wins(search),
    )
    # New operands, an untimed warm-up, then AB/BA pairs independent of the ranking.
    fill()
    if not matches(fastest):
        result["rejected"] = "held_out_mismatch"
        return result
    pairs = [measure_pair(fastest, i) for i in range(samples * 2)]
    a, b = map(median, zip(*pairs, strict=True))
    result.update(
        verify_ms=pairs,
        wins=_wins(pairs),
        native_ms=a,
        candidate_ms=b,
        verify_gain_pct=_gain(pairs),
    )
    if _gate(search) and _gate(pairs):
        result["chosen"] = fastest
    return result


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, nargs="+", default=[10248, 33739, 4106, 15852])
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    if args.samples < 3 or any(not 0 < i <= 131072 for i in args.rows):
        p.error("Use at least three samples and 1 to 131072 packed rows")
    args.output_root.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        lt = BlasLt(stack)
        report = {
            "environment": environment(lt),
            "algorithms": {},
            "measurements": {},
            "seed": args.seed,
        }
        print(report["environment"], flush=True)
        for m in args.rows:
            for k, n in PROJECTIONS:
                shape = m, k, n
                key = shape_key(shape)
                result = tune_shape(lt, shape, args.samples, args.seed)
                if result["chosen"]:
                    report["algorithms"][key] = result["chosen"]
                report["measurements"][key] = result
                print(
                    key,
                    {
                        k: v
                        for k, v in result.items()
                        if k not in ("search_ms", "verify_ms")
                    },
                    flush=True,
                )
                (args.output_root / "bf16-projections.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )


if __name__ == "__main__":
    main()
