# SPDX-License-Identifier: Apache-2.0
"""Measure native and parallel H3 step 0 on the same packed BF16 inputs.

GPU=0,1,2,3 bash benchmark/faceswap/run.sh tune --parallel-step \
    --case case1_022f --case case2_090f --pin-before-merge --samples 2

The timer covers the transformer and the output heads on all participating
devices. Input preparation, sharding, staging and error calculation are outside
that timer. No scheduler update, subsequent step or video decoding is run.
"""

import gc
import json
import math
from statistics import median
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

if __package__:
    from . import bench
else:
    import bench

LAYOUTS = {
    "2x1": (2, 1),
    "1x2": (1, 2),
    "2x2": (2, 2),
    "4x1": (4, 1),
    "1x4": (1, 4),
    "2x4": (2, 4),
    "4x2": (4, 2),
    "1x8": (1, 8),
    "8x1": (8, 1),
}


def validate(parser, args):
    from runtime.faceswap.cli import _SINGLE_GPU_DIT_HOOKS

    if (
        not args.preload
        or args.reference
        or args.optimize
        or args.dit_tp * args.dit_sp != 1
        or any(getattr(args, key) for key in _SINGLE_GPU_DIT_HOOKS)
        or args.contiguous_blocks
        or args.trace_latents
        or args.samples < 1
        or args.paired
        or args.profile_step
        or args.ffn_step
        or args.adaptive_only
        or args.counts
    ):
        parser.error(
            "--parallel-step requires the native preloaded BF16 model and positive "
            "samples. Select layouts via --parallel-step 2x1 1x2, without --dit-tp/sp "
            "or other tuning modes."
        )
    # Keep a single unmodified model for the reference and each shard layout.
    args.optimize = False


def layouts(requested, visible):
    selected = [LAYOUTS[name] for name in requested] or [
        (tp, sp) for tp, sp in LAYOUTS.values() if tp * sp <= visible
    ]
    if not selected or any(tp * sp > visible for tp, sp in selected):
        raise ValueError(f"Insufficient visible GPUs ({visible}) for --parallel-step")
    return selected


def _error(value, reference):
    if value.shape != reference.shape or not value.numel():
        raise ValueError("Expected matching nonempty target predictions")
    diff = value.float() - reference
    metrics = {
        "relative_l2": (diff.norm() / reference.norm().clamp_min(1e-12)).item(),
        "max_abs": diff.abs().max().item(),
    }
    if not all(map(math.isfinite, metrics.values())):
        raise ValueError("Nonfinite target prediction")
    return metrics


def _measure(model, pre, offsets, reference, start, repeats, result, save):
    import torch

    tp, sp = result["tp"], result["sp"]
    ranks = range(tp * sp)

    def sync():
        for rank in ranks:
            torch.cuda.synchronize(rank)

    if reference is None:

        def forward():
            hidden = model.transformer_infer.infer(model.transformer_weights, pre)
            pred = model.post_infer.infer(model.post_weight, hidden, pre)
            return pred.video, pred.audio

    else:
        from runtime.faceswap.parallel import ParallelDiT

        sync()
        begin = perf_counter()
        dit = ParallelDiT(model, tp, sp)
        dit.preload()
        result["init_s"] = perf_counter() - begin
        begin = perf_counter()
        dit._prepare(len(pre.hidden_states), result)
        sync()
        result["staging_s"] = perf_counter() - begin

        def forward():
            return dit.forward(pre, start)

    # One requested sample is a cold diagnostic. Report warm timings separately
    # for a sweep, including the first launch in the raw records.
    for i in range(-1 if repeats > 1 else 0, repeats):
        sync()
        for rank in ranks:
            torch.cuda.reset_peak_memory_stats(rank)
        begin = perf_counter()
        values = forward()
        sync()
        sample = {
            "iteration": i,
            "seconds": perf_counter() - begin,
            "peak_gib": [torch.cuda.max_memory_allocated(r) / 2**30 for r in ranks],
        }
        # The scheduler discards the condition rows. ParallelDiT may omit them
        # in the last block and fill their output slots with placeholders.
        video, audio = (v[n:] for v, n in zip(values, offsets, strict=True))
        if reference is None:
            reference = (video.float().clone(), audio.float().clone())
        sample["video"] = _error(video, reference[0])
        sample["audio"] = _error(audio, reference[1])
        del values, video, audio
        if i < 0:
            result["warmup"] = sample
        else:
            result["samples"].append(sample)
            result["forward_s"] = [s["seconds"] for s in result["samples"]]
            result["median_s"] = median(result["forward_s"])
        save()
        print(f"FaceSwap step 0 TP={tp} SP={sp}", sample, flush=True)
    return reference


def sweep(runner, output, report, selected, repeats):
    import torch
    from runtime.faceswap.invariants import _packed_suffix

    model, scheduler = runner.model, runner.scheduler
    scheduler.step_pre(0)
    layout = scheduler.layout
    offsets = (layout.num_condition_video_rows, layout.num_condition_audio_rows)
    start = _packed_suffix(scheduler) or 0
    pre = model.pre_infer.infer(
        model.pre_weight, runner.inputs["text_encoder_output"]["prompt_embeds"]
    )
    report.update(
        rows=layout.sequence_length,
        target_start=start,
        adaln_cache=model.transformer_infer.use_adaln_cache,
        runs=[],
    )

    def save():
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    reference = None
    for tp, sp in [(1, 1), *selected]:
        result = {"tp": tp, "sp": sp, "samples": []}
        report["runs"].append(result)
        try:
            reference = _measure(
                model, pre, offsets, reference, start, repeats, result, save
            )
            result["speedup"] = report["runs"][0]["median_s"] / result["median_s"]
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            print(f"FaceSwap step 0 TP={tp} SP={sp}", result["error"], flush=True)
            if reference is None:
                raise
        finally:
            save()
        # Drop all host shards, device buffers and temporary outputs before
        # the next layout computes its free-memory budget.
        gc.collect()
        torch.cuda.empty_cache()


class _StepComplete(Exception):
    pass


def run(args):
    from runtime.faceswap.cli import _configure_allocator, build_pipeline

    # The model is loaded on rank 0, then each requested layout runs in-process.
    _configure_allocator({"dit_tp": 2})
    import torch

    selected = layouts(args.parallel_step, torch.cuda.device_count())
    cases = [(case, bench.inspect_case(args.data_root, case)) for case in args.case]
    engine = build_pipeline(args)
    failed = False
    try:
        for case, data in cases:
            job = engine.prepare(engine.request({**data, "seed": 42}), uuid4().hex)
            output = job.out / "parallel_step.json"
            report = {"case": case, "seed": 42, "size": job.row["size"], **data}
            print("FaceSwap parallel step report", output, flush=True)

            def measure(segment_idx=0, *, output=output, report=report):
                sweep(engine.runner, output, report, selected, args.samples)
                raise _StepComplete

            # Bypass engine.run so stopping at step 0 does not retire the
            # loaded runner. Restore run_segment before the next request.
            with torch.no_grad(), patch.object(engine.runner, "run_segment", measure):
                try:
                    engine._infer(job.row, 42, lambda _: None)
                except _StepComplete:
                    failed |= any("error" in run for run in report["runs"])
                else:
                    raise RuntimeError("H3 step 0 was not reached")
    finally:
        engine.close()
    return int(failed)
