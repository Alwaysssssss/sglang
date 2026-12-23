# SPDX-License-Identifier: Apache-2.0
"""Sweep offload or parallel settings with identical real H3 step-0 inputs."""

import argparse
import json
from contextlib import ExitStack, nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

if __package__:
    from . import bench, compare_trace, parallel_step, parity
else:
    import bench
    import compare_trace
    import parallel_step
    import parity
from runtime.faceswap.cli import (
    add_deployment_args,
    add_preload_args,
    build_pipeline,
    validate_preload_args,
)
from runtime.faceswap.offload import configure_execution, ffn_policy, prepare_residency


def ffn_step(runner, output, repeats, *, adaptive_only=False, baseline="p1"):
    """Measure full step zero on identical packed inputs, before any state update."""
    # Recomputing the budget after a forward counts the CUDA allocator's
    # cached buffers as unavailable, changing weight placement across arms.
    runner.scheduler.step_pre(0)
    residency = prepare_residency(runner)
    try:
        _measure_kernels(runner, output, repeats, residency, adaptive_only, baseline)
    finally:
        runner.model.transformer_infer.release_resident_blocks()


def _kernel_hits(counts, denoise):
    """Count actual dispatches, including per-input fallbacks after installation."""
    return {
        "sm89": counts.get("sm89_calls", 0) > 0,
        "tiled": denoise.get("ffn_tiling", {}).get("tiled_calls", 0) > 0,
        "epilogue": denoise.get("ffn_epilogue", {}).get("calls", 0) > 0,
    }


def _measure_kernels(runner, output, repeats, residency, adaptive_only, baseline):
    import torch
    from runtime.faceswap.invariants import online_attention, reuse_invariants
    from runtime.faceswap.offload import long_ffn_scope
    from runtime.faceswap.placement import adaptive_ffn

    if __package__:
        from .profile_step import profile_step
    else:
        from profile_step import profile_step

    s = runner.scheduler
    layout = s.layout
    limit = runner.execution.get("ffn_tile_rows", 0)
    epilogue = runner.execution.get("ffn_epilogue", False)
    sm89 = runner.execution.get("sm89_attention", False)
    static = runner.execution.get("sm89_static", False)
    tuned_ffn = runner.execution.get("ffn_epilogue_tuned", False)
    requested_width = runner.execution.get("sm89_wide_kv", 0)
    wide_kv = requested_width
    if requested_width in ("auto", "tuned") and runner.execution_stats.get(
        "sm89_attention"
    ):
        wide_kv = runner.model._faceswap_sm89.for_rows(layout.sequence_length).wide_kv
    previous = None
    tuned_base = baseline == "tuned"
    dit_opt = baseline in ("dit-opt", "tuned")
    baseline_width = 32 if dit_opt and layout.sequence_length >= 98304 else 0
    if tuned_base:
        from runtime.faceswap.sm89_attention import SM89Attention

        previous = SM89Attention(static=True)
        previous.long_kernel = SM89Attention(static=True, wide_kv=64)
        previous.tuned = True
        baseline_width = previous.for_rows(layout.sequence_length).wide_kv
    elif baseline in ("sm89", "dit-opt") and (static or wide_kv != baseline_width):
        from runtime.faceswap.sm89_attention import SM89Attention

        previous = SM89Attention(wide_kv=baseline_width)
    target = runner.execution.get("target_output", False)
    minimum = runner.execution.get("ffn_epilogue_min_rows", 98304)
    tile = runner.execution.get("ffn_epilogue_tile_rows", 0)
    expect_tuning = False
    expect_mid = False
    mid = runner.execution.get("ffn_epilogue_mid", False)
    residual = runner.execution.get("fused_residual_gemm", False)
    if tuned_ffn or mid:
        from runtime.faceswap.invariants import _target_start
        from runtime.faceswap.swiglu_epilogue import CONFIG, mid_config, tuned_config

        # A small fixed tile can disable tuning for the full sequence while
        # leaving the shorter, untiled last FFN eligible.
        start = _target_start(runner.model)
        lengths = [layout.sequence_length]
        if start is not None:
            lengths.append(layout.sequence_length - start)
        expect_mid = mid and any(mid_config(n) is not None for n in lengths)
        expect_tuning = tuned_ffn and any(
            n >= minimum
            and not (mid and mid_config(n))
            and tuned_config(n, tile) != CONFIG
            for n in lengths
        )
    requested = {
        "sm89": sm89,
        "epilogue": epilogue and layout.sequence_length >= minimum,
        "tiled": bool(limit),
        "target_output": target,
        "target_q": target,
        "fused_tiled": bool(tile),
        "tuned_ffn": expect_tuning,
        "mid_ffn": expect_mid,
        "residual_gemm": residual,
    }
    if ((limit or tile) and ffn_policy(layout.sequence_length) != "stream_tiled") or (
        epilogue
        and layout.sequence_length < minimum
        and not (sm89 or target or expect_mid)
    ):
        raise ValueError(
            f"Only {layout.sequence_length} packed rows. Use a long FFN case such as case2_362f "
            "or remove the FFN option to measure attention alone."
        )
    if (
        baseline == "sm89"
        and not (wide_kv or target or tile or static or expect_tuning)
        and not minimum <= layout.sequence_length < 98304
    ):
        raise ValueError("The selected row count would run the same SM89 kernels twice")
    if (
        dit_opt
        and not tuned_base
        and not (
            static
            or wide_kv != baseline_width
            or requested["tuned_ffn"]
            or tile
            or minimum != 32768
        )
    ):
        raise ValueError(
            "The selected row count would run the same DIT_OPT kernels twice"
        )
    report = {
        "rows": layout.sequence_length,
        "baseline": baseline,
        "samples": [],
        "warmup": [],
        "extra_options": {
            k: runner.execution[k]
            for k in (
                "inplace_qk",
                "dynamic_prefix",
                "relaxed_norm",
                "static_attention",
                "sm89_variant",
                "ffn_epilogue_mid",
                "fused_residual_gemm",
            )
            if k in runner.execution
        },
    }
    if target:
        report["target_output"] = True
    if limit:
        report["ffn_tile_rows"] = limit
    if epilogue:
        report["ffn_epilogue"] = True
        report["ffn_epilogue_tuned"] = tuned_ffn
        report["ffn_epilogue_min_rows"] = minimum
        report["ffn_epilogue_tile_rows"] = tile
    if sm89:
        if not runner.execution_stats.get("sm89_attention"):
            raise RuntimeError(
                "SM89 kernel was not installed, refusing a baseline-only comparison"
            )
        report["sm89_attention"] = True
        report["sm89_static"] = static
        report["sm89_wide_kv"] = requested_width
    reference = None
    # A single pair is a cold diagnostic. Warm both paths for timing runs.
    for i in range(-1 if repeats > 1 else 0, repeats):
        order = (True, False) if i > 0 and i % 2 else (False, True)
        for optimized in (True,) if adaptive_only else order:
            runner.denoise_stats = dict(residency)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            retries = torch.cuda.memory_stats()["num_alloc_retries"]
            start = perf_counter()
            projections = nullcontext()
            if optimized and (
                limit or epilogue or runner.execution.get("adaptive_ffn")
            ):
                projections = (
                    long_ffn_scope(runner)
                    if limit or epilogue
                    else adaptive_ffn(runner)
                )
            attention = nullcontext({"enabled": False})
            if runner.execution.get("reuse_invariants"):
                attention = reuse_invariants(
                    runner.model,
                    runner.conditions,
                    runner.inputs["text_encoder_output"] if runner.conditions else None,
                )
            elif runner.execution.get("no_cache") and runner.execution.get(
                "target_only_last_block"
            ):
                attention = online_attention(runner.model)
            with ExitStack() as stack:
                if not optimized:
                    tr = runner.model.transformer_infer
                    if runner.execution.get("relaxed_norm"):
                        from runtime.faceswap.fused_norm import try_norm

                        stack.enter_context(
                            patch.object(tr, "_faceswap_fused_norm", try_norm)
                        )
                    if (
                        runner.execution.get("inplace_qk")
                        or runner.execution.get("relaxed_norm")
                        or runner.execution.get("sm89_variant") == "head_major"
                    ) and tr.use_fused_qkv_norm_rope:
                        from runtime.faceswap.qk_rope import QKRotary

                        stack.enter_context(
                            patch.object(tr, "qkv_norm_rope", QKRotary())
                        )
                    if runner.conditions is not None and runner.execution.get(
                        "dynamic_prefix"
                    ):
                        stack.enter_context(
                            patch.object(runner.conditions, "dynamic_prefix", False)
                        )
                    if target and not dit_opt:
                        stack.enter_context(
                            patch.object(runner.model, "_faceswap_target_output", False)
                        )
                    if baseline in ("sm89", "dit-opt", "tuned"):
                        if previous is not None:
                            stack.enter_context(
                                patch.object(runner.model, "_faceswap_sm89", previous)
                            )
                        # Compare to the previous release with the same resident blocks.
                        stack.enter_context(
                            patch.dict(
                                runner.execution,
                                ffn_epilogue=True,
                                ffn_epilogue_min_rows=32768 if dit_opt else 98304,
                                ffn_epilogue_tile_rows=0,
                                ffn_epilogue_tuned=tuned_base,
                                ffn_epilogue_mid=False,
                            )
                        )
                        projections = long_ffn_scope(runner)
                    elif sm89:
                        stack.enter_context(
                            patch.object(runner.model, "_faceswap_sm89", None)
                        )
                stack.enter_context(projections)
                counts = stack.enter_context(attention)
                if optimized and residual:
                    from runtime.faceswap.residual_gemm import residual_gemm_scope

                    stack.enter_context(residual_gemm_scope(runner))
                setup = perf_counter() - start
                profile = profile_step(runner.model, runner.inputs, group_ffn=True)
            torch.cuda.synchronize()
            hits = _kernel_hits(counts, runner.denoise_stats)
            hits["target_output"] = counts.get("target_output_hits", 0) > 0
            hits["target_q"] = counts.get("target_q_hits", 0) > 0
            hits["fused_tiled"] = (
                runner.denoise_stats.get("ffn_epilogue", {}).get("tiled_calls", 0) > 0
            )
            hits["tuned_ffn"] = (
                runner.denoise_stats.get("ffn_epilogue", {}).get("tuned_calls", 0) > 0
            )
            hits["mid_ffn"] = (
                runner.denoise_stats.get("ffn_epilogue", {}).get("mid_calls", 0) > 0
            )
            hits["residual_gemm"] = (
                runner.denoise_stats.get("fused_residual_gemm", {}).get("calls", 0) > 0
            )
            sample = {
                "candidate": optimized,
                "sm89_wide_kv": counts.get("sm89_wide_kv", 0),
                "adaptive": optimized and bool(runner.execution.get("adaptive_ffn")),
                **hits,
                "setup_s": setup,
                "seconds_including_staging": perf_counter() - start,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "allocation_retries": torch.cuda.memory_stats()["num_alloc_retries"]
                - retries,
                "profile": profile,
                "attention": counts,
                **runner.denoise_stats,
            }
            targets = (
                s.video_noise_pred[layout.num_condition_video_rows :],
                s.audio_noise_pred[layout.num_condition_audio_rows :],
            )
            if reference is None and not adaptive_only:
                reference = [x.float().clone() for x in targets]
            for j, name in enumerate(("video", "audio")):
                sample[name] = {"norm": targets[j].float().norm().item()}
                if reference is not None:
                    ref = reference[j]
                    delta = targets[j].float() - ref
                    sample[name].update(
                        relative_l2=(delta.norm() / ref.norm().clamp_min(1e-12)).item(),
                        max_abs=delta.abs().max().item(),
                    )
                    del delta
            del targets
            report["warmup" if i < 0 else "samples"].append(sample)
            output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print("FaceSwap kernel step 0", sample, flush=True)
            missed = [name for name in requested if requested[name] and not hits[name]]
            if sm89 and (optimized or baseline != "p1"):
                expected_width = wide_kv if optimized else baseline_width
                expected_last = expected_width
                if (
                    (optimized and requested_width == "tuned")
                    or (not optimized and tuned_base)
                ) and counts.get("last_block_hits"):
                    policy = runner.model._faceswap_sm89 if optimized else previous
                    expected_last = policy.for_rows(
                        layout.sequence_length, counts["last_block_rows"]
                    ).wide_kv
                if (
                    counts.get("sm89_wide_kv") != expected_width
                    or (
                        counts.get("last_block_hits")
                        and counts.get("sm89_last_wide_kv") != expected_last
                    )
                    or counts.get("sm89_static")
                    != (static if optimized else tuned_base)
                    or counts.get("sm89_fallbacks")
                ):
                    raise RuntimeError(f"Unexpected SM89 dispatch. Check {output}.")
            if (
                not optimized
                and baseline != "p1"
                and (
                    not hits["sm89"]
                    or (
                        layout.sequence_length >= (32768 if dit_opt else 98304)
                        and not hits["epilogue"]
                    )
                    or (hits["tuned_ffn"] and not tuned_base)
                    or hits["mid_ffn"]
                    or hits["residual_gemm"]
                    or (dit_opt and not (hits["target_output"] and hits["target_q"]))
                )
            ):
                raise RuntimeError("Previous SM89 baseline fell back to native kernels")
            if optimized and missed:
                raise RuntimeError(
                    f"No calls to requested kernels {missed}. See fallback details in {output}."
                )


def online_sweep(runner, output, repeats, profile=False):
    """Compare full BF16 before/after online attention and SwiGLU on one input."""
    import torch
    from runtime.faceswap.invariants import online_attention

    model, s = runner.model, runner.scheduler
    tr = model.transformer_infer
    s.step_pre(0)
    layout = s.layout
    stats = prepare_residency(runner)
    reference = None
    times = {"previous": [], "online": []}
    stats.update(seconds=times, execution=runner.execution_stats)
    for i in range(repeats + 1):
        # One untimed pass per version. Then alternate AB, BA.
        for name in ("online", "previous") if i % 2 else ("previous", "online"):
            # Prior full without reuse ran the native attention and FFN. Both
            # branches keep event offload, Q/K RoPE, RMSNorm and AdaLN fusion.
            scope = (
                online_attention(model)
                if name == "online"
                else patch.object(tr, "_ff", type(tr)._ff)
            )
            with scope:
                torch.cuda.synchronize()
                start = perf_counter()
                model.infer(runner.inputs)
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
            if i:
                times[name].append(elapsed)
            # Full omits unused final-layer queries. Only the two target
            # suffixes are inputs to the scheduler.
            targets = (
                s.video_noise_pred[layout.num_condition_video_rows :],
                s.audio_noise_pred[layout.num_condition_audio_rows :],
            )
            if reference is None:
                reference = [x.clone() for x in targets]
            elif not all(
                torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                for x, y in zip(targets, reference, strict=True)
            ):
                raise AssertionError(f"Step 0 target mismatch in {name} trial {i}")
    stats["median_s"] = {k: median(v) for k, v in times.items()}
    stats["exact"] = True
    if profile:
        if __package__:
            from .profile_step import profile_step
        else:
            from profile_step import profile_step
        with online_attention(model):
            stats["profile"] = profile_step(model, runner.inputs)
    output.write_text(json.dumps(stats, indent=2))
    print("FaceSwap online sweep", json.dumps(stats), flush=True)


def sweep(runner, output, counts, repeats, options, profile=False):
    import torch
    from runtime.faceswap.invariants import reuse_invariants

    model = runner.model
    s = runner.scheduler
    tr = model.transformer_infer
    s.step_pre(0)
    results = []
    torch.cuda.synchronize()
    model.infer(runner.inputs)
    reference = [v.clone() for v in (s.video_noise_pred, s.audio_noise_pred)]

    def measure(label, count=None):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        setup = perf_counter()
        residency = {}
        if count is not None:
            runner.execution["resident_blocks"] = count
            residency = prepare_residency(runner)
        torch.cuda.synchronize()
        setup_s = perf_counter() - setup
        times = []
        with reuse_invariants(model) as stats:
            probe = profile and count == options["resident_blocks"]
            for i in range(repeats + 1 + int(probe)):
                torch.cuda.synchronize()
                start = perf_counter()
                if i > repeats:
                    if __package__:
                        from .profile_step import profile_step
                    else:
                        from profile_step import profile_step
                    residency["profile"] = profile_step(model, runner.inputs)
                else:
                    model.infer(runner.inputs)
                    torch.cuda.synchronize()
                    times.append(perf_counter() - start)
                for name, want, got in zip(
                    ("video", "audio"),
                    reference,
                    (s.video_noise_pred, s.audio_noise_pred),
                    strict=True,
                ):
                    if not torch.equal(want.view(torch.uint8), got.view(torch.uint8)):
                        raise AssertionError(f"{label} step 0 {name} differs")
        if count is not None:
            tr.release_resident_blocks()
        row = dict(
            name=label,
            setup_s=setup_s,
            warmup_s=times[0],
            seconds=times[1:],
            median_s=median(times[1:]),
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            exact=True,
            invariants=stats,
            requested=count,
            **residency,
        )
        print("FaceSwap sweep", json.dumps(row), flush=True)
        results.append(row)
        output.write_text(json.dumps(results, indent=2))

    measure("previous")
    runner.execution = dict(options)
    runner.execution_stats = configure_execution(model, options)
    for count in counts:
        measure(f"events-{count}", count)
    torch.cuda.empty_cache()
    runner.execution["resident_blocks"] = options["resident_blocks"]


def paired(engine, args, options):
    """Link both timing runs to job IDs, actual cache hits and optional traces."""
    path = engine.output_root / f"paired-{uuid4().hex}.json"
    report = {
        "case": args.case,
        "samples": args.samples,
        "options": options,
        "passed": False,
        "previous": [],
        "optimized": [],
    }
    print("FaceSwap paired report", path, flush=True)
    try:
        rc = _run_pair(engine, args, options, report)
        report["passed"] = rc == 0
        return rc
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def _run_pair(engine, args, options, report):
    """Full-job A/B without reloading the checkpoint, changing the GPU or skipping parity."""
    import torch
    from runtime.faceswap.prepare import VideoPreparationCache

    runner = engine.runner
    hits = ("description_hit", "conditioner_hit", "reference_vae_hit")

    def checked_run(request, job_id, progress):
        record = {"id": job_id, "repeat": len(report[mode]) + 1}
        report[mode].append(record)
        metrics = engine.run(request, job_id, progress)
        record["metrics"] = metrics
        record["missing_hits"] = [k for k in hits if metrics.get(k) is not True]
        return metrics

    pipeline = SimpleNamespace(request=engine.request, run=checked_run)
    for mode in ("previous", "optimized"):
        if mode == "optimized":
            engine.execution = options
            if options.get("cache_guide"):
                engine.video_cache = VideoPreparationCache()
            runner.execution = options
            runner.execution_stats = configure_execution(runner.model, options)
            torch.cuda.synchronize()
        else:
            engine.execution = {"trace_latents": options["trace_latents"]}
        print("FaceSwap paired", mode, flush=True)
        rc = bench.main(
            [
                "--output-root",
                str(engine.output_root),
                "--data-root",
                str(engine.data_root),
                "--case",
                args.case,
                "--reference-root",
                str(args.reference_root),
                "--repeat",
                str(args.samples),
            ],
            pipeline=pipeline,
        )
        jobs = report[mode]
        if rc or len(jobs) != args.samples:
            report["error"] = f"{mode} did not complete all jobs with output parity"
            return 1
        if any(job["missing_hits"] for job in jobs):
            report["error"] = f"{mode} missed reference caches. Check --precompute-head"
            print(report["error"], flush=True)
            return 1
    if options["trace_latents"]:
        traces = [
            compare_trace.compare(
                engine.output_root / a["id"], engine.output_root / b["id"]
            )
            for a, b in zip(report["previous"], report["optimized"], strict=True)
        ]
        report["traces"] = traces
        if not all(t["passed"] for t in traces):
            report["error"] = "Paired latent comparison failed"
            print(report["error"], flush=True)
            return 1
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_deployment_args(p)
    add_preload_args(p, default=True)
    p.add_argument("--case", action="append", help="Repeatable with --parallel-step")
    p.add_argument(
        "--parallel-step",
        nargs="*",
        choices=parallel_step.LAYOUTS,
        metavar="TPxSP",
        help="Measure native and parallel BF16 step 0. Defaults to all supported layouts on visible GPUs.",
    )
    p.add_argument(
        "--paired",
        action="store_true",
        help="Run complete previous/optimized pipelines on one GPU instead of step 0",
    )
    p.add_argument(
        "--profile-step",
        action="store_true",
        help="Measure CUDA operator times in one extra forward at --resident-blocks",
    )
    p.add_argument("--counts", nargs="+", type=int)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--reference-root", type=Path)
    p.add_argument(
        "--ffn-step",
        "--kernel-step",
        action="store_true",
        help="Compare FA2/FFN with selected single-GPU kernels on the same step 0 input",
    )
    p.add_argument(
        "--kernel-baseline",
        choices=("p1", "sm89", "dit-opt", "tuned"),
        default="p1",
        help="Compare to P1, SM89 with long-only FFN, DIT_OPT=1 or DIT_OPT=tuned.",
    )
    p.add_argument(
        "--adaptive-only",
        action="store_true",
        help="Measure the adaptive path alone when profiling step 0, without allocating an untiled baseline",
    )
    args = p.parse_args()
    if args.kernel_baseline != "p1" and (
        not args.ffn_step
        or not args.sm89_attention
        or not args.ffn_epilogue
        or args.adaptive_only
    ):
        p.error(
            "SM89 comparison requires --kernel-step --sm89-attention --ffn-epilogue"
        )
    if args.kernel_baseline in ("dit-opt", "tuned") and not args.target_output:
        p.error("DIT_OPT comparison requires --target-output")
    if args.kernel_baseline == "sm89" and not (
        args.sm89_wide_kv
        or args.sm89_static
        or args.ffn_epilogue_tuned
        or args.target_output
        or args.ffn_epilogue_tile_rows
        or args.ffn_epilogue_min_rows != 98304
    ):
        p.error("Select a change to compare against the previous SM89 kernels")
    args.case = args.case or ["case1_022f"]
    if args.parallel_step is not None:
        parallel_step.validate(p, args)
        validate_preload_args(p, args)
        return parallel_step.run(args)
    if len(args.case) != 1:
        p.error("Multiple cases require --parallel-step")
    args.case = args.case[0]
    validate_preload_args(p, args)
    if args.adaptive_only and not args.ffn_step:
        p.error("--adaptive-only requires --ffn-step")
    if args.ffn_step:
        if (
            not (
                args.adaptive_ffn
                or args.ffn_tile_rows
                or args.ffn_epilogue
                or args.sm89_attention
                or args.target_output
            )
            or args.profile_step
            or args.paired
        ):
            p.error(
                "--kernel-step requires a single-GPU attention or FFN experiment and runs its own comparison"
            )
    elif (
        args.ffn_tile_rows
        or args.ffn_epilogue
        or args.sm89_attention
        or args.target_output
    ):
        p.error("Use --kernel-step for single-GPU attention or FFN experiments")
    elif args.reference_root is None or args.adaptive_ffn:
        p.error(
            "Use --reference-root for a normal sweep, or --ffn-step with --adaptive-ffn"
        )
    if args.no_cache:
        if (
            args.paired
            or args.denoise_profile != "exact"
            or args.fp8_projections
            or args.counts not in (None, [0])
        ):
            p.error(
                "Use --no-cache with BF16 exact and zero resident blocks for the online sweep"
            )
        args.counts = [0]
    elif args.counts is None:
        args.counts = [0, 8, 16, 24, 32]
    if (
        not args.preload
        or args.reference
        or args.samples < 1
        or any(not 0 <= n <= 50 for n in args.counts)
    ):
        p.error("Use --preload without --reference, positive samples and 0–50 blocks")
    if args.profile_step and (
        args.paired or args.execution["resident_blocks"] not in args.counts
    ):
        p.error("--profile-step requires a sweep including --resident-blocks")
    if args.paired:
        if not args.precompute_head or args.precompute_head[3] != 42:
            p.error("--paired requires --precompute-head IMAGE WIDTH HEIGHT 42")
    elif not args.execution.get("event_offload"):
        p.error("The block sweep requires --event-offload")
    data = bench.inspect_case(args.data_root, args.case)
    # Use the same loaded runner and exact GPU inputs for every sample.
    options = args.execution
    if not args.no_cache and not args.ffn_step:
        # Weight loading precedes the denoise sweep and is common to both arms.
        args.execution = {
            k: options[k]
            for k in ("stage_conditioner", "pin_conditioner", "pin_before_merge")
            if k in options
        }
    engine = build_pipeline(args)
    runner = engine.runner
    try:
        if args.paired:
            return paired(engine, args, options)
        original = runner.run_segment
        job_id = uuid4().hex
        output = args.output_root / job_id

        if args.ffn_step:

            class StepComplete(Exception):
                pass

            def measure_ffn(segment_idx=0):
                ffn_step(
                    runner,
                    output / "ffn_step.json",
                    args.samples,
                    adaptive_only=args.adaptive_only,
                    baseline=args.kernel_baseline,
                )
                raise StepComplete

            with patch.object(runner, "run_segment", measure_ffn):
                try:
                    engine.run(
                        engine.request({**data, "seed": 42}), job_id, lambda _: None
                    )
                except StepComplete:
                    return 0
                raise RuntimeError("Expected H3 denoise to run")

        def run_segment(segment_idx=0):
            if args.no_cache:
                online_sweep(
                    runner, output / "sweep.json", args.samples, args.profile_step
                )
                return original(segment_idx)
            sweep(
                runner,
                output / "sweep.json",
                args.counts,
                args.samples,
                options,
                args.profile_step,
            )
            return original(segment_idx)

        with patch.object(runner, "run_segment", run_segment):
            engine.execution = options
            engine.run(engine.request({**data, "seed": 42}), job_id, lambda _: None)
        # The enclosing job includes the sweep. Never report it as a latency.
        metrics = output / "metrics.json"
        metrics.rename(output / "metrics_including_sweep.json")
        result = parity.compare(args.reference_root / args.case, output)
        (output / "parity.json").write_text(json.dumps(result, indent=2))
        print("All steps completed, output parity", result["passed"], output)
        return int(not result["passed"])
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
