# SPDX-License-Identifier: Apache-2.0
"""Replay the selected H3 SP algorithm on identical latents using both transports."""

import argparse
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)

import torch
from runtime.faceswap.parallel_exchange import Exchange
from runtime.faceswap.parallel_p2p import P2PExchange
from runtime.faceswap.runner import CONDITION_AUDIO_TIMESTEP, KEYFRAME_NOISE_AUG
from runtime.faceswap.sampling import _evaluations


def difference(x, y):
    delta = x.float() - y.float()
    return {
        "equal": torch.equal(x, y),
        "max_abs": delta.abs().max().item(),
        "relative_l2": (delta.norm() / y.float().norm().clamp_min(1e-30)).item(),
    }


@torch.no_grad()
def compare(runner, path, repeats=1):
    o, s = runner.parallel_dit, runner.scheduler
    profile = runner.execution["denoise_profile"]
    expected = _evaluations(
        s,
        profile,
        runner.request_num_frames,
        faster_steps=runner.execution.get("faster_steps"),
    )
    nv, na = s.layout.num_condition_video_rows, s.layout.num_condition_audio_rows
    initial = (s.video_latents.clone(), s.audio_latents.clone())
    old = o.exchange, o.transport
    modes = {"torch": Exchange(1, o.sp), "p2p": P2PExchange(1, o.sp)}
    records = []
    reference = None
    try:
        for rep in range(repeats):
            for mode in list(modes)[:: -1 if rep % 2 else 1]:
                o.exchange, o.transport = modes[mode], mode
                s.step_index = 0
                s.video_noise_pred = s.audio_noise_pred = None
                s.video_latents.copy_(initial[0])
                s.audio_latents.copy_(initial[1])
                o._sync()
                torch.cuda.empty_cache()
                for rank in o.ranks:
                    torch.cuda.reset_peak_memory_stats(rank)
                print(
                    f"Starting {profile} SP{o.sp} {runner.request_num_frames}f "
                    f"{o.algorithm} {mode} rep={rep}",
                    flush=True,
                )
                v, a = o.denoise(runner, KEYFRAME_NOISE_AUG, CONDITION_AUDIO_TIMESTEP)
                stats = runner.denoise_stats
                if (
                    stats["profile"] != profile
                    or stats["scheduler_steps"] != 29
                    or stats["model_evaluations"] != len(expected)
                    or stats["evaluation_indices"] != list(expected)
                    or len(stats["parallel"]["forward_s"]) != len(expected)
                ):
                    raise RuntimeError(
                        f"Expected 29 updates with {len(expected)} {profile} forwards"
                    )
                video, audio = v[nv:].cpu(), a[na:].cpu()
                if not torch.isfinite(video).all() or not torch.isfinite(audio).all():
                    raise FloatingPointError("Non-finite final latent")
                if reference is None:
                    reference = video, audio
                row = dict(
                    frames=runner.request_num_frames,
                    sp=o.sp,
                    algorithm=o.algorithm,
                    mode=mode,
                    repeat=rep,
                    video=difference(video, reference[0]),
                    audio=difference(audio, reference[1]),
                    **stats,
                )
                records.append(row)
                print("FAST_RESULT", json.dumps(row), flush=True)
                path.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    finally:
        o.exchange, o.transport = old
    return records


@torch.no_grad()
def warmup(runner):
    """Compile the shape-dependent kernels with one real forward, no updates."""
    from runtime.faceswap.invariants import _packed_suffix

    o, s, model = runner.parallel_dit, runner.scheduler, runner.model
    s.step_pre(0)
    pre = model.pre_infer.infer(
        model.pre_weight, runner.inputs["text_encoder_output"]["prompt_embeds"]
    )
    # Match the serving path's barriers when a new shape changes which
    # preloaded blocks fit and which ranks must use offloaded weights.
    o._sync()
    try:
        o._prepare(len(pre.hidden_states), {})
        o._sync()
        o.forward(pre, _packed_suffix(s) or 0)
    finally:
        o._sync()
        o.places.clear()
        o.ada.clear()
        o.post = {}


class _Complete(Exception):
    pass


def main():
    import bench
    from runtime.faceswap import cli

    parser = argparse.ArgumentParser(description=__doc__)
    cli.add_deployment_args(parser)
    cli.add_preload_args(parser, default=True)
    parser.set_defaults(denoise_profile="fast")
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument(
        "--samples", type=int, default=1, help="Paired runs, alternating AB/BA"
    )
    args = parser.parse_args()
    cli.validate_preload_args(parser, args)
    if not args.preload or args.trace_latents:
        parser.error("Paired replay expects a preloaded runner without --trace-latents")
    if (
        args.dit_sp == 1
        or args.dit_tp != 1
        or args.denoise_profile not in ("fast", "faster")
        or args.samples < 1
    ):
        parser.error(
            "Expected fast or faster with TP=1, SP=2/4/8 and positive --samples"
        )
    cases = [(case, bench.inspect_case(args.data_root, case)) for case in args.case]
    engine = cli.build_pipeline(args)
    failed = False
    try:
        for case, data in cases:
            job = engine.prepare(engine.request({**data, "seed": 42}), uuid4().hex)
            output = job.out / "sp_fast.json"
            print(f"{case} seed=42 size={job.row['size']} report={output}", flush=True)

            def measure(segment_idx=0, *, output=output):
                nonlocal failed
                warmup(engine.runner)
                records = compare(engine.runner, output, args.samples)
                failed |= any(
                    not row[k]["equal"] for row in records for k in ("video", "audio")
                )
                raise _Complete

            # Stop at the boundary between the scheduler and VAE decoder.
            with torch.no_grad(), patch.object(engine.runner, "run_segment", measure):
                try:
                    engine._infer(job.row, 42, lambda *_: None)
                except _Complete:
                    pass
                else:
                    raise RuntimeError("DiT was never reached")
    finally:
        engine.close()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
