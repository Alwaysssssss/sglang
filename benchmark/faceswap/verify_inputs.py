# SPDX-License-Identifier: Apache-2.0
"""Compare H3 conditioning tensors on saved jobs without loading or sampling the DiT."""

import argparse
import json
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
from infer_headswap import CONFIG_TEMPLATE
from lightx2v.utils.utils import seed_all
from runtime.faceswap.guide import exact_rgb_supported
from runtime.faceswap.runner import (
    FaceSwapRunner,
    audio_latent_num_frames,
    build_startup_config,
)
from runtime.faceswap.vae_encoder import install_vae_encoder


def measure(runner, hooks, optimized, state):
    # Restore native methods between paired trials on the same weights.
    for module, fn in hooks:
        if optimized:
            module.forward = fn
        else:
            vars(module).pop("forward", None)
    runner.execution.update(
        no_cache=state == "no_cache", gpu_guide=optimized, overlap_encoders=optimized
    )
    if state != "repeat":
        runner.guide_latent = None
    if state in ("miss", "no_cache"):
        runner.reference_latent = runner.cached_key = None
        runner.cached_tensors = {}
    seed_all(42)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    text = runner._run_input_encoder_local_h3()["text_encoder_output"]
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    hits = (runner.conditioner_hit, runner.reference_vae_hit, runner.guide_vae_hit)
    head = state in ("portrait", "repeat")
    if hits != (head, head, state == "repeat") or runner.silence_hit != (
        state != "no_cache"
    ):
        raise AssertionError(f"Unexpected cache use for {state}: {hits}")
    if bool(runner.guide_rgb_transfer_bytes) != (optimized and state != "repeat"):
        raise AssertionError(f"Unexpected guide upload for {state}")
    if optimized and runner.encoder_stats["enabled"] != (not head):
        raise AssertionError(f"Unexpected encoder fallback: {runner.encoder_stats}")
    values = dict(text)
    for kind, tensors in (
        ("video", runner.condition_video_latents),
        ("audio", runner.condition_audio_latents),
    ):
        values.update({f"{kind}_{i}": v for i, v in enumerate(tensors)})
    row = {
        "optimized": optimized,
        "state": state,
        "encoder_s": elapsed,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "overlap": dict(runner.encoder_stats) if optimized else None,
    }
    return row, {k: v.detach().cpu().contiguous().clone() for k, v in values.items()}


def verify(runner, hooks, folder, samples, include_no_cache):
    inputs = folder / "inputs"
    info = json.loads((inputs / "inputs.json").read_text())
    frames = info["num_frames"]
    runner.input_info = SimpleNamespace(
        task="ref2av",
        image_path=str(inputs / "head_ref_padded.png"),
        prompt=(inputs / "prompt.txt").read_text(),
        guide_video_path=str(folder / "guide.mp4"),
        guide_audio="silence",
        negative_prompt="",
        video_path=None,
        audio_path=None,
        num_frames=frames,
        size=info["size"],
    )
    seed_all(42)
    n = audio_latent_num_frames(frames)
    silence = torch.zeros(2, n * runner.audio_vae.hop_length)
    runner.silence[frames] = runner.audio_vae.encode(silence)[..., :n].contiguous()
    _, expected = measure(runner, hooks, False, "miss")
    rows = []

    def check(opt, state, record=True):
        row, actual = measure(runner, hooks, opt, state)
        if actual.keys() != expected.keys():
            raise AssertionError("Input keys changed")
        for name, x in expected.items():
            y = actual[name]
            if (
                x.shape != y.shape
                or x.dtype != y.dtype
                or not torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            ):
                raise AssertionError(
                    f"{frames} frames, {state}, optimized={opt}: {name} differs"
                )
        print(frames, state, opt, round(row["encoder_s"], 4), flush=True)
        if record:
            rows.append(row)

    check(True, "miss", record=False)
    states = ["miss", "portrait"] + (["no_cache"] if include_no_cache else [])
    for i in range(samples):
        for state in states:
            for opt in (True, False) if i % 2 else (False, True):
                check(opt, state)
                if state == "portrait":
                    check(opt, "repeat")
    summary = {
        state: {
            label: median(
                r["encoder_s"]
                for r in rows
                if r["state"] == state and r["optimized"] == opt
            )
            for opt, label in ((False, "native_s"), (True, "optimized_s"))
        }
        for state in [*states, "repeat"]
    }
    print(frames, summary, flush=True)
    return {"frames": frames, "same_bits": True, "medians": summary, "samples": rows}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, action="append", required=True)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--include-no-cache", action="store_true")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("Expected positive --samples")
    out = Path(tempfile.mkdtemp(prefix="inputs-", dir=args.output_root))
    print(f"Input verification directory {out}", flush=True)
    cfg = build_startup_config(
        dict(
            CONFIG_TEMPLATE,
            model_path=args.model_path,
            model_cls="minimax_h3",
            model_variant="ref2av",
            task="ref2av",
        )
    )
    runner = FaceSwapRunner(cfg, False)
    try:
        runner.execution = {"cache_guide": True, "stage_conditioner": True}
        runner.text_encoders = runner.load_text_encoder()
        runner.video_vae, runner.audio_vae = runner.load_vae()
        if not exact_rgb_supported(torch.cuda.current_stream().device):
            raise RuntimeError("RGB conversion failed its bitwise check")
        runner.execution_stats = {"gpu_guide": True}
        layers = [
            m
            for m in runner.video_vae.encoder.down_blocks.modules()
            if "forward" not in vars(m)
        ]
        counts = install_vae_encoder(runner.video_vae)
        if not counts or not all(counts.values()):
            raise RuntimeError("Expected both VAE encoder optimizations")
        hooks = [(m, m.forward) for m in layers if "forward" in vars(m)]
        for i, folder in enumerate(args.input_dir):
            result = verify(runner, hooks, folder, args.samples, args.include_no_cache)
            result["layers"] = counts
            (out / f"case-{i}.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        runner.close()


if __name__ == "__main__":
    main()
