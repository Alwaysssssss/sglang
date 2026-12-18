# SPDX-License-Identifier: Apache-2.0
"""Compare startup silence latents against the original H3 audio VAE on CUDA.

Run with the image's /opt/conda/bin/python and the same PYTHONPATH as run.sh.
Only the audio VAE checkpoint is loaded. Times exclude model initialization.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from lightx2v.models.audio_encoders.hf.minimax_h3 import MiniMaxH3AudioVAE
from lightx2v.models.networks.minimax_h3.packing import audio_latent_num_frames
from lightx2v.utils.utils import seed_all
from runtime.faceswap.runner import build_silence_cache


def rng_state():
    return torch.get_rng_state(), torch.cuda.get_rng_state()


@torch.no_grad()
def verify(model_path):
    vae = MiniMaxH3AudioVAE.from_pretrained(
        model_path, device="cuda", cpu_offload=False
    )
    frames = range(22, 363, 17)
    torch.manual_seed(1234)
    before = rng_state()
    torch.cuda.synchronize()
    start = perf_counter()
    cache = build_silence_cache(vae)
    torch.cuda.synchronize()
    build_s = perf_counter() - start
    after = rng_state()
    if set(cache) != set(frames):
        raise ValueError(f"Incorrect silence cache keys: {sorted(cache)}")

    # BaseRunner.run_request calls seed_all before encoding the guide. Use a
    # different seed from startup to expose any stochastic posterior sampling.
    seed_all(42)
    native_before = rng_state()
    results = []
    for count in frames:
        n = audio_latent_num_frames(count)
        actual = cache[count]
        if actual.device.type != "cpu" or actual.dtype != torch.float32:
            raise ValueError(f"Expected CPU FP32 silence latents for {count} frames")
        # Match MiniMaxH3Runner._prepare_guides and _encode_guides at offset 0.
        waveform = torch.zeros(2, n * vae.hop_length, dtype=torch.float32)
        times = []
        for _ in range(3):
            torch.cuda.synchronize()
            start = perf_counter()
            expected = vae.encode(waveform)[..., :n].contiguous()
            torch.cuda.synchronize()
            times.append((perf_counter() - start) * 1e3)
            if expected.shape != actual.shape:
                raise ValueError(f"Unexpected silence latent shape for {count} frames")
            if not torch.equal(actual, expected):
                break
        start = perf_counter()
        for _ in range(100):
            cache[count].clone()
        clone_us = (perf_counter() - start) * 1e6 / 100
        results.append(
            {
                "frames": count,
                "shape": list(actual.shape),
                "max_abs": (actual - expected).abs().max().item(),
                "different_elements": (actual != expected).sum().item(),
                "native_encode_median_ms": median(times),
                "cache_clone_mean_us": clone_us,
            }
        )

    native_after = rng_state()
    checks = {
        "cache_cpu_rng_unchanged": torch.equal(before[0], after[0]),
        "cache_cuda_rng_unchanged": torch.equal(before[1], after[1]),
        "native_cpu_rng_unchanged": torch.equal(native_before[0], native_after[0]),
        "native_cuda_rng_unchanged": torch.equal(native_before[1], native_after[1]),
    }
    return {
        "passed": all(checks.values())
        and all(r["different_elements"] == 0 for r in results),
        "device": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "model_path": str(model_path),
        "build_s": build_s,
        "cache_bytes": sum(t.nbytes for t in cache.values()),
        "max_abs": max(r["max_abs"] for r in results),
        **checks,
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Optional JSON report")
    args = parser.parse_args()
    report = verify(args.model_path)
    summary = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
