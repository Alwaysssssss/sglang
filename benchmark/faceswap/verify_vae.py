# SPDX-License-Identifier: Apache-2.0
"""Time H3 VAE fusions on saved guides, without running the DiT."""

import argparse
import json
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from lightx2v.common import ops  # noqa: F401 - register the attention backends
from lightx2v.models.networks.minimax_h3.packing_ref2av import decode_reference_video
from lightx2v.models.video_encoders.hf.minimax_h3.video_vae import MiniMaxH3VideoVAE
from lightx2v.utils.utils import seed_all
from runtime.faceswap.guide import _pixels
from runtime.faceswap.vae_decoder import install_vae_decoder
from runtime.faceswap.vae_encoder import install_vae_encoder


def _compare(reference, actual):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError("Incompatible decoded videos")
    diff = actual.float() - reference.float()
    mse = diff.square().mean()
    if not torch.isfinite(mse):
        raise ValueError("Non-finite decoded video")
    return {
        "max_abs": diff.abs().max().item(),
        "mae": diff.abs().mean().item(),
        "relative_l2": (diff.norm() / reference.float().norm().clamp_min(1e-12)).item(),
        "rgb_psnr_db": -10 * mse.log10().item() if mse > 0 else None,
    }


def _benchmark(hooks, operation, samples, decoder_stats=None):
    def select(fused):
        for module, name, hook in hooks:
            if fused:
                setattr(module, name, hook)
            else:
                vars(module).pop(name, None)

    def measure(fused):
        select(fused)
        before = decoder_stats["calls"] if decoder_stats else 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        value = operation()
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        if decoder_stats:
            calls = decoder_stats["calls"] - before
            if bool(calls) != fused or decoder_stats["fallbacks"]:
                raise RuntimeError(f"Unexpected decoder dispatch: {decoder_stats}")
        return value, {
            "fused": fused,
            "seconds": elapsed,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        }

    rows = []
    try:
        # Retain both results for the untimed comparison only. Compare the
        # encoder at the DiT input and the decoder before video compression.
        reference, _ = measure(False)
        actual, _ = measure(True)
        if decoder_stats:
            error = _compare(reference, actual)
        else:
            if (
                reference.shape != actual.shape
                or reference.dtype != actual.dtype
                or not torch.equal(
                    reference.contiguous().view(torch.uint8),
                    actual.contiguous().view(torch.uint8),
                )
            ):
                raise ValueError("Encoder fusion changed a guide latent")
            error = {"same_bits": True}
        del reference, actual
        for i in range(samples):
            for fused in (False, True) if i % 2 == 0 else (True, False):
                value, row = measure(fused)
                del value
                rows.append(row)
    finally:
        select(True)
    native, optimized = (
        median(row["seconds"] for row in rows if row["fused"] == flag)
        for flag in (False, True)
    )
    return {
        "baseline_s": native,
        "fused_s": optimized,
        "speedup": native / optimized,
        "comparison": error,
        "samples": rows,
    }


def verify(vae, folder, samples, enc_hooks, stats):
    frames = decode_reference_video(str(folder / "guide.mp4"))[0]
    pixels = _pixels(frames, "cuda")
    result = {"frames": len(frames), "guide": str(folder / "guide.mp4")}
    del frames

    def encode():
        return vae.encode_condition(pixels, video=True)

    if enc_hooks:
        result["encoder"] = _benchmark(enc_hooks, encode, samples)
    if stats:
        latent = encode().cuda()
        del pixels
        hooks = [(vae.decoder, "_run_block", vae.decoder._run_block)]
        result["decoder"] = _benchmark(
            hooks, lambda: vae.decode(latent), samples, stats
        )
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--input-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--component", choices=("encoder", "decoder", "both"), default="both"
    )
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("Expected positive --samples")
    seed_all(42)
    out = Path(tempfile.mkdtemp(prefix="vae-", dir=args.output_root))
    print(f"VAE verification directory {out}", flush=True)
    vae = MiniMaxH3VideoVAE.from_pretrained(
        args.model_path,
        device="cuda",
        cpu_offload=False,
        sensitive_layer_dtype=torch.float32,
    )
    enc_hooks, stats = [], None
    if args.component != "decoder":
        # Keep the exact per-layer optimizations on in both arms.
        counts = install_vae_encoder(vae, fused=True)
        if not counts or not counts.get("resnet"):
            raise RuntimeError("Fused video encoder unavailable")
        enc_hooks = [
            (block, "forward", block.forward)
            for down in vae.encoder.down_blocks
            for block in down.resnets
            if "forward" in vars(block)
        ]
        if len(enc_hooks) != counts["resnet"]:
            raise RuntimeError("Unexpected encoder hooks")
    if args.component != "encoder":
        stats = install_vae_decoder(vae)
        if not stats:
            raise RuntimeError("Fused video decoder unavailable")
    for i, folder in enumerate(args.input_dir):
        report = verify(vae, folder, args.samples, enc_hooks, stats)
        if stats:
            report["decoder_stats"] = dict(stats)
        (out / f"case-{i}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(report, flush=True)
        if stats and report["decoder"]["comparison"]["relative_l2"] > 1e-3:
            raise RuntimeError("Video decoder relative L2 error exceeds 0.001")


if __name__ == "__main__":
    main()
