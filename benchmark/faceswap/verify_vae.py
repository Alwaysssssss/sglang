# SPDX-License-Identifier: Apache-2.0
"""Time H3 VAE fusions or multi-GPU tiling on saved guides without the DiT."""

import argparse
import gc
import hashlib
import json
import tempfile
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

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


def _parallel_error(reference, actual):
    """Compare NCTHW tensors outside the timing window, including signed zero."""
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError("VAE output shape or dtype changed")
    # A full-length decoded FP32 video is several GiB. Keep the reference
    # on the host and move only a few frames at a time to the result device.
    same_bits = True
    max_abs = error_sq = norm_sq = 0.0
    for ref, got in zip(reference.split(16, 2), actual.split(16, 2), strict=True):
        ref = ref.to(got.device).contiguous()
        got = got.contiguous()
        same_bits &= torch.equal(ref.view(torch.uint8), got.view(torch.uint8))
        delta = (got.float() - ref.float()).abs()
        if not torch.isfinite(delta).all():
            raise ValueError("Non-finite VAE output")
        max_abs = max(max_abs, delta.max().item())
        error_sq += delta.square().sum().item()
        norm_sq += ref.float().square().sum().item()
    return {
        "same_bits": same_bits,
        "max_abs": max_abs,
        "relative_l2": (error_sq / max(norm_sq, 1e-24)) ** 0.5,
    }


def _sync(devices):
    for device in devices:
        torch.cuda.synchronize(device)


def _parallel_stage(operation, devices, samples, reference):
    rows = []
    for _ in range(samples + 1):
        _sync(devices)
        for device in devices:
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        value = operation()
        _sync(devices)
        elapsed = perf_counter() - start
        peaks = [torch.cuda.max_memory_allocated(d) / 2**30 for d in devices]
        reserved = [torch.cuda.max_memory_reserved(d) / 2**30 for d in devices]
        if reference is None:
            reference = value.cpu()
        rows.append(
            {
                "seconds": elapsed,
                "peak_gib": peaks,
                "peak_reserved_gib": reserved,
                "comparison": _parallel_error(reference, value),
            }
        )
        del value
    return reference, {
        "first": rows[0],
        "samples": rows[1:],
        "median_s": median(row["seconds"] for row in rows[1:]),
    }


def _check_output(media, latent, frames, folder):
    """Use a non-silent, deterministic stereo waveform to exercise the AAC mux."""
    from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
    from runtime.faceswap.stream_media import run_decoder

    sr = 24000
    waveform = torch.sin(torch.arange(frames * (sr // 24), dtype=torch.float32) * 0.1)
    waveform = torch.stack((waveform, -waveform)).unsqueeze(0).cuda()
    info = SimpleNamespace(return_result_tensor=False)
    runner = SimpleNamespace(
        parallel_vae=media,
        video_vae=media.vae,
        audio_vae=SimpleNamespace(sampling_rate=sr),
        request_num_frames=frames,
        config={"fps": 24, "video_codec_options": {"crf": "12"}},
        input_info=info,
        _video_to_uint8_frames=MiniMaxH3Runner._video_to_uint8_frames,
    )

    def decode(x, y):
        return media.vae.decode(x), y

    digests, timings = [], {}
    for name in ("full", "stream"):
        path = folder / f"{name}.mp4"
        info.save_result_path = str(path)
        torch.cuda.synchronize()
        start = perf_counter()
        if name == "full":
            runner.gen_video, runner.gen_audio = decode(latent, waveform)
            MiniMaxH3Runner.process_images_after_vae_decoder(runner)
            del runner.gen_video, runner.gen_audio
        else:
            video, _ = run_decoder(runner, decode, latent, waveform)
            if video is not None or media.stats["streamed_frames"] != frames:
                raise AssertionError("Expected streamed H3 output")
        torch.cuda.synchronize()
        timings[name + "_s"] = perf_counter() - start
        digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
    if digests[0] != digests[1]:
        raise AssertionError(f"Streaming changed the encoded file: {digests}")
    return dict(
        same_bits=True, sha256=digests[0], tail_s=runner.save_media_s, **timings
    )


def verify_parallel(
    vae,
    folder,
    sizes,
    samples,
    path,
    handoffs=0,
    *,
    split=False,
    decode_size=None,
    windows=1,
    stream=False,
    peer_only=False,
):
    from runtime.faceswap.parallel_vae import ParallelVAE

    guide = folder / "guide.mp4"
    frames = decode_reference_video(str(guide))[0]
    result = {
        "guide": str(guide),
        "frames": len(frames),
        "size": list(frames.shape[1:3]),
        "torch": torch.__version__,
        "gpus": [
            torch.cuda.get_device_name(i) for i in range(max(*sizes, decode_size or 0))
        ],
        "split": split,
        "peer_only": peer_only,
        "windows": windows,
        "reference": "single GPU fused encoder and decoder",
        "runs": [],
    }
    latent = rgb = None
    for n in [1, *sizes]:
        devices = range(max(n, decode_size or 0)) if n > 1 else range(1)
        _sync(devices)
        # Graph-private pools and bound module hooks can survive until GC.
        gc.collect()
        torch.cuda.empty_cache()
        ctx = None
        try:
            start = perf_counter()
            if n > 1:
                ctx = ParallelVAE(
                    vae, n, split=split, decode_size=decode_size, windows=windows
                )
                ctx.install()
                ctx.prepare_encode()
                _sync(devices)
            run = {"gpus": n, "install_s": perf_counter() - start if ctx else 0.0}
            with ctx.peer_only() if ctx and peer_only else nullcontext():
                latent, run["encoder"] = _parallel_stage(
                    partial(vae.encode_condition, _pixels(frames, "cuda"), video=True),
                    devices,
                    samples,
                    latent,
                )
            if ctx and split:
                ctx.close()
                torch.cuda.empty_cache()
                start = perf_counter()
                ctx.restore_decoder()
                _sync(devices)
                run["restore_decoder_s"] = perf_counter() - start
            # Isolate decoder errors by feeding every run the same latent.
            rgb, run["decoder"] = _parallel_stage(
                partial(vae.decode, latent.cuda()), devices, samples, rgb
            )
            if ctx is not None:
                if stream:
                    with tempfile.TemporaryDirectory(dir=path.parent) as out:
                        run["stream"] = _check_output(
                            ctx, latent.cuda(), len(frames), Path(out)
                        )
                run["tiles"] = dict(ctx.stats)
                if handoffs:
                    # Reuse a single worker as in the service, including its
                    # graph capture streams. Exclude all of this from timings.
                    run["released_peer_mib"] = []
                    for _ in range(handoffs):
                        ctx.close()
                        torch.cuda.empty_cache()
                        run["released_peer_mib"].append(
                            [
                                torch.cuda.memory_allocated(r) / 2**20
                                for r in devices[1:]
                            ]
                        )
                        if split:
                            ctx.prepare_encode()
                            ctx.close()
                        ctx.restore_decoder()
                        _sync(devices)
                    check = _parallel_error(rgb, vae.decode(latent.cuda()))
                    run["after_handoffs"] = check
                    if not check["same_bits"]:
                        raise AssertionError(
                            f"VAE output changed after restore: {check}"
                        )
        finally:
            if ctx is not None:
                ctx.close()
                del ctx
        result["runs"].append(run)
        for stage in ("encoder", "decoder"):
            run[stage]["speedup"] = (
                result["runs"][0][stage]["median_s"] / run[stage]["median_s"]
            )
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(run, flush=True)
        for stage in ("encoder", "decoder"):
            for row in [run[stage]["first"], *run[stage]["samples"]]:
                if row["comparison"]["relative_l2"] > 1e-3:
                    raise RuntimeError(f"Video {stage} relative L2 error exceeds 0.001")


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
    parser.add_argument("--split-vae", action="store_true")
    parser.add_argument("--vae-decode-size", type=int, choices=range(2, 9))
    parser.add_argument("--vae-windows", type=int, choices=(1, 2), default=1)
    parser.add_argument("--stream-media", action="store_true")
    parser.add_argument("--peer-only", action="store_true")
    parser.add_argument(
        "--handoffs",
        type=int,
        default=0,
        help="Also check peer memory and decoded output after N VAE restores",
    )
    parser.add_argument(
        "--parallel-sizes",
        type=int,
        nargs="+",
        choices=range(2, 9),
        help="Compare these VAE tile worker counts with a fused single-GPU run",
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("Expected positive --samples")
    if args.vae_decode_size and not args.split_vae:
        parser.error("--vae-decode-size requires --split-vae")
    if args.vae_decode_size and args.vae_decode_size > torch.cuda.device_count():
        parser.error("Requested more decoder workers than visible CUDA devices")
    if (
        args.split_vae or args.vae_windows > 1 or args.stream_media or args.peer_only
    ) and not args.parallel_sizes:
        parser.error("Multi-GPU VAE options require --parallel-sizes")
    if args.handoffs < 0 or (args.handoffs and not args.parallel_sizes):
        parser.error("--handoffs requires a nonnegative count and --parallel-sizes")
    if args.parallel_sizes:
        if args.component != "both":
            parser.error("--parallel-sizes requires --component both")
        if max(args.parallel_sizes) > torch.cuda.device_count():
            parser.error("Requested more VAE workers than visible CUDA devices")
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
        if args.parallel_sizes:
            verify_parallel(
                vae,
                folder,
                args.parallel_sizes,
                args.samples,
                out / f"case-{i}.json",
                handoffs=args.handoffs,
                split=args.split_vae,
                decode_size=args.vae_decode_size,
                windows=args.vae_windows,
                stream=args.stream_media,
                peer_only=args.peer_only,
            )
            continue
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
