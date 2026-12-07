"""Replay all five real 2K student output windows through one Wan21 decoder.

Pass the trace directory for the 121-frame clip, the model root with its vae/
subfolder, an explicit stream_vae.py snapshot, and a new JSON result path.
The reported times cover decode only. Frame hashes cover full padded float32
RGB before color correction, crop, quantization, or video encoding.
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import resource
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from sglang.multimodal_gen.runtime.wan21_vsr.autoencoder_kl_wan import AutoencoderKLWan
from sglang.multimodal_gen.runtime.wan21_vsr.control import reference_attention
from sglang.multimodal_gen.runtime.wan21_vsr.vae_experiments import configure_vae_experiments


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_stream(path):
    spec = importlib.util.spec_from_file_location("decode_replay_stream", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.StreamingVAE


@torch.no_grad()
def run_sequence(vae, stream_cls, windows, discard_terminal=None, compare_rgb=None, raw_output=None,
                 checkpoint=None):
    stream = stream_cls(vae, offload_cache=True, tile_decode=True, tile=960, overlap=128)
    supports_final = "final" in inspect.signature(stream.decode).parameters
    if discard_terminal is None:
        discard_terminal = supports_final
    if discard_terminal and not supports_final:
        raise ValueError("Snapshot does not accept final=True")
    records = []
    for window_index, latent in enumerate(windows):
        prior_moved = stream.moved_bytes
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        if discard_terminal and window_index == len(windows) - 1:
            decoded = stream.decode(latent, final=True)
        else:
            decoded = stream.decode(latent)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        host_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        hashes = []
        for frame_index in range(decoded.shape[2]):
            frame = decoded[0, :, frame_index].contiguous().cpu().numpy()
            hashes.append(hashlib.sha256(frame).hexdigest())
        record = dict(
            seconds=elapsed, peak_bytes=peak, cache_transfer_bytes=stream.moved_bytes - prior_moved,
            frame_sha256=hashes, host_peak_kib=host_peak, peak_reserved_bytes=peak_reserved,
        )
        if Path("/proc/self/smaps_rollup").exists():
            record["host_pss_kib"] = next(int(line.split()[1]) for line in
                                          Path("/proc/self/smaps_rollup").read_text().splitlines()
                                          if line.startswith("Pss:"))
        if hasattr(stream, "_pinned"):
            record["pinned_cache_bytes"] = sum(t.numel() * t.element_size()
                                               for t in stream._pinned.values() if t.is_pinned())
        if compare_rgb is not None:
            start = sum(len(w["frame_sha256"]) for w in records)
            record["rgb24"] = compare_rgb(decoded, start, raw_output)
        if hasattr(stream, "reused_history"):
            record["reused_history_slots_cumulative"], record["reused_history_bytes_cumulative"] = stream.reused_history()
        records.append(record)
        if checkpoint is not None:
            checkpoint(records)
        print(f"window {len(records)}: {elapsed:.3f}s, {peak / 2**30:.2f} GiB", flush=True)
        del decoded
    if sum(len(r["frame_sha256"]) for r in records) != 121:
        raise ValueError("Expected 121 frames")
    return records


def rgb_comparison(video, trace):
    """Apply the deployed R1 crop/colour pipeline before comparing each RGB24 frame."""
    from sglang.multimodal_gen.runtime.wan21_vsr import model as m
    from sglang.multimodal_gen.runtime.wan21_vsr.compare import ssim_rgb

    reader = m.LQReader(str(video), lookback=40)
    records = [json.loads(line) for line in (trace / "trace.jsonl").read_text().splitlines()]
    frozen = [row["data"] for row in records if row["name"] == "rgb"]
    if len(frozen) != 121 or reader.num_frames != 121:
        raise ValueError("RGB alignment expects the frozen 121-frame source")
    reference = np.memmap(trace / "rgb.bin", mode="r", dtype=np.uint8, shape=(121, 1440, 2508, 3))
    means, stds = [], []
    try:
        for j in range(m.stream_latents(121)):
            lo, hi = m.latent_frames(j)
            group = reader.get([m.reflect_index(i, 121) for i in range(lo, hi)])
            px = m.fit_pixels(m.u8_to_bcfhw(group, "cuda"), (1440, 2508), (1440, 2560))
            mean, std = m._tone_stats(px[0, :, :, :, :2508])
            means.append(mean)
            stds.append(std)
    finally:
        reader.close()
    mean, std = torch.cat(means, 1), torch.cat(stds, 1)

    passed_so_far = True

    def compare(decoded, start, raw_output):
        nonlocal passed_so_far
        if start == 0:
            passed_so_far = True
        stop = start + decoded.shape[2]
        # Grouped decoding changes the shape of the decode call. Colour
        # correction still consumes the original delivery windows.
        for boundary in (33, 61, 89, 117):
            if start < boundary < stop:
                cut = boundary - start
                return compare(decoded[:, :, :cut], start, raw_output) + compare(
                    decoded[:, :, cut:], boundary, raw_output
                )
        frames = m.color_fix(decoded[0, :, :, :, :2508], mean[:, start:stop],
                             std[:, start:stop], "mean_std", 1.5)
        frames = ((frames + 1.0) * 127.5).round().clamp(0, 255)
        rgb = frames.to(torch.uint8).permute(1, 2, 3, 0).contiguous().cpu().numpy()
        if raw_output is not None:
            raw_output.write(memoryview(rgb))
        metrics = []
        for i, frame in enumerate(rgb, start):
            exact = hashlib.sha256(frame).hexdigest() == frozen[i]["sha256"]
            if exact:
                mae = mse = max_error = 0
                ssim = 1.0
            else:
                delta = frame.astype(np.float32) - reference[i]
                mae = float(np.abs(delta).mean(dtype=np.float64))
                mse = float(np.square(delta).mean(dtype=np.float64))
                max_error = int(np.abs(delta).max())
                ssim = ssim_rgb(frame, reference[i]) if max_error < 5 and passed_so_far else None
                passed_so_far &= max_error < 5 and ssim is not None and ssim >= 0.985
            metrics.append(dict(frame=i, exact=exact, mae=mae, max_error=max_error,
                                ssim_rgb=ssim, psnr=float(10 * np.log10(255**2 / mse)) if mse else "inf"))
        return metrics

    return compare


def deliver_rgb(raw, video, destination, reference, preencode_pass):
    from sglang.multimodal_gen.runtime.wan21_vsr import model as m
    from sglang.multimodal_gen.runtime.wan21_vsr.compare import compare_media, decoded_rgb_metrics

    meta = m.fill_color_tags(m.probe_video(str(video)))
    recipe = SimpleNamespace(x264_preset="slow", crf=12, video_bitrate=None)
    profile = m.sr_encode_profile(meta, recipe, ".mp4")
    raw.seek(0)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        encoded = str(Path(directory) / "encoded.mp4")
        with m.VideoWriterFfmpeg(encoded, 2508, 1440, 24, profile=profile) as writer:
            for i in range(121):
                frame = np.fromfile(raw, dtype=np.uint8, count=1440 * 2508 * 3)
                writer.write(frame.reshape(1440, 2508, 3))
        m.remux_like_source(encoded, str(destination), meta, n_frames=121, fps=24)
    media = compare_media(reference, destination)
    media["mp4_sha256"] = digest(destination)
    media["mp4_exact"] = media["mp4_sha256"] == digest(reference)
    if preencode_pass and not media["pass_exact"]:
        media["rgb_frames"] = decoded_rgb_metrics(reference, destination, (1440, 2508, 3))
    return media


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("trace", "model", "stream", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--runs", type=int, default=3, help="Measured sequences after one warmup")
    p.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--vae-experiment", default="", help="Comma-separated Wan21 VAE options")
    p.add_argument("--group-windows", action="store_true", help="Decode the five windows in 1+2+2 groups")
    p.add_argument("--rgb-source-video", type=Path, help="Align R1 colour-corrected RGB24 against trace/rgb.bin")
    p.add_argument("--reference-media", type=Path, help="Encode each replay to MP4 and compare the frozen delivery")
    p.add_argument("--reference", type=Path, help="Compare every frame to a baseline replay JSON")
    p.add_argument("--discard-terminal", action=argparse.BooleanOptionalAction, default=None,
                   help="Mark the last decoded window as final (default: if supported by the snapshot)")
    args = p.parse_args()
    if args.reference_media and not args.rgb_source_video:
        p.error("--reference-media needs --rgb-source-video for colour correction")
    if args.out.exists():
        p.error("choose a fresh result file")
    if args.runs < 1:
        p.error("--runs must be positive")
    files = [args.trace / f"bridge_step.{step:04d}.pt" for step in (2, 5, 8, 11, 14)]
    windows = []
    for path, start, length in zip(files, (0, 2, 2, 2, 2), (9, 7, 7, 7, 1), strict=True):
        z = torch.load(path, weights_only=True)
        if z.shape != (1, 16, 9, 180, 320):
            raise ValueError(f"unexpected window shape from {path}: {tuple(z.shape)}")
        windows.append(z.cuda()[:, :, start : start + length])
    if args.group_windows:
        windows = [windows[0], torch.cat(windows[1:3], 2), torch.cat(windows[3:5], 2)]
    compare_rgb = rgb_comparison(args.rgb_source_video, args.trace) if args.rgb_source_video else None
    stream_cls = load_stream(args.stream)
    vae = AutoencoderKLWan.from_pretrained(
        args.model, subfolder="vae", torch_dtype=torch.bfloat16
    ).cuda().eval()
    configure_vae_experiments(vae, args.vae_experiment)
    result = dict(
        gpu=torch.cuda.get_device_name(),
        pytorch=str(torch.__version__),
        cudnn=torch.backends.cudnn.version(),
        vae_experiment=args.vae_experiment,
        group_windows=args.group_windows,
        implementation_sha256=digest(args.stream),
        vae_python_sha256=digest(Path(inspect.getfile(AutoencoderKLWan))),
        experiment_python_sha256=digest(Path(inspect.getfile(configure_vae_experiments))),
        trace_sha256={f.name: digest(f) for f in files},
        decode_opt=os.getenv("SGLANG_WAN21_VSR_DECODE_OPT", "snapshot_default"),
        discard_terminal=("final" in inspect.signature(stream_cls.decode).parameters
                          if args.discard_terminal is None else args.discard_terminal),
        runs=[],
    )
    reference = None
    if args.reference:
        baseline = json.loads(args.reference.read_text())
        if "requests" in baseline:
            # Historical interleaved R1 replay, with five ordered latent hashes.
            expected_inputs = dict(zip((f.name for f in files), baseline["source"]["files"], strict=True))
            measured = [row for row in baseline["requests"] if row["round"] > 0]
        else:
            expected_inputs = baseline["trace_sha256"]
            measured = [r for r in baseline["runs"] if not r["warmup"]]
        if result["trace_sha256"] != expected_inputs:
            p.error("reference replay used different input latents")
        if not measured:
            p.error("reference needs at least one completed measured run")
        reference = [h for w in measured[-1]["windows"] for h in w["frame_sha256"]]
        if any(
            [h for w in r["windows"] for h in w["frame_sha256"]] != reference
            for r in measured
        ):
            p.error("reference measured runs differ from one another")
    with reference_attention():
        for index in range(args.runs + int(args.warmup)):
            torch.cuda.empty_cache()
            media = None
            partial = args.out.with_suffix(".partial.json")

            def checkpoint(rows):
                actual = [h for w in rows for h in w["frame_sha256"]]
                mismatches = ([i for i, h in enumerate(actual) if h != reference[i]]
                              if reference is not None else None)
                partial.write_text(json.dumps(dict(run=index, windows=rows, mismatched_frames=mismatches), indent=2))

            with tempfile.TemporaryFile() if args.reference_media else nullcontext() as raw:
                rows = run_sequence(
                    vae, stream_cls, windows, args.discard_terminal, compare_rgb, raw,
                    checkpoint=checkpoint if "compile" in args.vae_experiment else None,
                )
                rgb = [frame for w in rows for frame in w.get("rgb24", ())]
                preencode_pass = bool(rgb) and all(
                    f["max_error"] < 5 and f["ssim_rgb"] is not None and f["ssim_rgb"] >= 0.985
                    for f in rgb
                )
                if args.reference_media:
                    destination = args.out.with_suffix(f".run{index}.mp4")
                    media = deliver_rgb(raw, args.rgb_source_video, destination, args.reference_media, preencode_pass)
            total = sum(r["seconds"] for r in rows)
            print(f"run {index} decode total {total:.3f}s", flush=True)
            record = dict(warmup=args.warmup and index == 0, first_sequence=index == 0,
                          seconds=total, windows=rows)
            if media is not None:
                record["delivery"] = media
            if rgb:
                delivery_pass = None
                if media is not None:
                    delivery_pass = media["pass_exact"] or (
                        media["reference"] == media["candidate"] and media["audio_packets_equal"]
                        and len(media.get("rgb_frames", ())) == 121
                        and all(f["max_error"] < 5 and f["ssim_rgb"] >= 0.985 for f in media["rgb_frames"])
                    )
                    if not preencode_pass and not media["pass_exact"]:
                        delivery_pass = None
                record["lightweight_gate"] = dict(
                    preencode_pass=preencode_pass, delivery_pass=delivery_pass,
                    passed=preencode_pass and delivery_pass, max_error_exclusive=5, min_ssim=0.985,
                )
            if "compile" in args.vae_experiment:
                from torch._dynamo.utils import counters

                record["unique_graphs"] = counters["stats"]["unique_graphs"]
                record["graph_breaks"] = sum(counters["graph_break"].values())
            frames = [h for w in rows for h in w["frame_sha256"]]
            if reference is None and not record["warmup"]:
                reference = frames
            if reference is not None:
                record["mismatched_frames"] = [
                    i for i, (a, b) in enumerate(zip(reference, frames, strict=True)) if a != b
                ]
            result["runs"].append(record)
            temp = args.out.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2) + "\n")
            temp.replace(args.out)
            if "compile" in args.vae_experiment:
                partial.unlink(missing_ok=True)
    if any(r.get("mismatched_frames") or not r.get("delivery", {}).get("mp4_exact", True)
           or any(not f["exact"] for w in r["windows"] for f in w.get("rgb24", ())) for r in result["runs"]):
        raise SystemExit("Exact FP32, RGB24 or MP4 alignment failed. See the per-run results.")


if __name__ == "__main__":
    main()
