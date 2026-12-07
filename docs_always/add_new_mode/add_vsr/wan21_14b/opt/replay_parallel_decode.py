"""Two-GPU R1 tile decode of frozen five-window HQ latents, checked against saved float RGB hashes."""

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
from contextlib import nullcontext
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from sglang.multimodal_gen.runtime.wan21_vsr.autoencoder_kl_wan import AutoencoderKLWan
from sglang.multimodal_gen.runtime.wan21_vsr.control import reference_attention
from sglang.multimodal_gen.runtime.wan21_vsr.stream_vae import StreamingVAE, _ramp, _spans


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def synchronize():
    for device in (0, 1):
        torch.cuda.synchronize(device)


def transfer_probe():
    """Effective wall time from both devices idle until copies complete. Checks every byte."""
    # PyTorch orders each peer copy against both devices' current streams.
    # Independent stream pairs keep opposite directions from serializing.
    streams = [[torch.cuda.Stream(device=device) for device in (0, 1)] for _ in (0, 1)]
    records = []
    for size in (16 * 180 * 320 * 2, 3 * 4 * 960 * 960 * 2, 129600 * 5120 * 2):
        src = [torch.arange(size, dtype=torch.uint8, device=f"cuda:{d}").add_(d) for d in (0, 1)]
        dst = [torch.empty_like(x) for x in src]
        for destinations in ((0,), (1,), (0, 1)):
            times = []
            for _ in range(5):
                synchronize()
                started = time.perf_counter()
                for d in destinations:
                    with torch.cuda.stream(streams[d][0]), torch.cuda.stream(streams[d][1]):
                        dst[d].copy_(src[1 - d], non_blocking=True)
                synchronize()
                times.append(time.perf_counter() - started)
            exact = all(torch.equal(dst[d], src[d].sub(1 if d == 1 else -1)) for d in destinations)
            if not exact:
                raise ValueError("P2P payload comparison failed")
            records.append({
                "bytes_per_direction": size, "destinations": destinations, "samples_s": times,
                "aggregate_gb_per_s": size * len(destinations) / statistics.median(times) / 1e9,
                "exact": exact,
            })
        del src, dst
    return records


def transfer_with_weight_load():
    """Time one hidden crossing on its own stream while both GPUs fetch two block-sized payloads."""
    nbytes = 129600 * 5120 * 2
    weight_bytes = 768 * 2**20
    host = torch.full((weight_bytes,), 123, dtype=torch.uint8, pin_memory=True)
    weights = [torch.empty_like(host, device=d) for d in (0, 1)]
    hidden = [torch.full((nbytes,), 17+d, dtype=torch.uint8, device=d) for d in (0, 1)]
    loads = [torch.cuda.Stream(device=d) for d in (0, 1)]
    copies = [torch.cuda.Stream(device=d) for d in (0, 1)]
    results = []
    for dest in (0, 1):
        dst = torch.empty_like(hidden[dest])
        samples = []
        for _ in range(5):
            synchronize()
            for d in (0, 1):
                with torch.cuda.stream(loads[d]):
                    weights[d].copy_(host, non_blocking=True)
                    weights[d].copy_(host, non_blocking=True)
            with torch.cuda.stream(copies[0]), torch.cuda.stream(copies[1]):
                # CUDA cross-device copy_ launches on the source stream.
                src_stream = copies[1-dest]
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record(src_stream)
                dst.copy_(hidden[1-dest], non_blocking=True)
                end.record(src_stream)
                end.synchronize()
                samples.append(start.elapsed_time(end))
        synchronize()
        if not torch.equal(dst, hidden[1-dest].to(dest)) or any(not (w == 123).all().item() for w in weights):
            raise ValueError("peer copy or concurrent H2D payload differs")
        results.append(dict(destination=dest, hidden_bytes=nbytes, h2d_bytes_per_gpu=2*weight_bytes,
                            gpu_ms=samples, exact=True))
    return results


@torch.no_grad()
def decode_tile(stream, x, index, row, col, first, final):
    device = stream.vae.device
    with torch.cuda.device(device):
        t = stream.tile // 8
        cache = stream._tile_cache("dec", index)
        pieces = [
            stream.vae.decoder(x[:, :, i:i + 1, row:row+t, col:col+t],
                               feat_cache=cache, feat_idx=[0], first_chunk=first and i == 0)
            for i in range(x.shape[2])
        ]
        value = torch.cat(pieces, dim=2)
        if final:
            cache.clear()
        else:
            stream._tile_done("dec", index)
        return value


@torch.no_grad()
def replay_window(streams, pool, latent, first, final):
    owner = streams[0]
    synchronize()
    for d in (0, 1):
        torch.cuda.reset_peak_memory_stats(d)
    started = time.perf_counter()
    z = latent.to(device=owner.vae.device, dtype=owner.vae.dtype)
    mean, std = owner._stats(z, reuse=True)
    x = owner.vae.post_quant_conv(z * std + mean)
    peer_x = x.to(streams[1].vae.device, non_blocking=True)
    _, _, n, h, w = x.shape
    t, s = owner.tile // 8, (owner.tile - owner.overlap) // 8
    rows, cols = _spans(h, t, s), _spans(w, t, s)
    wr = _ramp([r * 8 for r in rows], owner.tile, h * 8, x.device)
    wc = _ramp([c * 8 for c in cols], owner.tile, w * 8, x.device)
    tiles = [(a, b, r, c) for a, r in enumerate(rows) for b, c in enumerate(cols)]
    wsum = torch.zeros(h * 8, w * 8, device=x.device)
    out = torch.zeros(z.shape[0], 3, 4 * n - (3 if first else 0), h * 8, w * 8, device=x.device)
    copy_events = []
    peer_join_seconds = 0.0
    peer_bytes = 0
    for k in range(0, len(tiles), 2):
        # Fixed round-robin owners, at most one remote tile in flight.
        remote = None
        if k + 1 < len(tiles):
            a, b, r, c = tiles[k + 1]
            remote = pool.submit(decode_tile, streams[1], peer_x, (a, b), r, c, first, final)
        a, b, r, c = tiles[k]
        local = decode_tile(owner, x, (a, b), r, c, first, final)
        for i, (a, b, r, c) in enumerate(tiles[k:k+2]):
            if i == 0:
                tile = local
            else:
                start_join = time.perf_counter()
                peer_tile = remote.result()
                peer_join_seconds += time.perf_counter() - start_join
                # Transfer the decoder dtype before its lossless expansion to FP32.
                peer_bytes += peer_tile.nbytes
                before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                before.record()
                tile = peer_tile.to(x.device, non_blocking=True)
                after.record()
                copy_events.append((before, after))
            d = tile.float()
            weight = wr[a][:, None] * wc[b][None, :]
            ry = slice(r * 8, r * 8 + d.shape[-2])
            cx = slice(c * 8, c * 8 + d.shape[-1])
            wsum[ry, cx].add_(weight)
            out[..., ry, cx].add_(d.mul_(weight))
            del d, tile
    out.div_(wsum).clamp_(-1, 1)
    synchronize()
    return out, {
        "seconds": time.perf_counter() - started,
        "peak_allocated_bytes": [torch.cuda.max_memory_allocated(d) for d in (0, 1)],
        "owner_to_peer_bytes": peer_x.nbytes, "peer_to_owner_bytes": peer_bytes,
        "peer_copy_and_wait_ms": sum(a.elapsed_time(b) for a, b in copy_events),
        "peer_thread_join_seconds": peer_join_seconds,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "model", "reference", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--video", type=Path, help="R1 source to align encoder-input RGB and the final media")
    p.add_argument("--reference-media", type=Path)
    p.add_argument("--cache", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--runs", type=int, default=2, help="total sequences, including first/cold")
    args = p.parse_args()
    if bool(args.video) != bool(args.reference_media):
        p.error("delivery checks require both --video and --reference-media")
    if args.runs < 1 or args.out.exists():
        p.error("positive run count and fresh result path required")
    if torch.cuda.device_count() != 2:
        p.error("make exactly two CUDA devices visible")
    reference = json.loads(args.reference.read_text())
    stored = reference["requests"][0]["windows"]
    files = [args.trace / f"bridge_step.{n:04d}.pt" for n in (2, 5, 8, 11, 14)]
    checksums = [file_hash(f) for f in files]
    if checksums != reference["source"]["files"]:
        p.error("reference and input traces differ")
    if [len(w["frame_sha256"]) for w in stored] != [33, 28, 28, 28, 4]:
        p.error("expected complete five-window R1 frame reference")
    windows = [torch.load(f, weights_only=True).cuda()[:, :, start:start+n] for f, start, n in
               zip(files, (0, 2, 2, 2, 2), (9, 7, 7, 7, 1), strict=True)]
    peer_access = [torch.cuda.can_device_access_peer(i, 1 - i) for i in (0, 1)]
    result = {
        "cache": args.cache, "input_sha256": checksums, "reference_sha256": file_hash(args.reference),
        "script_sha256": file_hash(Path(__file__)), "torch": str(torch.__version__),
        "cudnn": torch.backends.cudnn.version(), "peer_access": peer_access,
        "gpu": [str(torch.cuda.get_device_properties(i)) for i in (0, 1)],
        "weight_sha256": file_hash(args.model / "vae/diffusion_pytorch_model.safetensors"),
        "p2p": transfer_probe(), "runs": [],
    }
    vaes = [AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.bfloat16)
            .to(f"cuda:{d}").eval() for d in (0, 1)]
    align_rgb = None
    if args.video:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from benchmark_decode_replay import deliver_rgb, rgb_comparison
        from sglang.multimodal_gen.runtime.wan21_vsr.compare import frame_timing

        align_rgb = rgb_comparison(args.video, args.trace)
        result["source_sha256"] = file_hash(args.video)
        result["delivery"] = []
    os.environ["SGLANG_WAN21_VSR_DECODE_OPT"] = "terminal"
    with reference_attention(), ThreadPoolExecutor(max_workers=1) as pool:
        for run in range(args.runs):
            streams = [StreamingVAE(vae, offload_cache=args.cache == "cpu", tile_decode=True)
                       for vae in vaes]
            records = []
            result["runs"].append(records)
            with tempfile.TemporaryFile() if align_rgb else nullcontext() as raw:
                for i, z in enumerate(windows):
                    rgb, row = replay_window(streams, pool, z, i == 0, i == len(windows) - 1)
                    hashes = [hashlib.sha256(frame.contiguous().cpu().numpy()).hexdigest()
                              for frame in rgb[0].unbind(1)]
                    reference_frames = stored[i]["frame_sha256"]
                    row.update(frame_sha256=hashes, mismatched_frames=[
                        j for j, (a, b) in enumerate(zip(reference_frames, hashes, strict=True)) if a != b])
                    if align_rgb:
                        start = sum(len(w["frame_sha256"]) for w in records)
                        row["rgb24"] = align_rgb(rgb, start, raw)
                    records.append(row)
                    tmp = args.out.with_suffix(".tmp")
                    tmp.write_text(json.dumps(result, indent=2) + "\n")
                    tmp.replace(args.out)
                    print(f"run {run} window {i} {row['seconds']:.3f}s "
                          f"unequal={len(row['mismatched_frames'])}", flush=True)
                    if row["mismatched_frames"] and not align_rgb:
                        raise SystemExit("FP32 frame hashes differ; stopped the replay")
                    del rgb
                if align_rgb:
                    metrics = [f for w in records for f in w["rgb24"]]
                    pre_pass = len(metrics) == 121 and all(
                        f["max_error"] < 5 and f["ssim_rgb"] is not None and f["ssim_rgb"] >= 0.985
                        for f in metrics)
                    media_path = args.out.with_name(f"{args.out.stem}.{run}.mp4")
                    delivery = deliver_rgb(raw, args.video, media_path, args.reference_media, pre_pass)
                    rgb_pass = (len(delivery.get("rgb_frames", [])) == 121
                                and all(f["max_error"] < 5 and f["ssim_rgb"] >= 0.985
                                        for f in delivery["rgb_frames"]))
                    delivery["same_pts"] = (delivery["mp4_exact"] or
                                            frame_timing(args.reference_media) == frame_timing(media_path))
                    delivery["preencode_pass"] = pre_pass
                    delivery["delivery_pass"] = delivery["same_pts"] and (delivery["mp4_exact"] or delivery["pass_exact"] or
                        (delivery["reference"] == delivery["candidate"] and delivery["audio_packets_equal"]
                         and rgb_pass))
                    result["delivery"].append(delivery)
                    tmp.write_text(json.dumps(result, indent=2) + "\n")
                    tmp.replace(args.out)
                    if not pre_pass or not delivery["delivery_pass"]:
                        raise SystemExit("RGB acceptance failed; see saved per-frame comparisons")
            del streams


if __name__ == "__main__":
    main()
