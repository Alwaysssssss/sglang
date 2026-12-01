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
import time
from pathlib import Path

import torch

from sglang.multimodal_gen.runtime.wan21_vsr.autoencoder_kl_wan import AutoencoderKLWan
from sglang.multimodal_gen.runtime.wan21_vsr.control import reference_attention


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_stream(path):
    spec = importlib.util.spec_from_file_location("decode_replay_stream", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.StreamingVAE


@torch.no_grad()
def run_sequence(vae, stream_cls, windows, discard_terminal=None):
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
        hashes = []
        for frame_index in range(decoded.shape[2]):
            frame = decoded[0, :, frame_index].contiguous().cpu().numpy()
            hashes.append(hashlib.sha256(frame).hexdigest())
        records.append(dict(
            seconds=elapsed, peak_bytes=peak, cache_transfer_bytes=stream.moved_bytes - prior_moved,
            frame_sha256=hashes,
        ))
        print(f"window {len(records)}: {elapsed:.3f}s, {peak / 2**30:.2f} GiB", flush=True)
        del decoded
    if sum(len(r["frame_sha256"]) for r in records) != 121:
        raise ValueError("Expected 121 frames")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("trace", "model", "stream", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--runs", type=int, default=3, help="Measured sequences after one warmup")
    p.add_argument("--reference", type=Path, help="Compare every frame to a baseline replay JSON")
    p.add_argument("--discard-terminal", action=argparse.BooleanOptionalAction, default=None,
                   help="Mark the last decoded window as final (default: if supported by the snapshot)")
    args = p.parse_args()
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
    stream_cls = load_stream(args.stream)
    vae = AutoencoderKLWan.from_pretrained(
        args.model, subfolder="vae", torch_dtype=torch.bfloat16
    ).cuda().eval()
    result = dict(
        gpu=torch.cuda.get_device_name(),
        pytorch=str(torch.__version__),
        cudnn=torch.backends.cudnn.version(),
        implementation_sha256=digest(args.stream),
        trace_sha256={f.name: digest(f) for f in files},
        decode_opt=os.getenv("SGLANG_WAN21_VSR_DECODE_OPT", "snapshot_default"),
        discard_terminal=("final" in inspect.signature(stream_cls.decode).parameters
                          if args.discard_terminal is None else args.discard_terminal),
        runs=[],
    )
    reference = None
    if args.reference:
        baseline = json.loads(args.reference.read_text())
        if result["trace_sha256"] != baseline["trace_sha256"]:
            p.error("reference replay used different input latents")
        measured = [r for r in baseline["runs"] if not r["warmup"]]
        if not measured:
            p.error("reference needs at least one completed measured run")
        reference = [h for w in measured[-1]["windows"] for h in w["frame_sha256"]]
        if any(
            [h for w in r["windows"] for h in w["frame_sha256"]] != reference
            for r in measured
        ):
            p.error("reference measured runs differ from one another")
    with reference_attention():
        for index in range(args.runs + 1):
            torch.cuda.empty_cache()
            rows = run_sequence(vae, stream_cls, windows, args.discard_terminal)
            total = sum(r["seconds"] for r in rows)
            print(f"run {index} decode total {total:.3f}s", flush=True)
            record = dict(warmup=index == 0, seconds=total, windows=rows)
            frames = [h for w in rows for h in w["frame_sha256"]]
            if reference is None and index == 1:
                reference = frames
            if reference is not None:
                record["mismatched_frames"] = [
                    i for i, (a, b) in enumerate(zip(reference, frames, strict=True)) if a != b
                ]
            result["runs"].append(record)
            temp = args.out.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2) + "\n")
            temp.replace(args.out)
    if any(r.get("mismatched_frames") for r in result["runs"]):
        raise SystemExit("One or more decoded float32 RGB frames differ from the baseline.")


if __name__ == "__main__":
    main()
