"""Replay the real R1 conditioning inputs and compare each output with SwiftVR."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import CLIPImageProcessor, CLIPVisionModel

from sglang.multimodal_gen.runtime.wan21_vsr import model as m
from sglang.multimodal_gen.runtime.wan21_vsr.control import reference_attention
from sglang.multimodal_gen.runtime.wan21_vsr.vae_experiments import configure_vae_experiments


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().view(torch.uint8).numpy()).hexdigest()


def replay(vae, clip, processor, args, expected, records):
    stream = m.StreamingVAE(vae, offload_cache=True, optimize_encode=True)
    reader = m.LQReader(str(args.video), lookback=40)
    if reader.num_frames != 121:
        raise ValueError(f"expected 121 frames, read {reader.num_frames}")
    plan = m.plan_windows(m.stream_latents(121), 9, 2)
    clip_frames = {}
    indices = {start for start, _ in plan}
    done = 0
    def record(name, result, seconds):
        i = len(records[name])
        sha = digest(result)
        row = dict(index=i, sha256=sha, exact=sha == expected[name][i], seconds=seconds)
        if name == "vae_encode" and not row["exact"]:
            path = args.trace / f"vae_encode.{i:04d}.pt"
            if path.exists():
                saved = torch.load(path, map_location="cpu", weights_only=True)
                error = (result.detach().cpu().float() - saved.float()).abs()
                row.update(latent_mae=error.mean().item(), latent_max_abs=error.max().item())
        records[name].append(row)
    with reference_attention():
        for start, _ in plan:
            stream.load()
            for group in range(done, start + 9):
                lo, hi = m.latent_frames(group)
                frames = reader.get([m.reflect_index(i, 121) for i in range(lo, hi)])
                px = m.fit_pixels(m.u8_to_bcfhw(frames, "cuda"), (1440, 2508), (1440, 2560))
                record("fit_pixels", px, None)
                tick = time.monotonic()
                latent = stream.encode(px, torch.bfloat16, final=group == 36)
                torch.cuda.synchronize()
                record("vae_encode", latent, time.monotonic() - tick)
                if group in indices:
                    clip_frames[group] = px[:, :, 0, :1440, :2508].contiguous()
            done = start + 9
            stream.park()
            torch.cuda.synchronize()
            tick = time.monotonic()
            image = m.encode_clip_frame(clip, processor, clip_frames.pop(start), "cuda", torch.bfloat16)
            torch.cuda.synchronize()
            record("encode_clip_frame", image, time.monotonic() - tick)
    reader.close()
    return stream.reused_history()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--vae-experiment", required=True)
    p.add_argument("--runs", type=int, default=1, help="Repeat the same clip on one loaded worker")
    args = p.parse_args()
    if args.runs < 1:
        p.error("--runs must be positive")
    if args.out.exists():
        p.error("use a new output path")
    expected = {"vae_encode": [], "encode_clip_frame": [], "fit_pixels": []}
    for line in (args.trace / "trace.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["name"] in expected:
            expected[row["name"]].append(row["data"]["sha256"])
    assert [len(v) for v in expected.values()] == [37, 5, 37]
    vae = m.AutoencoderKLWan.from_pretrained(
        args.model, subfolder="vae", torch_dtype=torch.bfloat16
    ).cuda().eval()
    clip = CLIPVisionModel.from_pretrained(
        args.model, subfolder="image_encoder", torch_dtype=torch.float32
    ).cuda().eval()
    processor = CLIPImageProcessor.from_pretrained(args.model, subfolder="image_processor")
    configure_vae_experiments(vae, args.vae_experiment)
    runs = []
    for i in range(args.runs):
        records = {name: [] for name in expected}
        result = dict(cold=i == 0, records=records, completed=False)
        runs.append(result)
        torch.cuda.reset_peak_memory_stats()
        try:
            slots, size = replay(vae, clip, processor, args, expected, records)
            result.update(completed=True, reused_history_slots=slots, reused_history_bytes=size)
        finally:
            result["peak_bytes"] = torch.cuda.max_memory_allocated()
            if "compile" in args.vae_experiment:
                from torch._dynamo.utils import counters

                result["unique_graphs"] = counters["stats"]["unique_graphs"]
                result["graph_breaks"] = sum(counters["graph_break"].values())
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(vae_experiment=args.vae_experiment, runs=runs), indent=2) + "\n")
            tmp.replace(args.out)
        for name, rows in records.items():
            print(name, "mismatches", [r["index"] for r in rows if not r["exact"]], flush=True)
    if any(not row["exact"] for r in runs for rows in r["records"].values() for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
