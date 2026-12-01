"""Replay the 121-frame R1 trace to compare last-step choices on frames 117–120."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch

from sglang.multimodal_gen.runtime.wan21_vsr import model
from sglang.multimodal_gen.runtime.wan21_vsr.control import reference_attention
from sglang.multimodal_gen.runtime.wan21_vsr.stream_vae import StreamingVAE


def load(trace, event, step):
    return torch.load(trace / f"{event}.{step:04d}.pt", weights_only=True).cuda()


def tone_for_tail(video):
    reader = model.LQReader(video)
    try:
        frames = reader.get(range(117, 121))
    finally:
        reader.close()
    px = model.fit_pixels(model.u8_to_bcfhw(frames, "cuda"), (1440, 2508),
                          (1440, 2560))
    return model._tone_stats(px[0, :, :, :, :2508])


@torch.no_grad()
def replay(args):
    tones = tone_for_tail(args.input)
    vae = model.AutoencoderKLWan.from_pretrained(
        args.model, subfolder="vae", torch_dtype=torch.bfloat16
    ).cuda().eval()
    state = StreamingVAE(vae, offload_cache=True, tile_decode=True, tile=960, overlap=128)
    if not state._prefetch_decode:
        raise ValueError("Use SGLANG_WAN21_VSR_DECODE_OPT=prefetch for terminal cache discard")
    for window, step in enumerate((2, 5, 8, 11)):
        z = load(args.trace, "bridge_step", step)
        decoded = state.decode(z[:, :, (2 if window else 0):])
        del decoded, z
        torch.cuda.synchronize()
        print(f"Decoder history ready through window {window + 1}", flush=True)
    x2 = load(args.trace, "bridge_step", 13)[:, :, 2:3]
    v1, v2 = [load(args.trace, "velocity", i)[:, :, 2:3].float() for i in (12, 13)]
    candidates = {
        "reference": load(args.trace, "bridge_step", 14)[:, :, 2:3],
        "stop": x2,
        "reuse_v2": x2 - 0.15 * v2,
        "extrapolate": x2 - 0.15 * (v2 + 0.5 * (v2 - v1)),
    }
    nbytes = 1440 * 2508 * 3
    with (args.trace / "rgb.bin").open("rb") as f:
        f.seek(117 * nbytes)
        frozen = torch.frombuffer(bytearray(f.read(4 * nbytes)), dtype=torch.uint8)
        frozen = frozen.reshape(4, 1440, 2508, 3)
    results = {}
    for name, z in candidates.items():
        # Terminal prefetch consumes the lists but never writes updated caches to host.
        branch = copy.copy(state)
        branch._dec_caches = {key: entries.copy() for key, entries in state._dec_caches.items()}
        decoded = branch.decode(z, final=True)[0, :, :, :, :2508]
        sr = model.color_fix(decoded, *tones, "mean_std", 1.5)
        rgb = ((sr + 1) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 3, 0).contiguous().cpu()
        if name == "reference":
            reference = rgb
        error = rgb.float() - reference.float()
        mae = error.abs().mean(dim=(1, 2, 3))
        mse = error.square().mean()
        results[name] = {
            "sha256_rgb": hashlib.sha256(rgb.numpy()).hexdigest(),
            "mae_by_frame": mae.tolist(), "mae": mae.mean().item(),
            "max_abs": int(error.abs().max()),
            "psnr_db": float(10 * torch.log10(255**2 / mse)) if mse > 0 else None,
        }
        del branch, decoded, sr
    return {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
            "matches_frozen_reference_rgb": torch.equal(reference, frozen),
            "frozen_sha256_rgb": hashlib.sha256(frozen.numpy()).hexdigest(),
            "frames": [117, 118, 119, 120], "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("trace", "model", "input", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    with reference_attention():
        report = replay(args)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
