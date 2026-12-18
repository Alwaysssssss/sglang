# SPDX-License-Identifier: Apache-2.0
"""Move decoded RGB bytes before expanding them to FP32 for the H3 VAE."""

import numpy as np
import torch


def _pixels(frames, device):
    host = torch.empty(frames.shape, dtype=torch.uint8, device="cpu", pin_memory=True)
    np.copyto(host.numpy(), frames, casting="no")
    raw = host.to(device, non_blocking=True).permute(3, 0, 1, 2)[None]
    # A Python scalar makes CUDA multiply by a rounded reciprocal. A device
    # divisor preserves the CPU division, including its last bit.
    divisor = torch.full((), 255.0, dtype=torch.float32, device=device)
    return raw.float().div_(divisor)


def exact_rgb_supported(device):
    frames = np.arange(256, dtype=np.uint8).reshape(1, 16, 16, 1).repeat(3, axis=3)
    ref = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].float().div_(255.0)
    got = _pixels(frames, device).cpu()
    return ref.stride() == got.stride() and torch.equal(
        ref.view(torch.int32), got.view(torch.int32)
    )


def try_encode_guide(guides, video_vae, audio_vae):
    """Keep the native latent metadata and cropping for one silent RGB guide."""
    guide = guides[0] if guides and len(guides) == 1 else None
    frames = getattr(guide, "frames", None)
    if (
        not isinstance(frames, np.ndarray)
        or frames.dtype != np.uint8
        or frames.ndim != 4
        or frames.shape[-1] != 3
    ):
        return None

    device = torch.cuda.current_stream().device
    try:
        pixels = _pixels(frames, device)
    except torch.cuda.OutOfMemoryError:
        # The native encoder can upload from pageable CPU memory. No guide
        # fields have changed yet, so the caller can safely take that path.
        return None
    video = video_vae.encode_condition(pixels, video=len(frames) > 1)
    del pixels
    guide.num_latent_frames, guide.latent_height, guide.latent_width = video.shape[2:]
    guide.frames = None
    if guide.waveform is None:
        # The runner restores the exact precomputed silence after encoding.
        guide.num_audio_latents = 0
        return [video], [], frames.nbytes
    wave = guide.waveform.pin_memory().to(device, non_blocking=True)
    audio = audio_vae.encode(wave)[..., : guide.num_audio_latents].contiguous()
    guide.num_audio_latents = audio.shape[-1]
    guide.waveform = None
    return [video], [audio], frames.nbytes
