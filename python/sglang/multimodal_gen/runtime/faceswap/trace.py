# SPDX-License-Identifier: Apache-2.0
"""Optional byte-for-byte traces of generated H3 latent rows after each step."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path


def _fingerprint(rows):
    import torch

    # View the original element bits, including BF16, signed zero and NaN
    # payloads. Only tracing incurs a blocking copy from the device.
    raw = rows.detach().contiguous().view(torch.uint8).cpu().numpy()
    return {
        "dtype": str(rows.dtype),
        "shape": list(rows.shape),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


class LatentTrace:
    """One trace per request. Input indices start at zero, reports at one."""

    def __init__(self):
        self.steps = []

    def record(self, i, video, audio):
        if i != len(self.steps):
            raise ValueError(f"Expected step index {len(self.steps)}, got {i}")
        self.steps.append(
            {
                "step": i + 1,
                "video": _fingerprint(video),
                "audio": _fingerprint(audio),
            }
        )

    @contextmanager
    def observe_reference(self, scheduler):
        """Observe the image's own step_post on this scheduler instance only."""
        original = scheduler.step_post
        overridden = "step_post" in vars(scheduler)

        def step_post(*args, **kwargs):
            result = original(*args, **kwargs)
            layout = scheduler.layout
            self.record(
                scheduler.step_index,
                scheduler.video_latents[layout.num_condition_video_rows :],
                scheduler.audio_latents[layout.num_condition_audio_rows :],
            )
            return result

        scheduler.step_post = step_post
        try:
            yield
        finally:
            if overridden:
                scheduler.step_post = original
            else:
                del scheduler.step_post

    def save(self, path):
        if len(self.steps) != 29:
            raise ValueError(f"Expected 29 FaceSwap steps, got {len(self.steps)}")
        Path(path).write_text(
            json.dumps({"steps": self.steps}, indent=2) + "\n", encoding="utf-8"
        )
