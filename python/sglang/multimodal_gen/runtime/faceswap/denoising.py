# SPDX-License-Identifier: Apache-2.0
"""Resolve an H3 sampling schedule without changing the deployed model."""

from typing import Literal, NamedTuple, get_args

DenoiseProfile = Literal["exact", "fast", "faster"]
DENOISE_PROFILES = get_args(DenoiseProfile)


class Denoising(NamedTuple):
    denoise_profile: DenoiseProfile
    faster_steps: int | None

    @classmethod
    def resolve(cls, defaults, profile=None, steps=None, *, reference=False):
        if profile is None:
            profile = defaults.get("denoise_profile", "exact")
        if profile not in DENOISE_PROFILES:
            raise ValueError("denoise_profile must be exact, fast or faster")
        if profile != "exact":
            if defaults.get("exact_only"):
                raise ValueError("This deployment requires denoise_profile=exact")
            if reference or defaults.get("no_optimize"):
                raise ValueError("fast and faster require the optimized H3 sampler")
            if defaults.get("no_cache"):
                raise ValueError("fast and faster conflict with --no-cache")
        # A fixed budget on a faster deployment never follows an override
        # to exact or fast. None selects the frame-dependent budget per chunk.
        if profile == "faster" and steps is None:
            steps = defaults.get("faster_steps")
        if steps is not None and (
            profile != "faster" or type(steps) is not int or steps not in (7, 9)
        ):
            raise ValueError("faster_steps requires denoise_profile=faster and 7 or 9")
        return cls(profile, steps)

    def execution_stats(self, settings):
        stats = {**settings, "denoise_profile": self.denoise_profile}
        if self.faster_steps is None:
            stats.pop("faster_steps", None)
        else:
            stats["faster_steps"] = self.faster_steps
        return stats
