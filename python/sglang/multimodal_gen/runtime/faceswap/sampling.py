# SPDX-License-Identifier: Apache-2.0
"""Run SGLang H3 timestep expansion and target updates on guide-first layouts."""

import torch

from ..models.schedulers.minimax_h3 import expand_timesteps, update_target_rows_
from .denoising import Denoising


class _Coefficients:
    def __init__(self, sigmas, timesteps):
        # Preserve the FP32 round trip through t, including on the final step.
        self.sigma_t = 1.0 - timesteps
        self.grid = sigmas.tolist()
        self.ratio = sigmas[1:] / sigmas[:-1]
        self.complement = 1.0 - self.ratio


def _grids(s):
    return s.video_sigmas, s.video_timesteps, s.audio_sigmas, s.audio_timesteps


class _Schedule:
    """One entry per H3 step. The four row groups do not depend on sequence length."""

    def __init__(self, s, image_anchor, audio_anchor, present):
        self.anchors = image_anchor, audio_anchor
        self.grids = _grids(s)
        self.versions = [None if t.is_inference() else t._version for t in self.grids]
        self.video = _Coefficients(s.video_sigmas, s.video_timesteps)
        self.audio = _Coefficients(s.audio_sigmas, s.audio_timesteps)
        self.steps = []
        self.maps = {}
        # Deduplicate the four representative rows exactly as in the full
        # layout. Slot 0 is text and target video. The other slots are
        # condition video, target audio and condition audio, respectively.
        slots = torch.arange(1, 4, device="cpu").split(1)
        indices = [
            slot if used else slot[:0]
            for slot, used in zip(slots, present, strict=True)
        ]
        patterns = {}
        device = s.video_timesteps.device
        grid = zip(s.video_timesteps.tolist(), s.audio_timesteps.tolist(), strict=True)
        for tv, ta in grid:
            values = (max(tv, image_anchor), ta, audio_anchor)
            unique, mapping, pattern = expand_timesteps(
                seq_len=4,
                device=torch.device("cpu"),
                base_timestep=tv,
                has_base_rows=True,
                groups=tuple(zip(indices, values, strict=True)),
                inverse_indices_by_pattern=patterns,
            )
            if pattern not in self.maps:
                self.maps[pattern] = mapping.to(device)
            self.steps.append((unique, unique.to(device), pattern))

    def matches(self, s, image_anchor, audio_anchor):
        # Only reuse grids belonging to this runner, with no replacements or
        # in-place edits. Inference tensors have no mutation counter.
        return self.anchors == (image_anchor, audio_anchor) and all(
            old is new and version is not None and version == new._version
            for old, new, version in zip(
                self.grids, _grids(s), self.versions, strict=True
            )
        )


def prepare_schedule(scheduler, image_anchor, audio_anchor):
    """Precompute the normal guide + reference schedule once after init_modules."""
    scheduler._faceswap_schedule = _Schedule(
        scheduler, image_anchor, audio_anchor, (True, True, True)
    )


class _Velocity:
    """Predict skipped velocities and compensate at the next H3 evaluation.

    The reference blend advances the state by approximately Δsigma * velocity.
    On receipt of the right endpoint, integrate the difference between linear
    interpolation and the predictions over the missing interval. The two H3
    modalities have different grids, so keep separate histories and weights.
    """

    def __init__(self, coefficients):
        self.grid = coefficients.grid
        self.previous = self.latest = None

    def predict(self, i):
        g = self.grid
        k, older = self.previous
        j, last = self.latest
        # Dampen extrapolation of noisy early BF16 finite differences.
        weight = 0.35 * (g[i] - g[j]) / (g[j] - g[k])
        return last + weight * (last - older)

    def observe(self, i, current):
        g = self.grid
        result = current
        if self.latest is not None:
            j, last = self.latest
            for k in range(j + 1, i):
                fraction = (g[k] - g[j]) / (g[i] - g[j])
                scale = (g[k + 1] - g[k]) / (g[i + 1] - g[i])
                estimate = last + fraction * (current - last)
                result = result + scale * (estimate - self.predict(k))
        # Keep only two raw endpoint predictions, never the corrected update.
        self.previous, self.latest = self.latest, (i, current)
        return result.clone() if result is current else result


class Target:
    """Only the generated suffix moves. The prefix holds guide/reference rows."""

    def __init__(self, latents, start, coefficients, *, fast=False):
        self.start = start
        self.rows = latents[start:]
        self.scratch = torch.empty_like(self.rows)
        self.coefficients = coefficients
        self.velocity = _Velocity(coefficients) if fast else None

    def step(self, prediction, i):
        # update_target_rows_ overwrites its velocity. Only exact evaluations
        # can safely give it the original FP32 output as scratch.
        if prediction is None:
            velocity = self.velocity.predict(i)
        else:
            velocity = prediction[self.start :].float()
            if self.velocity is not None:
                velocity = self.velocity.observe(i, velocity)
        c = self.coefficients
        update_target_rows_(
            self.rows,
            velocity,
            sigma_t=c.sigma_t[i],
            sigma_curr=c.grid[i],
            sigma_ratio=c.ratio[i],
            one_minus_sigma_ratio=c.complement[i],
            denoised_scratch=self.scratch,
        )


# Fast keeps 15 joint evaluations for every length. Faster uses the original
# short/long schedules unless an explicit forward budget is requested.
_FAST_EVALUATIONS = (0, 1, 3, 5, 8, 11, 14, 17, 20, 22, 24, 25, 26, 27, 28)
_FASTER_EVALUATIONS = {
    7: (0, 1, 8, 15, 21, 26, 28),
    9: (0, 1, 6, 11, 16, 21, 24, 26, 28),
}


def _evaluations(s, profile, frames, *, faster_steps=None):
    if faster_steps is not None and (
        profile != "faster" or faster_steps not in _FASTER_EVALUATIONS
    ):
        raise ValueError("faster_steps requires the faster profile and 7 or 9 forwards")
    if profile == "exact":
        return range(s.infer_steps)
    if frames not in range(22, 363, 17):
        raise ValueError("Fast FaceSwap requires an H3 frame count in [22, 362]")
    if profile not in ("fast", "faster") or (
        s.infer_steps,
        s.video_shift,
        s.audio_shift,
    ) != (29, 12, 3):
        raise ValueError(
            "Fast FaceSwap requires the 29-step H3 schedule with shifts 12/3"
        )
    if profile == "fast":
        return _FAST_EVALUATIONS
    if faster_steps is None:
        faster_steps = 7 if frames <= 39 else 9
    return _FASTER_EVALUATIONS[faster_steps]


def _check_predictions(video, audio, index):
    valid = torch.isfinite(video).all() & torch.isfinite(audio).all()
    if not valid.item():
        raise FloatingPointError(
            f"Nonfinite FaceSwap prediction at step {index + 1}. Disable experimental precision options."
        )


def denoise(runner, image_anchor, audio_anchor, *, infer=None):
    """Run all state updates with optional joint H3 prediction and correction."""
    s = runner.scheduler
    if (
        s.start_step_index
        or s.draft_steps is not None
        or s.step_update != "reference_blend"
    ):
        raise ValueError("FaceSwap requires the complete H3 reference_blend schedule")
    layout = s.layout
    nv, na = layout.num_condition_video_rows, layout.num_condition_audio_rows
    groups = (
        layout.video_indices[:nv],
        layout.audio_indices[na:],
        layout.audio_indices[:na],
    )
    present = tuple(group.numel() > 0 for group in groups)
    plan = getattr(s, "_faceswap_schedule", None)
    if (
        not all(present)
        or plan is None
        or not plan.matches(s, image_anchor, audio_anchor)
    ):
        plan = _Schedule(s, image_anchor, audio_anchor, present)
    # Prompt and media lengths vary, so packed row locations must stay local.
    slots = torch.zeros(
        layout.sequence_length, device=s.video_latents.device, dtype=torch.long
    )
    for slot, group in enumerate(groups, start=1):
        slots.index_fill_(0, group, slot)
    patterns = {k: v.index_select(0, slots) for k, v in plan.maps.items()}
    options = getattr(runner, "execution", {})
    schedule = getattr(runner, "request_denoising", None) or Denoising.resolve(options)
    profile = schedule.denoise_profile
    check_predictions = options.get("fp8_projections") or options.get("sage_attention")
    evaluations = _evaluations(
        s,
        profile,
        getattr(runner, "request_num_frames", 0),
        faster_steps=schedule.faster_steps,
    )
    predict = len(evaluations) < s.infer_steps
    video = Target(s.video_latents, nv, plan.video, fast=predict)
    audio = Target(s.audio_latents, na, plan.audio, fast=predict)
    trace = getattr(runner, "trace", None)
    if hasattr(runner, "denoise_stats"):
        runner.denoise_stats.update(
            profile=profile,
            model_evaluations=len(evaluations),
            evaluation_indices=list(evaluations),
            scheduler_steps=len(plan.steps),
        )
    forward = runner.model.infer if infer is None else infer
    for i, (unique_cpu, unique, pattern) in enumerate(plan.steps):
        runner.check_stop()
        s.step_index = i
        s.unique_timesteps_cpu = unique_cpu
        s.unique_timesteps = unique
        s.timestep_indices = patterns[pattern]
        evaluate = i in evaluations
        if evaluate:
            forward(runner.inputs)
            if check_predictions:
                # Only the target suffix is consumed. Fail before a nonfinite
                # prediction can propagate to the VAE and yield a corrupt MP4.
                _check_predictions(s.video_noise_pred[nv:], s.audio_noise_pred[na:], i)
        video.step(s.video_noise_pred if evaluate else None, i)
        audio.step(s.audio_noise_pred if evaluate else None, i)
        if trace is not None:
            trace.record(i, video.rows, audio.rows)
        if runner.progress_callback:
            runner.progress_callback((i + 1) * 100 / s.infer_steps, 100)
    return s.video_latents, s.audio_latents
