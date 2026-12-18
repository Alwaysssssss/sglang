# SPDX-License-Identifier: Apache-2.0
"""Compare every SGLang step to the faceswap scheduler without loading the DiT."""

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(
    importlib.util.find_spec("lightx2v") and importlib.util.find_spec("torch"),
    "requires the faceswap runtime on PYTHONPATH",
)
class TestH3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        cls.enter_path = patch.object(
            sys, "path", [str(root / "python/sglang/multimodal_gen"), *sys.path]
        )
        cls.enter_path.start()
        cls.addClassCleanup(cls.enter_path.stop)

    def test_description_cache(self):
        import torch  # noqa: F401 - import before temporarily patching sys.modules
        from runtime.faceswap.pipeline import FaceSwapEngine

        calls = []

        def make_describer(path, device):
            def describe(image, seed):
                calls.append((image.tobytes(), seed))
                return str(len(calls))

            return describe

        engine = object.__new__(FaceSwapEngine)
        engine.reference = False
        engine.execution = {}
        engine.describer = None
        engine._face = None
        engine.qwen = "test"
        image = SimpleNamespace(mode="RGB", size=(1, 1), tobytes=lambda: b"abc")
        prep = SimpleNamespace(FaceDescriber=make_describer)
        with patch.dict(sys.modules, batch_headswap_prepare=prep):
            self.assertEqual(engine._describe(image, 42), "1")
            self.assertEqual(engine._describe(image, 42), "1")
            self.assertTrue(engine._face_hit)
            self.assertEqual(engine._describe(image, 43), "2")
            image.tobytes = lambda: b"abd"
            self.assertEqual(engine._describe(image, 43), "3")
            engine.reference = True
            self.assertEqual(engine._describe(image, 43), "4")
            self.assertFalse(engine._face_hit)
            engine.reference = False
            engine.execution["no_cache"] = True
            engine._face = None
            self.assertEqual(engine._describe(image, 43), "5")
            self.assertEqual(engine._describe(image, 43), "6")
            self.assertIsNone(engine._face)

    def test_nonfinite_experimental_predictions(self):
        import torch
        from runtime.faceswap.sampling import _check_predictions

        rows = torch.randn(5, 32)
        _check_predictions(rows, rows, 0)
        for v, a in ((rows, rows * float("nan")), (rows * float("inf"), rows)):
            with self.assertRaisesRegex(FloatingPointError, "step 6"):
                _check_predictions(v, a, 5)

    def test_schedules(self):
        from runtime.faceswap import sampling

        scheduler = SimpleNamespace(infer_steps=29, video_shift=12, audio_shift=3)
        for frames in range(22, 363, 17):
            with self.subTest(frames=frames):
                self.assertEqual(
                    sampling._evaluations(scheduler, "exact", frames), range(29)
                )
                steps = sampling._evaluations(scheduler, "fast", frames)
                self.assertEqual(len(steps), 15)
                self.assertEqual(len(set(range(29)) - set(steps)), 14)
                auto = sampling._evaluations(scheduler, "faster", frames)
                self.assertEqual(len(auto), 7 if frames in (22, 39) else 9)
                for budget in (7, 9):
                    fixed = sampling._evaluations(
                        scheduler, "faster", frames, faster_steps=budget
                    )
                    self.assertEqual(len(fixed), budget)
                    if len(auto) == budget:
                        self.assertEqual(auto, fixed)
        with self.assertRaises(ValueError):
            sampling._evaluations(scheduler, "full", 22)
        for frames in (5, 38, 40, 361, 379):
            for profile in ("fast", "faster"):
                with self.assertRaises(ValueError):
                    sampling._evaluations(scheduler, profile, frames)
        for profile, steps in (("fast", 7), ("exact", 9), ("faster", 8)):
            with self.assertRaises(ValueError):
                sampling._evaluations(scheduler, profile, 362, faster_steps=steps)

    def test_layout_and_updates(self):
        import torch
        from runtime.faceswap import sampling

        with patch.dict(os.environ, SKIP_PLATFORM_CHECK="1"):
            import lightx2v.models.schedulers.minimax_h3.scheduler as original
            from lightx2v.models.networks.minimax_h3 import packing, packing_ref2av

        device = "cuda" if torch.cuda.is_available() else "cpu"
        with patch.object(original, "AI_DEVICE", device):
            actual = original.MiniMaxH3Scheduler({"infer_steps": 29})
            sampling.prepare_schedule(
                actual, packing.KEYFRAME_NOISE_AUG, packing.CONDITION_AUDIO_TIMESTEP
            )
            # Same scheduler, different packed layout for each request. No
            # additional sort, CPU grid reads or host-to-device time copies.
            with patch.object(sampling, "_Schedule", side_effect=AssertionError):
                for frames in range(22, 363, 17):
                    with self.subTest(frames=frames, device=device):
                        self.check_frames(
                            frames, actual, original, packing, packing_ref2av
                        )
                        actual.clear()

    def test_dynamic_schedule(self):
        import torch
        from runtime.faceswap import sampling

        with patch.dict(os.environ, SKIP_PLATFORM_CHECK="1"):
            import lightx2v.models.schedulers.minimax_h3.scheduler as original
            from lightx2v.models.networks.minimax_h3 import packing, packing_ref2av

        device = "cuda" if torch.cuda.is_available() else "cpu"
        with patch.object(original, "AI_DEVICE", device):
            actual = original.MiniMaxH3Scheduler({"infer_steps": 29})
            args = (22, actual, original, packing, packing_ref2av)
            self.check_frames(*args)  # No startup precompute.
            sampling.prepare_schedule(
                actual, packing.KEYFRAME_NOISE_AUG, packing.CONDITION_AUDIO_TIMESTEP
            )
            self.check_frames(*args, with_guide=False)
            # Simulate a caller changing the time grid after warmup. Cached
            # coefficients must no longer be used, even for in-place edits.
            actual.video_timesteps[2] = 0.02
            self.check_frames(*args)

    def test_reused_predictions_are_never_scratch(self):
        import torch
        from runtime.faceswap import sampling

        with patch.dict(os.environ, SKIP_PLATFORM_CHECK="1"):
            import lightx2v.models.schedulers.minimax_h3.scheduler as original
            from lightx2v.models.networks.minimax_h3 import packing, packing_ref2av

        device = "cuda" if torch.cuda.is_available() else "cpu"
        with patch.object(original, "AI_DEVICE", device):
            scheduler = original.MiniMaxH3Scheduler({"infer_steps": 29})
            for frames in range(22, 363, 17):
                for profile, steps in (
                    ("fast", None),
                    ("faster", None),
                    ("faster", 7),
                    ("faster", 9),
                ):
                    with self.subTest(frames=frames, profile=profile, steps=steps):
                        self.check_frames(
                            frames,
                            scheduler,
                            original,
                            packing,
                            packing_ref2av,
                            profile=profile,
                            faster_steps=steps,
                        )
                        scheduler.clear()
            scheduler.video_shift = 10
            for profile in ("fast", "faster"):
                with self.assertRaises(ValueError):
                    sampling._evaluations(scheduler, profile, 22)

    def check_frames(
        self,
        frames,
        actual,
        original,
        packing,
        packing_ref2av,
        *,
        with_guide=True,
        profile="exact",
        faster_steps=None,
    ):
        import torch
        from runtime.faceswap.sampling import denoise

        nv = packing.video_latent_num_frames(frames)
        na = packing.audio_latent_num_frames(frames)
        # Use a small spatial grid and real guide/reference packing.
        dims = {"latent_height": 4, "latent_width": 6}
        inputs = {
            "seed": 42,
            "num_frames": frames,
            "height": 64,
            "width": 96,
            "text_token_tags": torch.tensor([1, 0, 1]),
            "condition_video_latents": [
                torch.ones(1, 24, nv, 4, 6),
                torch.ones(1, 24, 1, 4, 6),
            ],
            "condition_audio_latents": [torch.zeros(2, 32, na)],
            "references": [packing_ref2av.MiniMaxH3PreparedReference("image", **dims)],
            "guides": [
                packing_ref2av.MiniMaxH3PreparedGuide(
                    num_latent_frames=nv, num_audio_latents=na, **dims
                )
            ],
        }
        if not with_guide:
            for key in (
                "condition_video_latents",
                "condition_audio_latents",
                "references",
                "guides",
            ):
                del inputs[key]
        expected = original.MiniMaxH3Scheduler({"infer_steps": 29})
        expected.video_timesteps.copy_(actual.video_timesteps)
        for s in (expected, actual):
            s.prepare(**inputs)

        def check_state():
            for field in ("video_latents", "audio_latents"):
                self.assertTrue(
                    torch.equal(getattr(actual, field), getattr(expected, field)),
                    f"{field} at step {actual.step_index}",
                )

        calls = []

        execution = {"denoise_profile": profile}
        if faster_steps is not None:
            execution["faster_steps"] = faster_steps
        if profile == "faster":
            budget = faster_steps or (7 if frames <= 39 else 9)
            evaluations = {
                7: (0, 1, 8, 15, 21, 26, 28),
                9: (0, 1, 6, 11, 16, 21, 24, 26, 28),
            }[budget]
        elif profile == "fast":
            evaluations = (0, 1, 3, 5, 8, 11, 14, 17, 20, 22, 24, 25, 26, 27, 28)
        else:
            evaluations = range(29)
        raw = {}
        predicted = {}

        def reference_velocity(j, modality, sigmas):
            # Deliberately retain the entire prediction history here, unlike
            # the two-endpoint implementation used in the worker.
            current = raw[calls[-1]][modality]
            if profile == "exact":
                return current
            i = calls[-1]
            if i == 0:
                return current
            prev = calls[-2]
            g = sigmas.tolist()
            last = raw[prev][modality]
            if j != i:
                weight = 0.35 * (g[j] - g[i]) / (g[i] - g[prev])
                value = current + weight * (current - last)
                predicted[j, modality] = value
                return value
            result = current
            for k in range(prev + 1, i):
                w = (g[k] - g[prev]) / (g[i] - g[prev])
                scale = (g[k + 1] - g[k]) / (g[i + 1] - g[i])
                interpolated = last + w * (current - last)
                result = result + scale * (interpolated - predicted[k, modality])
            return result

        def forward(_):
            i = actual.step_index
            calls.append(i)
            expected.step_pre(i)
            check_state()
            for field in (
                "unique_timesteps_cpu",
                "unique_timesteps",
                "timestep_indices",
            ):
                self.assertTrue(
                    torch.equal(getattr(actual, field), getattr(expected, field)),
                    f"{field} at step {i}",
                )
            # Feed identical nontrivial velocities to both updates.
            for s in (actual, expected):
                s.video_noise_pred = s.video_latents * 0.193 - 0.2
                s.audio_noise_pred = s.audio_latents * -0.137 + 0.1
            raw[i] = expected.video_noise_pred, expected.audio_noise_pred
            end = next((j for j in evaluations if j > i), 29)
            for j in range(i, end):
                if j != i:
                    expected.step_pre(j)
                expected.video_noise_pred = reference_velocity(
                    j, 0, expected.video_sigmas
                )
                expected.audio_noise_pred = reference_velocity(
                    j, 1, expected.audio_sigmas
                )
                expected.step_post()

        progress = []
        runner = SimpleNamespace(
            request_num_frames=frames,
            execution=execution,
            denoise_stats={},
            scheduler=actual,
            model=SimpleNamespace(infer=forward),
            inputs={},
            check_stop=lambda: None,
            progress_callback=lambda p, total: progress.append(p),
        )
        denoise(
            runner,
            packing.KEYFRAME_NOISE_AUG,
            packing.CONDITION_AUDIO_TIMESTEP,
        )
        check_state()
        self.assertEqual(calls, list(evaluations))
        self.assertEqual(runner.denoise_stats["profile"], profile)
        self.assertEqual(runner.denoise_stats["evaluation_indices"], calls)
        self.assertEqual(runner.denoise_stats["model_evaluations"], len(calls))
        self.assertEqual(runner.denoise_stats["scheduler_steps"], 29)
        self.assertEqual(len(progress), 29)
        self.assertEqual(progress[-1], 100)


if __name__ == "__main__":
    unittest.main()
