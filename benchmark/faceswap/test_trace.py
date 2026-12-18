# SPDX-License-Identifier: Apache-2.0
"""Check exact trace capture, step ordering and failure reporting."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from .compare_trace import compare
else:
    from compare_trace import compare

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.trace import LatentTrace


class TestTrace(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_reject_missing_or_malformed_identical_inputs(self):
        path = self.root / "latents.json"
        self.assertFalse(compare(path, path)["passed"])
        for obj in [{"steps": []}, {"steps": [{"step": i} for i in range(1, 30)]}]:
            path.write_text(json.dumps(obj))
            self.assertFalse(compare(path, path)["passed"])
        with self.assertRaises(ValueError):
            LatentTrace().save(path)
        with self.assertRaises(ValueError):
            LatentTrace().record(1, None, None)

    def test_restore_observer_on_failure(self):
        def fail():
            raise RuntimeError("cancelled")

        scheduler = SimpleNamespace(step_post=fail)
        with (
            self.assertRaisesRegex(RuntimeError, "cancelled"),
            LatentTrace().observe_reference(scheduler),
        ):
            scheduler.step_post()
        self.assertIs(scheduler.step_post, fail)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_observe_targets_and_detect_signed_zero(self):
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"

        class Scheduler:
            layout = SimpleNamespace(
                num_condition_video_rows=1, num_condition_audio_rows=2
            )
            video_latents = torch.zeros(3, 2, device=device, dtype=torch.bfloat16)
            audio_latents = torch.zeros(4, 2, device=device)

            def step_post(self):
                self.video_latents[1:].add_(1)
                self.audio_latents[2:].add_(2)

        s = Scheduler()
        ref, candidate = LatentTrace(), LatentTrace()
        with ref.observe_reference(s):
            for i in range(29):
                s.step_index = i
                s.step_post()
                candidate.record(i, s.video_latents[1:], s.audio_latents[2:])
        self.assertNotIn("step_post", vars(s))
        ref.save(self.root / "latents.json")
        path = self.root / "candidate.json"
        candidate.save(path)
        self.assertTrue(compare(self.root, path)["passed"])

        zero = torch.zeros_like(s.video_latents)
        pos, neg = LatentTrace(), LatentTrace()
        for i in range(29):
            pos.record(i, zero, s.audio_latents)
            neg.record(i, -zero if i == 5 else zero, s.audio_latents)
        pos.save(self.root / "latents.json")
        neg.save(path)
        result = compare(self.root, path)
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_different_step"], 6)
        self.assertEqual(result["different_steps"], {"video": [6], "audio": []})


if __name__ == "__main__":
    unittest.main()
