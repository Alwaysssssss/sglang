# SPDX-License-Identifier: Apache-2.0
"""Check alternating portraits with the single-GPU H3 condition tables."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.condition_cache import ConditionCache


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class TestConditionCache(unittest.TestCase):
    def test_combined_budget_recency_and_oversized_snapshot(self):
        import torch

        def entry(n):
            return {
                "prompt_embeds": torch.ones(n, dtype=torch.bfloat16),
                "faceswap_refined": torch.ones(n, dtype=torch.bfloat16),
            }

        with self.assertRaises(ValueError):
            ConditionCache(2, max_text_bytes=-1)
        cache = ConditionCache(3, max_text_bytes=24)
        for key in "abc":
            cache.remember_text(key, entry(2))
        cache.get("text", "a")
        cache.remember_text("d", entry(4))
        self.assertEqual(
            cache.text_stats(), {"entries": 2, "bytes": 24, "max_bytes": 24}
        )
        self.assertIsNone(cache.get("text", "b"))
        self.assertIsNone(cache.get("text", "c"))
        self.assertIsNotNone(cache.get("text", "a"))
        cache.remember_text("d", entry(1))
        self.assertEqual(cache.text_bytes, 12)
        cache.remember_text("d", entry(7))
        self.assertIsNone(cache.get("text", "d"))
        self.assertEqual(cache.text_bytes, 8)
        cache.clear()
        self.assertEqual(cache.text_bytes, 0)

    def test_description_hits_require_seed_and_padded_portrait(self):
        from PIL import Image
        from runtime.faceswap.pipeline import FaceSwapEngine

        engine = object.__new__(FaceSwapEngine)
        engine.reference = False
        engine.execution = {}
        engine._descriptions = ConditionCache(2)
        engine._generate_description = Mock(side_effect=["red", "blue", "new seed"])
        red = Image.new("RGB", (32, 64), "red")
        blue = Image.new("RGB", (32, 64), "blue")
        with patch("torch.cuda.empty_cache"):
            self.assertEqual(engine._describe(red, 42), "red")
            self.assertEqual(engine._describe(blue, 42), "blue")
            self.assertEqual(engine._describe(red.copy(), 42), "red")
            self.assertTrue(engine._face_hit)
            self.assertEqual(engine._describe(red, 43), "new seed")
            self.assertFalse(engine._face_hit)
            self.assertEqual(engine._describe(red, 42), "red")
            self.assertTrue(engine._face_hit)
        self.assertEqual(engine._generate_description.call_count, 3)


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TestMultiPortrait(unittest.TestCase):
    def setUp(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from PIL import Image
        from runtime.faceswap.conditions import ConditionTables
        from runtime.faceswap.runner import FaceSwapRunner, MiniMaxH3Runner

        r = self.runner = object.__new__(FaceSwapRunner)
        r._guide_stream = r._guide_pool = None
        self.addCleanup(r.close)
        r.execution = {
            "reuse_conditions": True,
            "overlap_encoders": True,
            "pipeline_cache_entries": 2,
        }
        r.reference = False
        r.input_cache = ConditionCache(2)
        r.conditions = ConditionTables(r.execution)
        r.cached_key = None
        r.loaded_transformer_partition = "transformer_ref"
        r._resolve_request_geometry = Mock()
        r.clear_warmup_state = Mock()
        r.maybe_empty_cache = Mock()
        r._prepare_references = lambda: [
            NS(kind="image", image=r.input_info.image_path)
        ]
        r._prepare_guides = Mock(return_value=["guide"])
        r._encode_guides = Mock(return_value=(["guide"], ["silence"]))
        r._encode_references = Mock(return_value=(["ref"], []))
        r.model = NS(
            pre_weight=NS(context_embedder=NS(apply=lambda x: x)),
            pre_infer=NS(_refine_text=Mock(side_effect=lambda w, x: x * 3)),
        )
        self.red = Image.new("RGB", (64, 32), "red")
        self.blue = Image.new("RGB", (64, 32), "blue")
        self.transpose = Image.new("RGB", (32, 64), "red")

        def encode(info, *_):
            return {
                "prompt_embeds": torch.tensor(
                    [info.token], dtype=torch.bfloat16, device="cuda"
                ),
                "text_token_tags": torch.tensor([info.token, 1], device="cpu"),
            }

        encoder = patch.object(MiniMaxH3Runner, "run_text_encoder", side_effect=encode)
        self.encode = encoder.start()
        self.addCleanup(encoder.stop)

    def request(self, image, prompt, token, hit):
        r = self.runner
        r.input_info = NS(
            task="ref2av",
            image_path=image,
            prompt=prompt,
            token=token,
            guide_audio="silence",
            guide_video_path="guide.mp4",
        )
        output = r._run_input_encoder_local_h3()["text_encoder_output"]
        self.assertEqual(r.conditioner_hit, hit)
        self.assertEqual(r.encoder_stats["enabled"], not hit)
        self.assertEqual(output["prompt_embeds"].item(), token)
        self.assertEqual(output["text_token_tags"].tolist(), [token, 1])
        self.assertEqual(output["faceswap_refined"].item(), 3 * token)
        self.assertIs(output["faceswap_refined"], r.conditions.refined)
        self.assertTrue(r.conditions.refined.is_cuda)
        self.assertFalse(output["text_token_tags"].is_cuda)
        entry = r.input_cache.get("text", r.cached_key)
        self.assertTrue(all(t.device.type == "cpu" for t, _ in entry.values()))
        # No request may mutate a later hit's text, tags or refinement.
        for t in output.values():
            t.zero_()

    def test_alternation_replacement_and_cpu_snapshot_ownership(self):
        self.request(self.red, "p", 1, False)
        self.request(self.blue, "p", 2, False)
        self.request(self.red.copy(), "p", 1, True)
        self.request(self.red, "q", 3, False)
        self.request(self.red, "p", 1, True)
        self.request(self.blue, "p", 2, False)  # evicted by q
        self.request(self.transpose, "p", 4, False)
        self.assertEqual(self.encode.call_count, 5)
        self.assertEqual(self.runner.model.pre_infer._refine_text.call_count, 5)
        self.assertEqual(self.runner.input_cache.text_stats()["entries"], 2)

    def test_precomputed_prompt_and_warm_layout_survive_switch(self):
        r = self.runner
        r.execution["precompute_frames"] = 22
        r.execution_stats = {}
        r.prepare_request = lambda kwargs: NS(**kwargs, token=4)
        r.conditions.warm = Mock(return_value={"frames": 22})
        with patch("lightx2v.utils.utils.seed_all"):
            r.precompute_head(self.red, "warm", 42)
        r.conditions.warm.assert_called_once()
        self.assertEqual(r.conditions.refined.item(), 12)
        self.request(self.blue, "p", 2, False)
        self.request(self.red, "warm", 4, True)
        self.assertEqual(self.encode.call_count, 2)

    def test_missing_refinement_rebuilds_and_oom_discards_snapshots(self):
        import torch
        from runtime.faceswap.runner import MiniMaxH3Runner

        self.request(self.red, "p", 1, False)
        r = self.runner
        r.input_cache.remember_text(r.cached_key, {"prompt_embeds": torch.zeros(1)})
        self.request(self.red, "p", 1, False)
        r._prepare_guides.side_effect = torch.cuda.OutOfMemoryError()
        with patch.object(
            MiniMaxH3Runner, "_run_input_encoder_local_h3", return_value="retry"
        ):
            self.assertEqual(r._run_input_encoder_local_h3(), "retry")
        self.assertIsNone(r.cached_key)
        self.assertIsNone(r.conditions.refined)
        self.assertEqual(r.input_cache.text_bytes, 0)
