# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for input branch ownership, caching and cancellation."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.condition_cache import ConditionCache
from runtime.faceswap.input_prefetch import InputPrefetch, guide_key
from runtime.faceswap.pipeline import FaceSwapEngine


class TestInputPrefetch(unittest.TestCase):
    def test_capacity_model_scope_and_stage_isolation(self):
        a, b = ConditionCache(2), ConditionCache(2)
        for size in (0, 33):
            with self.assertRaises(ValueError):
                ConditionCache(size)
        for k in "ab":
            a.put("vision", k, "v" + k)
        a.put("text", "a", "text")
        self.assertEqual(a.get("vision", "a"), "va")
        a.put("vision", "c", "vc")
        self.assertIsNone(a.get("vision", "b"))
        self.assertIsNone(b.get("vision", "a"))
        self.assertEqual(a.get("text", "a"), "text")
        a.clear()
        self.assertIsNone(a.get("text", "a"))

    def test_guide_key_uses_contents_and_geometry(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            a.write_bytes(b"video")
            b.write_bytes(b"video")
            key = guide_key(a, (320, 512), 22)[1]
            self.assertEqual(guide_key(b, (320, 512), 22)[1], key)
            self.assertNotEqual(guide_key(b, (512, 320), 22)[1], key)
            self.assertNotEqual(guide_key(b, (320, 512), 39)[1], key)
            b.write_bytes(b"other")
            self.assertNotEqual(guide_key(b, (320, 512), 22)[1], key)

    def test_cancel_between_prepare_and_infer_joins_branches(self):
        engine = object.__new__(FaceSwapEngine)
        ahead = Mock()
        engine.runner = SimpleNamespace(ahead=ahead)
        engine.prepare = Mock(return_value=object())
        engine.infer = Mock()
        with self.assertRaises(InterruptedError):
            engine.run_to_post(None, "cancel", Mock(side_effect=InterruptedError))
        ahead.close.assert_called_once_with()
        engine.infer.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_description_oom_retries_without_overlap_or_late_submission(self):
        import torch
        from PIL import Image

        engine = object.__new__(FaceSwapEngine)
        engine.reference = False
        engine.execution = {}
        engine._face = None
        engine.runner = SimpleNamespace(
            parallel_vae=Mock(stats={}), execution={}, vl_plan=None
        )
        ahead = engine.runner.ahead = InputPrefetch(engine.runner)
        self.addCleanup(ahead.close)
        padded = Image.new("RGB", (512, 320))
        engine._generate_description = Mock(
            side_effect=[torch.cuda.OutOfMemoryError(), "description"]
        )
        with patch.object(torch.cuda, "empty_cache"):
            self.assertEqual(engine._describe(padded, 42, frames=90), "description")
            self.assertEqual(engine._describe(padded, 42, frames=90), "description")
        self.assertIsNone(engine.runner.ahead)
        self.assertEqual(ahead.stats["description_fallback"], "cuda_oom")
        self.assertEqual(
            [c.args for c in engine._generate_description.call_args_list],
            [(padded, 42), (padded, 42)],
        )
        ahead._stream = Mock()
        ahead.on_guide(Path("guide.mp4"), (320, 512), 90)
        self.assertIsNone(ahead._guide)
        engine._generate_description.side_effect = torch.cuda.OutOfMemoryError()
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            engine._describe(padded, 43, frames=90)
        self.assertEqual(engine._generate_description.call_count, 3)

    def test_recovery_restores_original_preload_and_video_cache(self):
        engine = object.__new__(FaceSwapEngine)
        engine._preload_args = SimpleNamespace(adaln=True, precompute_head=None)
        engine.reference = False
        engine.execution = dict(cache_guide=True)
        engine.video_cache = None
        engine._preload = Mock()
        engine._recover_runner()
        engine._preload.assert_called_once_with(engine._preload_args)
        self.assertIsNotNone(engine.video_cache)
        engine._preload.side_effect = RuntimeError("reload failed")
        engine.close = Mock()
        with self.assertRaisesRegex(RuntimeError, "reload failed"):
            engine._recover_runner()
        engine.close.assert_called_once_with()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_partial_graph_setup_is_fatal_for_current_runner(self):
        media = Mock(stats={})
        media.prepare_encode.side_effect = RuntimeError("capture failed")
        runner = SimpleNamespace(
            parallel_vae=media, execution=dict(split_vae=True), vl_plan=None
        )
        ahead = runner.ahead = InputPrefetch(runner)
        self.addCleanup(ahead.close)
        with self.assertRaisesRegex(RuntimeError, "capture failed"):
            ahead.on_head(SimpleNamespace(height=576, width=1024), 90, False)
        self.assertTrue(ahead.setup_failed)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_ready_order_validation_and_no_stale_publication(self):
        import torch

        for video_first, warm, mismatch in (
            (True, False, False),
            (False, False, False),
            (True, True, False),
            (False, False, True),
        ):
            media = Mock(stats=dict(encode_tiles=3, decode_tiles=5, streamed_frames=33))
            runner = SimpleNamespace(
                parallel_vae=media,
                execution=dict(adaptive_vae=True, split_vae=True, early_guide=True),
                execution_stats=dict(gpu_guide=True),
                silence={90: None},
                vl_plan=None,
            )
            ahead = runner.ahead = InputPrefetch(runner)
            self.addCleanup(ahead.close)
            guide = (Path("guide.mp4"), (576, 1024), 90)
            ahead._encode = Mock(return_value=("actual", 42))
            with (
                patch.object(torch.cuda, "current_stream"),
                patch.object(torch.cuda, "Stream"),
            ):
                if video_first:
                    ahead.on_guide(*guide)
                ahead.on_head(SimpleNamespace(height=576, width=1024), 85, warm)
                if not video_first:
                    ahead.on_guide(*guide)
                ahead.attach()
                self.assertEqual(
                    ahead.take_guide("other" if mismatch else "actual"),
                    None if warm or mismatch else 42,
                )
                self.assertIsNone(ahead.take_guide("actual"))
            self.assertEqual(ahead._encode.call_count, int(not warm))
            self.assertEqual(media.stats, dict(encode_tiles=0, decode_tiles=0))
            media.select_width.assert_called_once_with(90, (576, 1024))
            media.prepare_encode.assert_called_once()
            ahead.close()
            self.assertIsNone(runner.ahead)

    @unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires image")
    def test_nonconsecutive_condition_hits_and_copy_ownership(self):
        import torch
        from PIL import Image

        with patch("lightx2v_platform.check_ai_device"):
            from runtime.faceswap.runner import FaceSwapRunner, MiniMaxH3Runner
        r = object.__new__(FaceSwapRunner)
        r.input_cache = ConditionCache(2)
        r.conditions = r.cached_key = None
        r.reference = False
        r.execution = {"cache_guide": True}
        r.reference_latent = r.guide_latent = None
        r.request_num_frames = 22
        r.silence = {22: torch.ones(2, 32, 37)}
        r.input_info = SimpleNamespace(guide_audio="silence", prompt="prompt")
        r.video_vae = Mock()
        with patch.object(MiniMaxH3Runner, "run_text_encoder") as encode:
            for k, hit in ((1, False), (2, False), (1, True), (3, False), (2, False)):
                image = Image.new("RGB", (32, 64), (k, 0, 0))
                ref = SimpleNamespace(kind="image", image=image, has_audio=False)
                encode.return_value = {"prompt_embeds": torch.tensor([k])}
                r.video_vae.encode_condition.return_value = torch.full(
                    (1, 24, 1, 4, 6), float(k)
                )
                text = r.run_text_encoder(r.input_info, references=[ref])[
                    "prompt_embeds"
                ]
                lat = r._encode_references([ref])[0][0]
                if hit:
                    r._select_latent("guide_latent", k)
                else:
                    r._remember_latent("guide_latent", k, lat)
                self.assertEqual(text.item(), k)
                self.assertTrue((lat == k).all())
                self.assertEqual((r.reference_vae_hit, r.conditioner_hit), (hit, hit))
                lat.zero_()
                text.zero_()
                self.assertTrue((r.guide_latent[1] == k).all())
            self.assertEqual(encode.call_count, 4)
            r.input_info.prompt = "changed"
            r.run_text_encoder(r.input_info, references=[ref])
            self.assertFalse(r.conditioner_hit)
