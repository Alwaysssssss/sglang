# SPDX-License-Identifier: Apache-2.0
"""CPU checks for request-scoped H3 VL staging and native slot reuse."""

import importlib.util
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TestParallelVL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("lightx2v_platform.check_ai_device"):
            from runtime.faceswap import vl_overlap

        cls.vl = vl_overlap

    def test_bounded_placement(self):
        place = self.vl._placements
        budgets = {1: 1, 2: 4, 3: 7}
        self.assertEqual(list(place(budgets, 3, 0)), [])
        self.assertEqual(list(place(budgets, 3, 2)), [(0, 3), (1, 2)])
        self.assertEqual(list(place(budgets, 3, 10)), [(0, 3), (1, 2), (2, 3)])
        self.assertEqual(list(place({1: -10, 2: 0}, 1, 2)), [])

    def test_visual_cache_is_local_and_does_not_require_spare_vram(self):
        import torch
        from PIL import Image
        from runtime.faceswap.condition_cache import ConditionCache

        runner = SimpleNamespace(execution={}, input_cache=ConditionCache(2))
        encoder = SimpleNamespace(vision_encoder=Mock(parameters=lambda: []))
        image = Image.new("RGB", (2, 4), "blue")
        other = image.transpose(Image.Transpose.ROTATE_90)
        value = (torch.ones(1), torch.ones(1), torch.ones(1), [torch.ones(1)])

        def stage(padded, free=0):
            plan = self.vl.VLPlan(encoder)
            self.vl._stage_vision(runner, plan, padded, 1, free)
            return plan

        with (
            patch.object(torch.cuda, "device", nullcontext),
            patch.object(torch.cuda, "stream", nullcontext),
            patch.object(self.vl, "_stream"),
            patch.object(self.vl, "_vision", return_value=value) as vision,
        ):
            first = stage(image, free=8 << 30)
            self.assertFalse(first.stats["vision_cache_hit"])
            first.clear()
            reused = stage(image.copy())
            self.assertTrue(reused.stats["vision_cache_hit"])
            self.assertIs(reused.vision, value)
            self.assertIsNone(stage(other).vision)
            runner.execution["no_cache"] = True
            self.assertIsNone(stage(image).vision)
            runner.execution.clear()
            runner.input_cache = ConditionCache(2)
            self.assertIsNone(stage(image).vision)
            vision.assert_called_once()

    def test_peer_slots_do_not_touch_native_events(self):
        native = Mock(cuda_buffers=[object(), object()])
        native.prefetch_to_slot.side_effect = lambda s, *_: native.cuda_buffers[s]
        layers = {0: object(), 1: object(), 2: object()}
        manager = self.vl.PeerSlots(native, layers)
        manager.reset_slots()
        for index in range(7):
            slot = index % 2
            manager.prefetch_to_slot(slot, index, None)
            manager.wait_ready(slot, None)
            self.assertIs(
                manager.cuda_buffers[slot], layers.get(index, native.cuda_buffers[slot])
            )
            manager.record_free(slot, None)
        for event in (native.prefetch_to_slot, native.wait_ready, native.record_free):
            self.assertEqual([c.args[0] for c in event.call_args_list], [1, 0, 1, 0])

    def test_oom_staging_language_layers_keeps_completed_vision(self):
        import torch

        layer = Mock()
        layer.state_dict.return_value = {"q": torch.ones(1)}
        encoder = SimpleNamespace(
            block_offload=True,
            tensor_parallel=False,
            release_block_offload_buffers=False,
            config={},
            processor=object(),
            vision_encoder=Mock(training=False, parameters=lambda: []),
            text_encoder=SimpleNamespace(
                num_layers=2, layers=[layer], offload_manager=object()
            ),
        )
        runner = SimpleNamespace(
            reference=False,
            execution={"prefetch_vl": True, "dit_sp": 2},
            text_encoders=[encoder],
        )
        value = object()
        with (
            patch.object(torch.cuda, "mem_get_info", return_value=(8 << 30, 8 << 30)),
            patch.object(torch.cuda, "device", nullcontext),
            patch.object(torch.cuda, "stream", nullcontext),
            patch.object(self.vl, "_stream"),
            patch.object(self.vl, "_vision", return_value=value),
            patch.object(
                self.vl,
                "PeerLayer",
                side_effect=[Mock(nbytes=4), torch.cuda.OutOfMemoryError()],
            ),
        ):
            plan = self.vl.prefetch(runner, object())
        self.assertIs(plan.vision, value)
        self.assertFalse(plan.layers)
        self.assertEqual(plan.stats["layer_fallback"], "cuda_oom")
        self.assertEqual(plan.stats["layers_by_device"], [0, 0])

    def test_placeholder_mask_and_mismatch_fallback(self):
        import torch

        pixels = torch.ones(4, 8)
        grid = torch.tensor([[1, 2, 2]])
        features = torch.arange(8).view(1, 8)
        deepstack = [features + i for i in range(3)]
        encoder = SimpleNamespace(
            tokenizer=SimpleNamespace(
                convert_tokens_to_ids={"<|image_pad|>": 5, "<|video_pad|>": 6}.get
            ),
            _encode_vision=Mock(return_value="native"),
            text_encoder=SimpleNamespace(offload_manager=None),
        )
        plan = self.vl.VLPlan(encoder, (pixels, grid, features, deepstack))
        runner = SimpleNamespace(vl_plan=plan, text_encoders=[encoder])
        ids = torch.tensor([2, 5, 8])
        native = encoder._encode_vision
        with self.vl.activate(runner):
            use = encoder._encode_vision
            mask, output, layers = use(ids, pixels.clone(), grid, None, None)
            self.assertEqual(mask.tolist(), [False, True, False])
            self.assertIs(output, features)
            self.assertIs(layers, deepstack)
            self.assertTrue(plan.stats["vision_hit"])
            for args in (
                (ids, pixels + 1, grid, None, None),
                (ids, pixels, grid + 1, None, None),
                (ids + 1, pixels, grid, None, None),
                (ids, pixels, grid, pixels, grid),
            ):
                self.assertEqual(use(*args), "native")
                self.assertFalse(plan.stats["vision_hit"])
        self.assertIs(encoder._encode_vision, native)
        self.assertEqual(native.call_count, 4)

    def test_restore_and_release_on_oom(self):
        import torch

        manager = Mock(cuda_buffers=[object(), object()])
        backbone = SimpleNamespace(offload_manager=manager)
        encoder = SimpleNamespace(text_encoder=backbone, _encode_vision=Mock())
        native = encoder._encode_vision
        plan = self.vl.VLPlan(encoder, (1, 2, 3, 4), {0: object()})
        runner = SimpleNamespace(vl_plan=plan, text_encoders=[encoder])
        with self.assertRaises(torch.cuda.OutOfMemoryError), self.vl.activate(runner):
            self.assertIsNot(encoder._encode_vision, native)
            self.assertIsNot(backbone.offload_manager, manager)
            raise torch.cuda.OutOfMemoryError("fake peer OOM")
        self.assertIs(encoder._encode_vision, native)
        self.assertIs(backbone.offload_manager, manager)
        self.assertFalse(plan.layers)
        self.assertIsNone(plan.vision)
        self.vl.discard(runner)
        self.vl.discard(runner)
        self.assertIsNone(runner.vl_plan)
