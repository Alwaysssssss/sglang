# SPDX-License-Identifier: Apache-2.0
"""Test the CPU and CUDA storage used by the online H3 path."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires a CUDA device")

    def test_merge_writes_only_to_final_pinned_views(self):
        import torch
        from lightx2v.common.ops.utils import create_default_tensors
        from runtime.faceswap.loading import _pin_weights

        src = torch.arange(24, dtype=torch.bfloat16).view(4, 6)
        weights = _pin_weights({"proj": src, "bias": src[0].float()})
        weights["proj"].add_(2)
        attrs = [("proj", "weight", True), ("bias", "bias", False)]
        _, views = create_default_tensors(attrs, weights)
        self.assertEqual(weights.consumed_shared_keys, {"proj", "bias"})
        self.assertEqual(views["weight"].data_ptr(), weights["proj"].data_ptr())
        self.assertTrue(views["weight"].is_pinned())
        self.assertTrue(torch.equal(views["weight"], (src + 2).t()))
        self.assertEqual(views["bias"].dtype, torch.float32)
        self.assertEqual(src[0, 0].item(), 0)
        with self.assertRaises(ValueError):
            _pin_weights({"proj": src.cuda()})

    def test_ffn_single_storage_and_slot_rotation(self):
        import torch
        from lightx2v.common.modules.weight_module import WeightModule
        from runtime.faceswap.placement import FeedForwardOffload

        manager = FeedForwardOffload("block")
        slots = [WeightModule(), WeightModule()]
        manager.init_cuda_buffer(slots)
        seen = []
        for slot in slots:
            slot.add_module(
                "attn",
                SimpleNamespace(
                    load_state_dict=lambda state, i, adapter: seen.append(
                        (state["layer"], i)
                    )
                ),
            )
        blocks = []
        for i in range(5):
            block = WeightModule()
            block.state_dict = lambda i=i: {"layer": i}
            block.add_module("ff", WeightModule())
            for key in ("in_proj", "out_proj"):
                host = torch.full((4, 6), i, dtype=torch.bfloat16, pin_memory=True).t()
                block.ff.add_module(
                    key,
                    SimpleNamespace(
                        pin_weight=host, base_attrs=[(key, "weight", True)]
                    ),
                )
            blocks.append(block)
        host = blocks[0].ff.in_proj.pin_weight
        with patch.object(
            torch.Tensor, "cuda", side_effect=torch.cuda.OutOfMemoryError
        ):
            self.assertEqual(manager.place_ffn(blocks), 0)
        self.assertIs(host, blocks[0].ff.in_proj.pin_weight)
        self.assertNotIn("ff", slots[0]._modules)
        self.assertEqual(manager.place_ffn(blocks), 96)
        for i, block in enumerate(blocks):
            slot = slots[i % 2]
            manager.copy_block_to_buffer(slot, i, blocks)
            self.assertIs(slot.ff, block.ff)
            self.assertIs(slot._modules["ff"], block.ff)
            for p in (slot.ff.in_proj, slot.ff.out_proj):
                self.assertIsNone(p.pin_weight)
                self.assertTrue(p.weight.is_cuda)
                self.assertEqual(p.weight.stride(), (1, 6))
                self.assertTrue((p.weight == i).all())
        self.assertEqual(seen, [(i, i) for i in range(len(blocks))])

    def test_adaptive_ffn_releases_gpu_weights_across_requests_and_errors(self):
        import torch
        from lightx2v.common.modules.weight_module import WeightModule
        from lightx2v.common.offload.event_manager import (
            EventSlotWeightAsyncStreamManager,
        )
        from runtime.faceswap.placement import adaptive_ffn

        manager = EventSlotWeightAsyncStreamManager("block")
        slots = [WeightModule(), WeightModule()]
        buffers = [object(), object()]
        for slot, ff in zip(slots, buffers, strict=True):
            slot.add_module("ff", ff)
        manager.init_cuda_buffer(slots)
        host = torch.ones(4, 6, dtype=torch.bfloat16, pin_memory=True)
        block = WeightModule()
        block.add_module("ff", WeightModule())
        for name in ("in_proj", "out_proj"):
            block.ff.add_module(
                name,
                SimpleNamespace(
                    pin_weight=host, weight=None, base_attrs=[(name, "weight", True)]
                ),
            )
        tr = SimpleNamespace(offload_manager=manager)
        runner = SimpleNamespace(
            model=SimpleNamespace(
                transformer_infer=tr,
                transformer_weights=SimpleNamespace(blocks=[block]),
            ),
            denoise_stats={"rows": 10248, "streamed_bytes_per_step": 200},
        )
        with (
            patch.object(torch.cuda, "mem_get_info", return_value=(0, 0)),
            adaptive_ffn(runner),
        ):
            self.assertIs(tr.offload_manager, manager)
            self.assertEqual(
                runner.denoise_stats["adaptive_ffn"]["fallback"], "headroom"
            )
        with (
            patch.object(torch.Tensor, "cuda", side_effect=torch.cuda.OutOfMemoryError),
            adaptive_ffn(runner),
        ):
            self.assertEqual(
                runner.denoise_stats["adaptive_ffn"]["fallback"], "allocation"
            )
        with self.assertRaisesRegex(RuntimeError, "step error"), adaptive_ffn(runner):
            self.assertIsNot(tr.offload_manager, manager)
            self.assertEqual(runner.denoise_stats["streamed_bytes_per_step"], 104)
            self.assertTrue(block.ff.in_proj.weight.is_cuda)
            self.assertIs(slots[1].ff, block.ff)
            raise RuntimeError("step error")
        runner.denoise_stats = {"rows": 33739, "streamed_bytes_per_step": 200}
        with adaptive_ffn(runner):
            self.assertIs(tr.offload_manager, manager)
            self.assertEqual(runner.denoise_stats["adaptive_ffn"]["mode"], "stream")
            self.assertEqual([s._modules["ff"] for s in slots], buffers)
            self.assertIsNone(block.ff.in_proj.weight)
            self.assertIs(block.ff.out_proj.pin_weight, host)

    def test_adaln_bias_placement_is_atomic_and_slots_rotate(self):
        import torch
        from lightx2v.common.modules.weight_module import WeightModule
        from lightx2v.common.ops.mm.mm_weight import MMWeight
        from runtime.faceswap.placement import AdaLNOffload, SplitPrefetch

        manager = AdaLNOffload("block")
        slots = [WeightModule(), WeightModule()]
        manager.init_cuda_buffer(slots)
        for slot in slots:
            for name in ("norm1", "norm2", "attn", "ff"):
                slot.add_module(name, SimpleNamespace(load_state_dict=lambda *_: None))
        blocks = []
        for i in range(7):
            block = WeightModule()
            block.state_dict = dict
            prefix = f"transformer_blocks.{i}.adaln_proj.linear."
            layer = MMWeight(prefix + "weight", prefix + "bias")
            layer.pin_weight = torch.full(
                (64, 32), i, pin_memory=True, dtype=torch.bfloat16
            ).t()
            layer.pin_bias = torch.full(
                (64,), i + 1, pin_memory=True, dtype=torch.bfloat16
            )
            block.add_module("adaln", layer)
            blocks.append(block)
        first = blocks[0].adaln
        with patch.object(
            torch.Tensor,
            "cuda",
            side_effect=[first.pin_weight.cuda(), torch.cuda.OutOfMemoryError()],
        ):
            self.assertEqual(manager.place_adaln(blocks), 0)
        self.assertNotIn("adaln", slots[0]._modules)
        for b in blocks:
            self.assertTrue(b.adaln.pin_weight.is_pinned())
            self.assertTrue(b.adaln.pin_bias.is_pinned())
        self.assertEqual(manager.place_adaln(blocks), (32 + 1) * 64 * 2)
        for b in blocks:
            self.assertIsNone(b.adaln.pin_weight)
            self.assertIsNone(b.adaln.pin_bias)
            self.assertEqual(b.adaln.weight.stride(), (1, 32))
        x = torch.ones((1, 32), device="cuda", dtype=torch.bfloat16)

        def run(index, slot, outputs):
            self.assertIs(slot.adaln, blocks[index].adaln)
            outputs.append(slot.adaln.apply(x))
            if isinstance(active, SplitPrefetch):
                active.wait_attention(slot)
                active.wait_ffn(slot)
            return outputs

        for active in (manager, SplitPrefetch(manager, gpu_ffn=False, gpu_adaln=True)):
            for _ in range(2):
                outputs = active.run_blocks(blocks, (), [], run)
                actual = torch.cat(outputs).cpu()
                expected = (
                    (torch.arange(7) * 33 + 1).bfloat16().view(7, 1).expand_as(actual)
                )
                self.assertTrue(torch.equal(actual, expected))

    def test_no_room_restores_regular_event_manager(self):
        from runtime.faceswap import offload

        for key in ("gpu_adaln", "gpu_ffn"):
            with self.subTest(key=key):
                self._check_fallback(offload, key)

    def test_placement_stats_and_direct_configuration(self):
        from runtime.faceswap import offload

        tr = SimpleNamespace(offload_manager=SimpleNamespace(place_adaln=lambda _: 48))
        model = SimpleNamespace(
            transformer_weights=SimpleNamespace(blocks=[None] * 7), transformer_infer=tr
        )
        options = {"event_offload": True, "gpu_adaln": True, "no_cache": True}
        with patch.object(offload, "_event_manager", return_value=128):
            stats = offload.configure_execution(model, options)
        self.assertTrue(stats["gpu_adaln"])
        self.assertEqual(stats["gpu_adaln_bytes"], 48 * 7)
        self.assertEqual(stats["block_bytes"], 80)
        for conflict in (
            {"gpu_ffn": True},
            {"no_cache": False},
            {"resident_blocks": 1},
            {"event_offload": False},
            {"contiguous_blocks": True},
            {"fp8_projections": "all"},
        ):
            with self.subTest(conflict=conflict), self.assertRaises(ValueError):
                offload.configure_execution(model, {**options, **conflict})

    def _check_fallback(self, offload, key):
        stream_all = object()
        manager = SimpleNamespace(place_ffn=lambda _: 0, place_adaln=lambda _: 0)
        tr = SimpleNamespace(
            offload_manager=manager, create_offload_manager=lambda: stream_all
        )
        model = SimpleNamespace(
            transformer_weights=SimpleNamespace(blocks=[None, None]),
            transformer_infer=tr,
            _init_offload_manager=lambda: self.assertIs(tr.offload_manager, stream_all),
        )
        with (
            patch.object(offload, "_event_manager", return_value=128),
            self.assertLogs(offload.logger, "WARNING"),
        ):
            stats = offload.configure_execution(
                model, {"event_offload": True, key: True, "no_cache": True}
            )
        self.assertIs(tr.offload_manager, stream_all)
        self.assertFalse(stats[key])
        self.assertEqual(stats[f"{key}_bytes"], 0)
        self.assertEqual(stats["block_bytes"], 128)

    def test_host_slot_reuse_does_not_overwrite_inflight_dma(self):
        import torch
        from runtime.faceswap.conditioner import _StagedLayers

        layers = []
        for i in range(10):
            view = torch.full((256, 512), i, dtype=torch.bfloat16).t()
            state = {"proj": view, "constant": torch.tensor(i, device="cuda")}
            layers.append(SimpleNamespace(state_dict=lambda state=state: dict(state)))
        tr = SimpleNamespace(layers=layers, offload_cuda_buffers=[None, None])
        manager = _StagedLayers(tr)
        actual = []

        def load(state, i, adapter):
            self.assertTrue(state["proj"].is_pinned())
            self.assertIs(state["constant"], layers[i].state_dict()["constant"])
            actual.append(state["proj"].cuda(non_blocking=True))

        target = SimpleNamespace(load_state_dict=load)
        with torch.cuda.stream(manager.cuda_load_stream):
            for i in range(len(layers)):
                manager.copy_block_to_buffer(target, i, layers)
        manager.cuda_load_stream.synchronize()
        for i, view in enumerate(actual):
            self.assertTrue(torch.equal(view.cpu(), layers[i].state_dict()["proj"]))
        with (
            patch.object(
                layers[0], "state_dict", return_value={"proj": torch.zeros(4)}
            ),
            self.assertRaisesRegex(ValueError, "layout"),
        ):
            manager.copy_block_to_buffer(target, 0, layers)
