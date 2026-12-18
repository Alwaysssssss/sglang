# SPDX-License-Identifier: Apache-2.0
"""Exercise the release image's H3 operators, event slots and resident blocks."""

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.contiguous import install_contiguous


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class ContiguousH3Test(unittest.TestCase):
    def setUp(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from lightx2v.common import ops  # noqa: F401
        from lightx2v.common.offload.event_manager import (
            EventSlotWeightAsyncStreamManager,
        )
        from lightx2v.models.networks.minimax_h3.weights.transformer_weights import (
            MiniMaxH3TransformerWeights,
        )

        config = {
            "model_cls": "minimax_h3",
            "model_variant": "ref2av",
            "num_layers": 5,
            "cpu_offload": True,
            "offload_granularity": "block",
            "lora_configs": [{"path": "already_merged.safetensors"}],
            "use_adaln_cache": True,
            "attn_type": "flash_attn2",
        }
        weights = MiniMaxH3TransformerWeights(config)
        params = {}
        for block in weights.blocks:
            for _, leaf in block.named_weight_leaves():
                for name, _, transpose in getattr(leaf, "base_attrs", ()):
                    shape = (11, 17) if transpose else (11,)
                    # Distinct values across layers and matrix axes expose stale
                    # slot reads and changes to the native transposed views.
                    params[name] = (
                        torch.arange(math.prod(shape))
                        .view(shape)
                        .add(len(params))
                        .bfloat16()
                    )
        weights.load(params)
        self.blocks = weights.blocks
        self.manager = EventSlotWeightAsyncStreamManager("block")
        self.manager.init_cuda_buffer(weights.offload_block_cuda_buffers)
        self.model = SimpleNamespace(
            config=config,
            transformer_weights=weights,
            transformer_infer=SimpleNamespace(offload_manager=self.manager),
        )

    def test_native_streaming_and_resident_slots(self):
        import torch
        from lightx2v.common.offload.resident import ResidentBlocks

        expected = []
        for block in self.blocks:
            expected.append(
                {
                    (path, attr): getattr(leaf, f"pin_{attr}").clone()
                    for path, leaf in block.named_weight_leaves()
                    for _, attr, _ in getattr(leaf, "base_attrs", ())
                }
            )
        stats = install_contiguous(self.model)
        self.assertTrue(stats["enabled"])
        self.assertEqual(stats["blocks"], len(self.blocks))
        self.assertEqual(stats["tensors_per_block"], len(expected[0]))
        self.assertTrue(self.model.config["lora_configs"])
        snapshots = []

        def capture(index, block, state):
            for path, leaf in block.named_weight_leaves():
                for _, attr, _ in getattr(leaf, "base_attrs", ()):
                    source = getattr(leaf, attr)
                    reference = expected[index][path, attr]
                    self.assertEqual(source.stride(), reference.stride())
                    snapshots.append((source.clone(), reference))
            return state

        for n in (0, 2, 0):
            resident = ResidentBlocks(n)
            resident.prepare(self.blocks)
            try:
                self.manager.run_blocks(self.blocks, resident.indices, None, capture)
            finally:
                resident.release()
        self.assertEqual(len(snapshots), 3 * sum(map(len, expected)))
        for actual, reference in snapshots:
            self.assertTrue(
                torch.equal(actual.cpu().view(torch.int16), reference.view(torch.int16))
            )

    def test_standard_manager_reuses_both_slots(self):
        import torch
        from lightx2v.common.offload.manager import WeightAsyncStreamManager

        manager = WeightAsyncStreamManager("block")
        self.model.transformer_infer.offload_manager = manager
        manager.init_cuda_buffer(
            self.model.transformer_weights.offload_block_cuda_buffers
        )
        expected = [b.attn.to_q.pin_weight.clone() for b in self.blocks]
        install_contiguous(self.model)
        manager.init_first_buffer(self.blocks)
        for i, reference in enumerate(expected):
            manager.prefetch_weights((i + 1) % len(self.blocks), self.blocks)
            self.assertTrue(
                torch.equal(manager.cuda_buffers[0].attn.to_q.weight.cpu(), reference)
            )
            manager.swap_blocks()

    def test_no_dynamic_or_unmerged_lora(self):
        self.model.config["lora_dynamic_apply"] = True
        with self.assertRaisesRegex(ValueError, "static"):
            install_contiguous(self.model)
        self.model.config["lora_dynamic_apply"] = False
        self.blocks[0].attn.to_q.has_lora_branch = True
        with self.assertRaisesRegex(ValueError, "Unmerged"):
            install_contiguous(self.model)
        self.assertIsNone(self.manager.contiguous_transfer)
        self.assertFalse(hasattr(self.blocks[0], "block_buffer"))
