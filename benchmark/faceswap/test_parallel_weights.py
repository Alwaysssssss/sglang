# SPDX-License-Identifier: Apache-2.0
"""Check H3 TP weight layout and SP row ownership on CPU."""

import importlib.util
import sys
import unittest
import weakref
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import shape_budget
else:
    import shape_budget

if importlib.util.find_spec("torch"):
    import torch

    root = Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen"
    with patch.object(sys, "path", [str(root), *sys.path]):
        from runtime.faceswap import parallel_weights as weights
else:
    torch = None


def make_block():
    # Keep the 56 heads and checkpoint storage order, using smaller channels.
    rng = torch.Generator().manual_seed(73)

    def layer(*shape):
        raw = torch.randn(*reversed(shape), generator=rng).bfloat16()
        return SimpleNamespace(pin_weight=raw.t())

    return SimpleNamespace(
        attn=SimpleNamespace(
            to_q=layer(24, 224),
            to_k=layer(24, 224),
            to_v=layer(24, 224),
            to_out=layer(224, 24),
            norm_q=layer(4),
            norm_k=layer(4),
        ),
        ff=SimpleNamespace(in_proj=layer(24, 64), out_proj=layer(32, 24)),
        norm1=layer(24),
        norm2=layer(24),
    )


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TestNativeBuffers(unittest.TestCase):
    def setUp(self):
        with (
            patch.object(sys, "path", [str(root), *sys.path]),
            patch("lightx2v_platform.check_ai_device"),
        ):
            from lightx2v.common.modules.weight_module import (
                WeightModule,
                WeightModuleList,
            )
            from lightx2v.models.networks.minimax_h3.model import MiniMaxH3Model
            from runtime.faceswap.parallel import ParallelDiT

        # Exercise the image's actual release and teardown with tiny CPU slots.
        model = MiniMaxH3Model.__new__(MiniMaxH3Model)
        model.config = {}
        model.block_offload = True
        model.pre_weight = WeightModule()
        model.transformer_weights = w = WeightModule()
        slots = WeightModuleList([WeightModule(), WeightModule()])
        w.add_module("offload_block_cuda_buffers", slots)
        w.offload_group = SimpleNamespace(device_slots=slots)
        model.transformer_infer = SimpleNamespace(
            offload_manager=SimpleNamespace(
                need_init_first_buffer=True, cuda_buffers=list(slots)
            ),
            release_resident_blocks=lambda: None,
        )
        self.slots = [weakref.ref(s) for s in slots]
        self.parallel = ParallelDiT.__new__(ParallelDiT)
        self.parallel.model = model
        self.parallel.tp, self.parallel.sp = 1, 2
        self.parallel.host = [[weights.shard(make_block(), 1, 0)]]

    def test_release_and_teardown(self):
        p = self.parallel
        host = p.host[0][0].q
        with (
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "memory_allocated", side_effect=[600, 200]),
        ):
            self.assertEqual(p.release_native_buffers(), 400)
            self.assertEqual(p.release_native_buffers(), 0)
        self.assertTrue(all(ref() is None for ref in self.slots))
        self.assertIs(p.host[0][0].q, host)
        p.model.to_cpu()

    def test_leave_native_paths_intact(self):
        p = self.parallel
        manager = p.model.transformer_infer.offload_manager
        for context in (
            patch.object(p, "sp", 1),
            patch.object(p.model, "training", True, create=True),
            patch.object(p.model, "release_block_offload_buffers", None),
            patch.object(manager, "need_init_first_buffer", False),
            patch.dict(p.model.config, dit_disk_streaming=True),
            patch.dict(p.model.config, dit_release_block_offload_buffers=True),
            patch.dict(p.model.config, lora_dynamic_apply=True),
        ):
            with context:
                self.assertEqual(p.release_native_buffers(), 0)
                self.assertIs(p.model.transformer_infer.offload_manager, manager)
                self.assertTrue(all(ref() is not None for ref in self.slots))


@unittest.skipIf(torch is None, "requires PyTorch")
class TestParallelWeights(unittest.TestCase):
    def test_sp_workspaces(self):
        # A long square clip can have more than 2**31 gathered KV elements.
        rows = 224031
        for tp, sp in ((1, 8), (1, 4), (1, 2), (2, 2)):
            local = (rows + sp - 1) // sp
            tile = min(local, 32768)
            floor = local * (49152 + 65536 // tp) + tile * (86016 // tp) + rows * 8192
            with self.subTest(tp=tp, sp=sp):
                sizes = {
                    name: weights.workspace_bytes(rows, tp, sp, tile, name)
                    for name in ("ulysses", "hidden", "kv", "ring")
                }
                self.assertEqual(sizes["ulysses"], floor)
                self.assertGreaterEqual(min(sizes.values()), floor)
                self.assertGreater(sizes["kv"], rows * 2 * 7168 * 2 // tp)
                self.assertGreater(sizes["hidden"], rows * 5376 * 2)
                self.assertGreater(sizes["ring"], local * 4 * 7168 * 2 // tp)
                if (tp, sp) == (1, 4):
                    usp = weights.workspace_bytes(rows, tp, sp, tile, "usp")
                    self.assertGreaterEqual(usp, local * (2 * 5376 + 16 * 7168 * 2))
                    self.assertGreaterEqual(usp, floor)
                if sp == 8:
                    self.assertGreater(sizes["kv"], floor)

    def test_part_and_pack(self):
        w = torch.arange(96, dtype=torch.bfloat16).view(12, 8).t()
        for dim in (0, 1):
            width = w.shape[dim] // 4
            part = weights._part(w, 4, 2, dim)
            self.assertEqual(
                part.data_ptr(), w.narrow(dim, 2 * width, width).data_ptr()
            )
            self.assertTrue(torch.equal(part, w.narrow(dim, 2 * width, width)))
            with self.assertRaisesRegex(ValueError, "divisible"):
                weights._part(w, 5, 0, dim)
        self.assertIs(weights._pack(w), w)
        for parts in ((w[1:4],), (w[1:4, 6:], w[1:4, :6])):
            packed = weights._pack(*parts)
            self.assertTrue(packed.t().is_contiguous())
            self.assertEqual(packed.dtype, w.dtype)
            self.assertTrue(torch.equal(packed, torch.cat(parts, dim=1)))

    def test_bf16_reassembly(self):
        b = make_block()
        a, f = b.attn, b.ff
        for tp in (1, 2, 4, 8):
            with self.subTest(tp=tp):
                pieces = [weights.shard(b, tp, t) for t in range(tp)]
                for name, original, dim in (
                    ("q", a.to_q, 1),
                    ("k", a.to_k, 1),
                    ("v", a.to_v, 1),
                    ("out", a.to_out, 0),
                    ("down", f.out_proj, 0),
                ):
                    tensors = [getattr(p, name) for p in pieces]
                    self.assertTrue(all(x.t().is_contiguous() for x in tensors))
                    self.assertTrue(
                        torch.equal(torch.cat(tensors, dim), original.pin_weight)
                    )
                # Each rank must receive both halves of the same SwiGLU channels.
                pairs = [p.up.chunk(2, dim=1) for p in pieces]
                up = torch.cat([torch.cat(xs, 1) for xs in zip(*pairs)], dim=1)
                self.assertTrue(torch.equal(up, f.in_proj.pin_weight))
                for p in pieces:
                    for w in (p.q, p.k, p.v, p.out.t()):
                        self.assertEqual(w.shape, (24, (56 // tp) * 4))
                    self.assertTrue(p.up.t().is_contiguous())
                    self.assertEqual(p.size_bytes(), sum(x.numel() * 2 for x in p))
                    for x, layer in (
                        (p.nq, a.norm_q),
                        (p.nk, a.norm_k),
                        (p.n1, b.norm1),
                        (p.n2, b.norm2),
                    ):
                        self.assertIs(x, layer.pin_weight)

    def test_attention_and_swiglu_math(self):
        # Compute with FP64 accumulators to isolate sharding from BF16 rounding.
        x = torch.linspace(-0.5, 0.5, 11 * 24, dtype=torch.float64).view(11, 24)
        b = make_block()

        def attention(q, k, v, out):
            q, k, v = [
                (x @ w.double()).view(11, -1, 4).transpose(0, 1) for w in (q, k, v)
            ]
            scores = (q @ k.transpose(1, 2) / 2).softmax(-1)
            return (scores @ v).transpose(0, 1).flatten(1) @ out.double()

        def swiglu(up, down):
            value, gate = (x @ up.double()).chunk(2, dim=1)
            return (value * torch.nn.functional.silu(gate)) @ down.double()

        a = b.attn
        ref = attention(*(p.pin_weight for p in (a.to_q, a.to_k, a.to_v, a.to_out)))
        ff = swiglu(b.ff.in_proj.pin_weight, b.ff.out_proj.pin_weight)
        for tp in (2, 4, 8):
            with self.subTest(tp=tp):
                pieces = [weights.shard(b, tp, t) for t in range(tp)]
                out = sum(attention(p.q, p.k, p.v, p.out) for p in pieces)
                torch.testing.assert_close(out, ref, rtol=1e-12, atol=1e-12)
                out = sum(swiglu(p.up, p.down) for p in pieces)
                torch.testing.assert_close(out, ff, rtol=1e-12, atol=1e-12)

    def test_reject_unmerged_or_incompatible_weights(self):
        b = make_block()
        for attr, value in (
            ("has_lora_branch", True),
            ("has_diff", True),
            ("pin_bias", torch.zeros(224)),
        ):
            with (
                self.subTest(attr=attr),
                patch.object(b.attn.to_q, attr, value, create=True),
                self.assertRaisesRegex(ValueError, "merged, bias-free"),
            ):
                weights.shard(b, 2, 0)
        for bad in (b.norm1.pin_weight.float(), b.norm1.pin_weight.to("meta")):
            with (
                patch.object(b.norm1, "pin_weight", bad),
                self.assertRaisesRegex(ValueError, "BF16 host"),
            ):
                weights.shard(b, 2, 0)
        for layer, shape in (
            (b.attn.to_k, (24, 222)),
            (b.attn.to_out, (222, 24)),
            (b.ff.in_proj, (24, 60)),  # 60 is divisible by 4, each half is not.
        ):
            bad = torch.empty(shape, dtype=torch.bfloat16)
            with (
                patch.object(layer, "pin_weight", bad),
                self.assertRaisesRegex(ValueError, "divisible"),
            ):
                weights.shard(b, 4, 0)

    def test_sp_row_ownership_across_canvases(self):
        self.assertEqual(
            weights.row_slices(33739, 1, 4),
            [slice(a, b) for a, b in pairwise((0, 8434, 16869, 25304, 33739))],
        )
        for w, h in ((1024, 576), (576, 1024), (800, 608), (1024, 1024)):
            for frames in range(22, 363, 17):
                text = 1460 if frames < 56 else 1459
                layout = shape_budget.estimate(frames, w, h, text)
                n, q = layout["packed_rows"], layout["last_q_rows"]
                for tp, sp in ((1, 2), (1, 4), (2, 2), (1, 8), (2, 4), (4, 2), (8, 1)):
                    with self.subTest(canvas=(w, h), frames=frames, tp=tp, sp=sp):
                        ranks = weights.row_slices(n, tp, sp)
                        self.assertEqual(len(ranks), tp * sp)
                        # Rank order is u * tp + t. All TP peers own identical rows.
                        parts = ranks[::tp]
                        for t in range(1, tp):
                            self.assertEqual(ranks[t::tp], parts)
                        self.assertEqual(parts[0].start, 0)
                        self.assertEqual(parts[-1].stop, n)
                        for left, right in pairwise(parts):
                            self.assertEqual(left.stop, right.start)
                        sizes = [s.stop - s.start for s in parts]
                        self.assertLessEqual(max(sizes) - min(sizes), 1)
                        self.assertEqual(sum(sizes), n)
                        suffix = [max(0, s.stop - max(n - q, s.start)) for s in parts]
                        self.assertEqual(suffix[0], q if sp == 1 else 0)
                        self.assertEqual(sum(suffix), q)


if __name__ == "__main__":
    unittest.main()
