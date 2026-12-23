# SPDX-License-Identifier: Apache-2.0
"""Ulysses routing, fallback, strided reads and fused local packing."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("flash_attn"), "requires the FA2 image")
class TestParallelAttention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen"
        search = patch.object(sys, "path", [str(root), *sys.path])
        search.start()
        cls.addClassCleanup(search.stop)
        import torch
        from runtime.faceswap import parallel_attention

        cls.torch = torch
        cls.backend = parallel_attention

    def test_plan_boundaries(self):
        choose = self.backend.select_tile
        for sp in (2, 4, 8):
            transport = "torch" if sp == 2 else "p2p"
            for n in (10248, 131073):
                self.assertIsNone(choose(sp, transport, n))
            self.assertIsNone(choose(sp, "p2p" if sp == 2 else "torch", 39611))
        self.assertEqual(choose(2, "torch", 16120), (None, 2))
        self.assertEqual(choose(2, "torch", 33739), (64, 2))
        self.assertEqual(choose(4, "p2p", 142 * 256), (32, 2))
        self.assertEqual(choose(4, "p2p", 142 * 256 + 1), (0, 1))
        self.assertIsNone(choose(8, "p2p", 15359))
        self.assertEqual(choose(8, "p2p", 15360), (0, 3))
        self.assertEqual(choose(8, "p2p", 32767), (0, 3))
        self.assertEqual(choose(8, "p2p", 33739), (32, 3))
        self.assertEqual(choose(8, "p2p", 39611), (0, 3))
        self.assertEqual(choose(8, "p2p", 74851), (0, 2))
        self.assertEqual(choose(8, "p2p", 115967), (0, 1))
        self.assertEqual(choose(8, "p2p", 127711), (64, 1))
        kernels = dict.fromkeys((0, 32, 64), True)
        for rows, packed in (
            (15359, 0),
            (15360, 3),
            (32767, 3),
            (32768, 0),
            (33739, 0),
            (65535, 0),
            (65536, 2),
            (114688, 1),
            (131072, 1),
            (131073, 0),
        ):
            plan = self.backend.AttentionPlan(8, "p2p", rows, kernels, {})
            self.assertEqual(plan.pack_heads, packed)
        for rows in (10248, 16120, 27867, 33739, 39611, 74851, 127711):
            for sp, transport in ((2, "torch"), (4, "p2p"), (8, "p2p")):
                plan = self.backend.AttentionPlan(sp, transport, rows, kernels, {})
                if plan.groups:
                    self.assertEqual(sum(plan.groups), 56 // sp)
                    if sp != 8:
                        self.assertEqual(
                            plan.pack_heads, plan.groups[0] if sp == 4 else 0
                        )
                    if plan.pack_heads:
                        self.assertEqual(
                            plan.groups[:-1],
                            (plan.pack_heads,) * (len(plan.groups) - 1),
                        )
                        self.assertTrue(1 <= plan.groups[-1] <= plan.pack_heads)
                fallback = self.backend.AttentionPlan(sp, transport, rows, None, {})
                self.assertIsNone(fallback.groups)
                self.assertEqual(fallback.pack_heads, 0)

    def test_fallbacks(self):
        from types import SimpleNamespace

        props = SimpleNamespace(
            major=8, minor=9, multi_processor_count=142, name="L40S"
        )
        with patch.object(self.torch.cuda, "get_device_properties", return_value=props):
            with patch.object(self.backend.ct, "CDLL", return_value=object()):
                self.assertIsNone(self.backend.load_kernels(4))
            props.minor = 0
            with patch.object(self.backend.ct, "CDLL") as load:
                self.assertIsNone(self.backend.load_kernels(2))
                load.assert_not_called()

    def test_checked_kernels_and_layout(self):
        torch = self.torch
        if not torch.cuda.is_available() or not Path("/opt/faceswap-sm89.so").exists():
            self.skipTest("requires the SM89 library")
        if torch.cuda.get_device_properties(0).multi_processor_count != 142:
            self.skipTest("requires L40S")
        before = torch.cuda.get_rng_state()
        kernels = self.backend.load_kernels(1)
        self.assertTrue(kernels)
        self.assertTrue(torch.equal(before, torch.cuda.get_rng_state()))
        gen = torch.Generator(device="cuda").manual_seed(739)
        with torch.cuda.stream(torch.cuda.Stream()):
            q, k, v = torch.randn(
                32769, 3, 2, 128, device="cuda", dtype=torch.bfloat16, generator=gen
            ).unbind(1)
            ref = self.backend.flash_attn_func(q[None], k[None], v[None])[0]
            stats = {}
            plan = self.backend.AttentionPlan(8, "p2p", 74851, kernels, stats)
            self.assertEqual(plan.groups, (2, 2, 2, 1))
            self.assertTrue(torch.equal(plan(q, k, v), ref))
            self.assertTrue(torch.equal(plan(q.contiguous(), k, v), ref))
            self.assertEqual(stats["sp_kernel_calls"], 1)
            self.assertEqual(stats["sp_kernel_fallbacks"], 1)
            for bad in (q.float(), q.cpu(), q[:-1], q.detach().requires_grad_()):
                self.assertIsNone(kernels[0](bad, k, v))
            with (
                patch.object(kernels[0], "launch", return_value=1),
                self.assertRaisesRegex(RuntimeError, "CUDA 1"),
            ):
                kernels[0](q, k, v)

    def _inputs(self, rank, rows):
        from types import SimpleNamespace

        torch = self.torch
        gen = torch.Generator(device=rank).manual_seed(73 + rank)

        def rand(*dims):
            return torch.randn(*dims, device=rank, dtype=torch.bfloat16, generator=gen)

        x = rand(rows, 64)
        block = SimpleNamespace(
            q=rand(64, 7168) / 8,
            k=rand(64, 7168) / 8,
            v=rand(64, 7168) / 8,
            nq=rand(128),
            nk=rand(128),
        )
        theta = rand(rows, 96).float()
        return x, block, (theta.cos(), theta.sin())

    def test_packed_planes(self):
        # The local producer can be tested without peers or a mounted SM89 library.
        torch = self.torch
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from runtime.faceswap.parallel import _qkv
        from runtime.faceswap.qk_rope import pack_qkv

        rank = torch.cuda.current_device()
        args = self._inputs(rank, 257)
        reference = _qkv(*args)
        for sp, width in ((4, 1), (4, 2), (8, 1), (8, 2), (8, 3)):
            with self.subTest(sp=sp, width=width):
                # Compare every Q/K/V plane before attention can hide a layout
                # error. A tail must not take heads from the next peer.
                groups = pack_qkv(*args, sp, width)
                sizes = tuple(
                    min(width, 56 // sp - i) for i in range(0, 56 // sp, width)
                )
                self.assertEqual(sum(g.numel() for g in groups), 257 * 3 * 7168)
                first = 0
                for h, group in zip(sizes, groups, strict=True):
                    self.assertEqual(group.shape, (sp, 257, 3, h, 128))
                    self.assertTrue(group[0].is_contiguous())
                    for expected, actual in zip(
                        reference, group.unbind(2), strict=True
                    ):
                        ref = expected.view(257, sp, 56 // sp, 128).transpose(0, 1)
                        self.assertTrue(
                            torch.equal(
                                ref[:, :, first : first + h].view(torch.int16),
                                actual.view(torch.int16),
                            )
                        )
                    first += h
        for sp, width in ((2, 2), (4, 3), (8, 0), (8, 4)):
            with self.assertRaises(ValueError):
                pack_qkv(*args, sp, width)

    def test_multigpu(self):
        torch = self.torch

        from runtime.faceswap.parallel import _qkv
        from runtime.faceswap.parallel_exchange import Exchange
        from runtime.faceswap.parallel_p2p import P2PExchange
        from runtime.faceswap.parallel_weights import row_slices
        from runtime.faceswap.qk_rope import pack_qkv

        world = torch.cuda.device_count()
        if world < 2 or not Path("/opt/faceswap-sm89.so").exists():
            self.skipTest("requires multiple L40S and the SM89 library")
        kernels = self.backend.load_kernels(world)
        if not kernels:
            self.skipTest("requires the checked SP kernels")
        for sp, n in (
            (2, 16120),
            (2, 39611),
            (4, 33739),
            (4, 39611),
            (8, 16120),
            (8, 27867),
            (8, 33739),
            (8, 39611),
            (8, 74851),
            (8, 127711),
        ):
            if sp > world:
                continue
            if sp > 2 and not all(
                torch.cuda.can_device_access_peer(i, j)
                for i in range(sp)
                for j in range(sp)
                if i != j
            ):
                continue
            exchange = Exchange(1, 2) if sp == 2 else P2PExchange(1, sp)
            stats = {}
            plan = self.backend.AttentionPlan(
                sp, "torch" if sp == 2 else "p2p", n, kernels, stats
            )
            shards, packed = [], []
            for r, sl in enumerate(row_slices(n, 1, sp)):
                with torch.cuda.device(r):
                    args = self._inputs(r, sl.stop - sl.start)
                    shards.append(_qkv(*args))
                    if plan.pack_heads:
                        packed.append(pack_qkv(*args, sp, plan.pack_heads))
            with self.subTest(sp=sp, rows=n):
                ref = exchange.attend(shards)
                if packed:
                    with self.assertRaises(ValueError):
                        exchange.attend_packed([packed[0][:-1], *packed[1:]], plan)
                    if plan.groups[-1] < plan.groups[0]:
                        with self.assertRaises(ValueError):
                            exchange.attend_packed([packed[0][::-1], *packed[1:]], plan)
                actual = (
                    exchange.attend_packed(packed, plan)
                    if packed
                    else exchange.attend(shards, plan=plan)
                )
                for a, b in zip(actual, ref, strict=True):
                    if stats["sp_attention"] == "256x64":
                        self.assertLess(
                            float((a.float() - b.float()).norm() / b.float().norm()),
                            0.005,
                        )
                    else:
                        self.assertTrue(
                            torch.equal(a.view(torch.int16), b.view(torch.int16))
                        )
                expected = sp * len(plan.groups) if plan.kernel else 0
                self.assertEqual(stats["sp_kernel_calls"], expected)
                self.assertEqual(stats["sp_kernel_fallbacks"], 0)
                if n == 39611:
                    suffix = exchange.attend(shards, query_start=n - 65, plan=plan)
                    self.assertEqual(sum(map(len, suffix)), 65)
                    self.assertEqual(stats["sp_kernel_calls"], expected)
