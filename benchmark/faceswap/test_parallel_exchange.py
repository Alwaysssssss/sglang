# SPDX-License-Identifier: Apache-2.0
"""Synthetic H3 communication checks in the FaceSwap image, no model weights."""

import importlib.util
import os
import sys
import unittest
from contextlib import ExitStack
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("flash_attn"), "requires FlashAttention")
class TestHeadGroups(unittest.TestCase):
    def test_plans(self):
        root = Path(__file__).resolve().parent
        with patch.object(sys, "path", [str(root), *sys.path]), patch.dict(os.environ):
            from bench_sp_exchange import parse_plan, variants
            from runtime.faceswap.parallel_p2p import P2PExchange

        for invalid in ("2++5", "-1+8", "0+7", "2+3", "8", "x"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_plan(invalid, 7)
        plans = [parse_plan(value, 7) for value in ("2+3+2", "1+2+3+1")]
        exchange = P2PExchange.__new__(P2PExchange)
        exchange.tp, exchange.sp, exchange._heads = 1, 8, 7
        with patch("runtime.faceswap.parallel_p2p.P2PExchange", return_value=exchange):
            cases = variants(
                SimpleNamespace(
                    sp=8,
                    candidate="runtime.faceswap.parallel_p2p:P2PExchange",
                    plans=plans,
                )
            )
        self.assertEqual(
            list(cases), ["candidate/auto", "candidate/2+3+2", "candidate/1+2+3+1"]
        )
        for n, full, suffix in (
            (10248, (7,), (7,)),
            (33739, (3, 3, 1), (4, 3)),
            (65536, (2, 2, 2, 1), (2, 2, 2, 1)),
            (127711, (1,) * 7, (1,) * 7),
        ):
            for start, auto in ((0, full), (n // 2, suffix)):
                self.assertEqual(
                    [ex._head_groups(n, start) for ex in cases.values()],
                    [auto, (2, 3, 2), (1, 2, 3, 1)],
                )


@unittest.skipUnless(importlib.util.find_spec("flash_attn"), "requires FlashAttention")
class TestExchange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if torch.cuda.device_count() < 2:
            raise unittest.SkipTest("requires at least two visible GPUs")
        root = Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen"
        search = patch.object(sys, "path", [str(root), *sys.path])
        search.start()
        cls.addClassCleanup(search.stop)

    @staticmethod
    def _peer_access(world):
        import torch

        return all(
            torch.cuda.can_device_access_peer(src, dst)
            for src in range(world)
            for dst in range(world)
            if src != dst
        )

    def _exercise(self, tp, lengths, *, transport="torch"):
        import torch
        from flash_attn import flash_attn_func
        from runtime.faceswap.parallel_exchange import Exchange

        sp = len(lengths)
        world = tp * sp
        if torch.cuda.device_count() < world:
            self.skipTest(f"requires {world} visible GPUs")
        if transport == "p2p":
            from runtime.faceswap.parallel_p2p import P2PExchange

            if not self._peer_access(world):
                self.skipTest("requires peer access between all selected GPUs")
            exchange = P2PExchange(tp, sp)
        else:
            exchange = Exchange(tp, sp)
        offsets = list(accumulate(lengths, initial=0))
        width = 56 // tp
        gen = torch.Generator(device="cuda:0").manual_seed(73)
        with ExitStack() as stack:
            for rank in range(world):
                stream = torch.cuda.Stream(device=rank)
                stack.enter_context(torch.cuda.stream(stream))
            # Include a partial first query shard followed by intact shards.
            n = offsets[-1]
            for start in dict.fromkeys((0, n // 2 + 7, offsets[-2], n - 7, n)):
                full = [
                    torch.randn(
                        (sum(lengths), 56, 128),
                        generator=gen,
                        device="cuda:0",
                        dtype=torch.bfloat16,
                    )
                    for _ in range(3)
                ]
                shards = []
                expected = []
                ref = (
                    flash_attn_func(
                        full[0][None, start:],
                        full[1][None],
                        full[2][None],
                        causal=False,
                    )[0]
                    if start < offsets[-1]
                    else full[0][:0]
                )
                for rank in range(world):
                    u, t = divmod(rank, tp)
                    lo, hi = offsets[u], offsets[u + 1]
                    heads = slice(t * width, (t + 1) * width)
                    shards.append(
                        tuple(x[lo:hi, heads].contiguous().to(rank) for x in full)
                    )
                    rows = slice(max(0, lo - start), max(0, hi - start))
                    expected.append(ref[rows, heads].contiguous().to(rank))
                # Exercise both the bulk and pipelined paths, including a
                # partial final head group, even for this small synthetic case.
                plans = [("_group_heads", 56 // world), ("_group_heads", 5)]
                if world == 8:
                    plans.extend(
                        [("_head_groups", (2, 3, 2)), ("_head_groups", (1, 2, 3, 1))]
                    )
                for method, plan in plans:
                    with patch.object(exchange, method, return_value=plan):
                        actual = exchange.attend(shards, query_start=start)
                    self.assertEqual(len(actual), world)
                    for x, y in zip(actual, expected):
                        self.assertTrue(x.is_contiguous())
                        torch.testing.assert_close(x, y, rtol=0.01, atol=0.002)

                # Includes TP groups with no output rows on the last block.
                xs = [
                    x.new_full((x.shape[0], 5376), rank + 1)
                    for rank, x in enumerate(actual)
                ]
                self.assertIs(exchange.reduce(xs), xs)
                for rank, x in enumerate(xs):
                    first = (rank // tp) * tp + 1
                    self.assertTrue((x == sum(range(first, first + tp))).all().item())

    def test_sp2(self):
        self._exercise(1, [257, 256])

    def test_p2p_sp2(self):
        self._exercise(1, [257, 256], transport="p2p")

    def test_p2p_sp4(self):
        self._exercise(1, [128, 129, 128, 128], transport="p2p")

    def test_p2p_sp8(self):
        self._exercise(1, [64, 64, 65, 64, 64, 64, 64, 64], transport="p2p")

    def _check_algorithms(self, tp, sp, *, n=513, suffix=None):
        """Compare SP algorithms with unsharded FA2, including full RoPE."""
        import torch
        from flash_attn import flash_attn_func
        from runtime.faceswap.parallel import _hidden_attention, _qkv
        from runtime.faceswap.parallel_exchange import Exchange
        from runtime.faceswap.parallel_p2p import P2PExchange
        from runtime.faceswap.parallel_weights import row_slices

        world = tp * sp
        if torch.cuda.device_count() < world:
            self.skipTest(f"requires {world} visible GPUs")
        backends = [Exchange]
        if tp == 1 and self._peer_access(world):
            backends.append(P2PExchange)
        algorithms = ["hidden", "kv", "ring"]
        if (tp, sp) == (1, 4):
            algorithms.append("usp")
        starts = (0, n - suffix) if suffix else (0, n // 4 + 1, n // 2 + 7, n - 1, n)
        slices = row_slices(n, tp, sp)
        gen = torch.Generator(device="cuda:0").manual_seed(147)

        def rand(*shape):
            return torch.randn(shape, device=0, generator=gen)

        # Narrow synthetic inputs keep the test small. The projected heads,
        # norm weights and rotary dimensions have the real H3 shapes.
        with ExitStack() as stack:
            for rank in range(world):
                stack.enter_context(torch.cuda.stream(torch.cuda.Stream(device=rank)))
            hidden = rand(n, 64).bfloat16()
            angle = rand(n, 96)
            rotary = (angle.cos(), angle.sin())
            weights = [(rand(7168, 64) / 8).bfloat16().t() for _ in range(3)]
            norm = torch.ones(128, dtype=torch.bfloat16, device=0)
            local, blocks, freqs, shards = [], [], [], []
            for r, sl in enumerate(slices):
                with torch.cuda.device(r):
                    q, k, v = [w.chunk(tp, 1)[r % tp].to(r) for w in weights]
                    block = SimpleNamespace(q=q, k=k, v=v, nq=norm.to(r), nk=norm.to(r))
                    local.append(hidden[sl].to(r))
                    blocks.append(block)
                    freqs.append(tuple(f.to(r) for f in rotary))
                    shards.append(_qkv(local[r], block, tuple(f[sl] for f in freqs[r])))

            full = SimpleNamespace(
                q=weights[0], k=weights[1], v=weights[2], nq=norm, nk=norm
            )
            with torch.cuda.device(0):
                q, k, v = _qkv(hidden, full, rotary)
            exchanges = [backend(tp, sp) for backend in backends]
            for start in starts:
                with torch.cuda.device(0):
                    ref = (
                        flash_attn_func(q[None, start:], k[None], v[None])[0]
                        if start < n
                        else q[:0]
                    )
                for exchange in exchanges:
                    for algorithm in algorithms:
                        with self.subTest(
                            backend=type(exchange).__name__,
                            rows=n,
                            start=start,
                            algorithm=algorithm,
                        ):
                            if algorithm == "hidden":
                                actual = _hidden_attention(
                                    exchange, local, blocks, freqs, start
                                )
                            else:
                                actual = exchange.attend(
                                    shards, start, algorithm=algorithm
                                )
                            self.assertEqual(len(actual), world)
                            for rank, (x, sl) in enumerate(zip(actual, slices)):
                                lo, hi = (
                                    max(0, sl.start - start),
                                    max(0, sl.stop - start),
                                )
                                expected = ref[lo:hi].chunk(tp, 1)[rank % tp]
                                self._check_shard(x, expected, rank, algorithm)

    def _check_shard(self, x, expected, rank, algorithm):
        import torch

        self.assertEqual(x.shape, expected.shape)
        self.assertEqual(x.device.index, rank)
        self.assertEqual(x.dtype, expected.dtype)
        self.assertTrue(x.is_contiguous())
        for i in range(0, len(x), 4096):
            part = x[i : i + 4096]
            ref = expected[i : i + 4096].to(rank)
            if algorithm in ("ring", "usp"):
                # BF16 partial outputs are rounded before the FP32 merge.
                diff = (part.float() - ref.float()).norm()
                self.assertLess((diff / ref.float().norm()).item(), 0.005)
            else:
                torch.testing.assert_close(part, ref, rtol=0.01, atol=0.002)

    def test_algorithms_sp2(self):
        self._check_algorithms(1, 2)

    def test_algorithms_sp4(self):
        self._check_algorithms(1, 4)

    def test_algorithms_sp8(self):
        self._check_algorithms(1, 8)

    def test_algorithms_tp2_sp2(self):
        self._check_algorithms(2, 2)

    @unittest.skipUnless(os.getenv("FACESWAP_TEST_LONG") == "1", "opt-in long FA2")
    def test_algorithms_video_lengths(self):
        # Packed lengths and final-layer query counts from the two case2 videos.
        for n, suffix in ((33739, 15852), (127711, 62838)):
            self._check_algorithms(1, 4, n=n, suffix=suffix)

    def test_short_to_long_eviction(self):
        """Use tiny allocations but the production SP2 per-layer budget."""
        import torch
        from runtime.faceswap.parallel import ParallelDiT
        from runtime.faceswap.parallel_weights import Block, ordered_indices

        dit = ParallelDiT.__new__(ParallelDiT)
        dit.tp, dit.sp, dit.ranks = 1, 2, range(2)
        dit.sp_tuned = False
        dit.cached, dit.transport, dit.algorithm = True, "torch", "ulysses"
        layer = Block(*(torch.zeros(1) for _ in Block._fields))
        dit.host = [[layer] * 50]
        dit.resident = [
            {i: layer.device_copy(rank) for i in ordered_indices(50)}
            for rank in dit.ranks
        ]
        param = SimpleNamespace(weight=layer.q, bias=layer.k)
        dit.model = SimpleNamespace(
            prepost_resident=True,
            transformer_weights=SimpleNamespace(blocks=dit.host[0]),
            post_weight=SimpleNamespace(
                norm_out=SimpleNamespace(_get_actual_weight=lambda: layer.n1),
                proj_out=param,
                audio_proj_out=param,
            ),
        )
        seen = []
        with (
            patch.object(Block, "size_bytes", return_value=770725376),
            patch.object(torch.cuda, "mem_get_info", return_value=(7 << 30, 44 << 30)),
            patch.object(
                torch.cuda,
                "empty_cache",
                side_effect=lambda: seen.append(len(dit.resident[1])),
            ),
        ):
            dit.places = []
            dit._prepare(33739, {})
            self.assertEqual(seen, [50])
            dit.places.clear()
            dit._prepare(127711, {})
            self.assertLess(len(dit.resident[1]), 50)
            # Flush again after the old layers are actually released.
            self.assertEqual(seen, [50, 50, len(dit.resident[1])])

    def test_tp2(self):
        self._exercise(2, [513])

    def test_sp4(self):
        self._exercise(1, [129, 128, 128, 128])

    def test_tp2_sp2(self):
        self._exercise(2, [257, 256])

    def test_tp4(self):
        self._exercise(4, [513])

    def test_sp8(self):
        self._exercise(1, [1025] + [1024] * 7)

    def test_tp2_sp4(self):
        self._exercise(2, [2049, 2048, 2048, 2048])

    def test_tp4_sp2(self):
        self._exercise(4, [257, 256])

    def test_tp8(self):
        self._exercise(8, [513])

    @unittest.skipUnless(os.getenv("FACESWAP_TEST_LONG") == "1", "opt-in long FA2")
    def test_long_attention(self):
        self._long_attention((2, 4))

    @unittest.skipUnless(os.getenv("FACESWAP_TEST_LONG") == "1", "opt-in long FA2")
    def test_long_sp8(self):
        self._long_attention((8,))

    def _long_attention(self, sizes):
        import torch
        from flash_attn import flash_attn_func
        from runtime.faceswap.parallel_exchange import Exchange
        from runtime.faceswap.parallel_p2p import P2PExchange
        from runtime.faceswap.parallel_weights import row_slices

        if __package__:
            from .shape_budget import estimate
        else:
            from shape_budget import estimate

        exchanges = {}
        for sp in sizes:
            if sp <= torch.cuda.device_count():
                exchanges[sp, "torch"] = Exchange(1, sp)
                if self._peer_access(sp):
                    exchanges[sp, "p2p"] = P2PExchange(1, sp)
        if not exchanges:
            self.skipTest(f"requires {min(sizes)} visible GPUs")

        # A full 362-frame layer, including the empty local query suffix on
        # some ranks. Keep the reference on rank 0 and compare in small tiles.
        gen = torch.Generator(device="cuda:0").manual_seed(73)
        for height in (576, 1024):
            shape = estimate(362, 1024, height, 1459)
            rows = shape["packed_rows"]
            tensors = [
                torch.randn(
                    (rows, 56, 128), generator=gen, device=0, dtype=torch.bfloat16
                )
                for _ in range(3)
            ]
            q, k, v = tensors
            for start in (0, rows - shape["last_q_rows"]):
                ref = flash_attn_func(q[None, start:], k[None], v[None], causal=False)[
                    0
                ]
                for (sp, transport), exchange in exchanges.items():
                    parts = row_slices(rows, 1, sp)
                    shards = [
                        tuple(t[s].to(r, non_blocking=True) for t in tensors)
                        for r, s in enumerate(parts)
                    ]
                    out = exchange.attend(shards, start)
                    for r, s in enumerate(parts):
                        begin = max(0, s.start - start)
                        self.assertEqual(len(out[r]), max(0, s.stop - start) - begin)
                        for j, x in enumerate(out[r].split(4096)):
                            lo = begin + j * 4096
                            torch.testing.assert_close(
                                x, ref[lo : lo + len(x)].to(r), atol=0.002, rtol=0.01
                            )
                    print(
                        f"H3 FA2 verified SP={sp} transport={transport} rows={rows} start={start}",
                        flush=True,
                    )
                    del out, shards
                del ref
            del q, k, v, tensors


if __name__ == "__main__":
    unittest.main()
