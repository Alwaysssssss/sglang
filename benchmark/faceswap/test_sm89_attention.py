# SPDX-License-Identifier: Apache-2.0
"""Validate optional H3 SM89 FA2 against the serving image on one L40S.

Mount the compiled kernel at /opt/faceswap-sm89.so in the test image.
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("flash_attn"), "requires the FA2 image")
class TestSM89Attention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not (
            torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9)
        ):
            raise unittest.SkipTest("requires SM89 CUDA")
        root = Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen"
        search = patch.object(sys, "path", [str(root), *sys.path])
        search.start()
        cls.addClassCleanup(search.stop)
        from runtime.faceswap import sm89_attention

        cls.backend = sm89_attention

    def setUp(self):
        import torch

        self.generator = torch.Generator(device="cuda").manual_seed(731)

    def inputs(self, n):
        import torch

        return tuple(
            torch.randn(
                n,
                56,
                128,
                device="cuda",
                dtype=torch.bfloat16,
                generator=self.generator,
            )
            for _ in range(3)
        )

    def kernel(self, wide_kv=0, *, static=False, variant="base"):
        if not Path("/opt/faceswap-sm89.so").is_file():
            self.skipTest("requires mounted SM89 library")
        return self.backend.SM89Attention(
            wide_kv=wide_kv, static=static, variant=variant
        )

    def assert_matches(self, kernel, q, k, v):
        import torch
        from flash_attn import flash_attn_varlen_func

        cu_q, cu_k = [
            torch.tensor([0, rows], dtype=torch.int32, device=q.device)
            for rows in (len(q), len(k))
        ]
        ref = flash_attn_varlen_func(q, k, v, cu_q, cu_k, len(q), len(k), causal=False)
        out = kernel(q, k, v)
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, q.shape)
        self.assertEqual(out.dtype, q.dtype)
        self.assertEqual(out.device, q.device)
        self.assertTrue(out.is_contiguous())
        self.assertTrue(torch.isfinite(out).all().item())
        if kernel.wide_kv == 64:
            diff = out.float() - ref.float()
            self.assertLess(float(diff.norm() / ref.float().norm()), 0.002)
            self.assertLessEqual(float(diff.abs().max()), 0.01)
        else:
            self.assertTrue(torch.equal(out.view(torch.int16), ref.view(torch.int16)))

    def test_wide_tiles_and_variable_ends(self):
        for width in (32, 64):
            kernel = self.kernel(width)
            for n in (1, 31, 63, 64, 65, 255, 256, 257, 1025, 4107):
                q, k, v = self.inputs(n)
                for m in sorted({n, (n + 1) // 2}):
                    with self.subTest(q=m, kv=n, width=width):
                        self.assert_matches(kernel, q[-m:], k, v)

    def test_wide_install_and_invalid_probes(self):
        import torch

        with self.assertRaises(ValueError):
            self.backend.SM89Attention(wide_kv=16)
        for width in (32, 64):
            self.kernel(width)
            model = SimpleNamespace(_faceswap_invariants=True)
            self.assertTrue(self.backend.install_sm89_attention(model, wide_kv=width))
            self.assertEqual(model._faceswap_sm89.wide_kv, width)
            ref = torch.ones(10, dtype=torch.bfloat16, device="cuda")
            for bad in (None, ref[:1], ref.float(), ref * 2, ref * float("nan")):
                self.assertFalse(self.backend._startup_matches(bad, ref, width))

    def test_tiles_and_target_suffix(self):
        kernel = self.kernel()
        for n in (1, 31, 32, 33, 127, 128, 129, 257, 1024, 1031, 4107):
            q, k, v = self.inputs(n)
            for m in sorted({n, (n + 1) // 2}):
                with self.subTest(q=m, kv=n):
                    self.assert_matches(kernel, q[-m:], k, v)

    def test_auto_selects_by_full_kv_length_across_requests(self):
        self.kernel()
        model = SimpleNamespace(_faceswap_invariants=True)
        self.assertTrue(self.backend.install_sm89_attention(model, wide_kv="auto"))
        q, k, v = self.inputs(1031)
        for rows, width in ((33739, 0), (98304, 32), (127711, 32), (98303, 0)):
            selected = model._faceswap_sm89.for_rows(rows)
            self.assertEqual(selected.wide_kv, width)
            self.assert_matches(selected, q[-257:], k, v)

    def test_tuned_uses_key_count_and_target_query_count(self):
        self.kernel(static=True)
        model = SimpleNamespace(_faceswap_invariants=True)
        self.assertTrue(
            self.backend.install_sm89_attention(model, wide_kv="tuned", static=True)
        )
        policy = model._faceswap_sm89
        for keys, queries, width in (
            (24575, 24575, 0),
            (24576, 24576, 64),
            (33739, 15852, 0),
            (33739, 20479, 0),
            (33739, 20480, 64),
            (127711, 62838, 64),
            (10248, 4106, 0),
        ):
            self.assertEqual(policy.for_rows(keys, queries).wide_kv, width)
            self.assertTrue(policy.for_rows(keys, queries).static)
        self.assertEqual(policy.for_rows(33739).wide_kv, 64)

    def test_static_matches_each_tile_including_uneven_last_query(self):
        import torch

        for width in (0, 32, 64):
            baseline = self.kernel(width)
            static = self.kernel(width, static=True)
            for rows in (1, 31, 63, 129, 257, 1031, 4107):
                q, k, v = self.inputs(rows)
                for query in (q, q[-(rows // 2 + 1) :]):
                    with self.subTest(width=width, rows=rows, queries=len(query)):
                        a = baseline(query, k, v)
                        b = static(query, k, v)
                        self.assertTrue(
                            torch.equal(a.view(torch.int16), b.view(torch.int16))
                        )

    def test_forward_variants_and_head_major_producers(self):
        import torch

        for width in (0, 32, 64):
            base = self.kernel(width, static=True)
            for n in (1, 31, 32, 33, 64, 65, 96, 97, 257, 1031):
                q, k, v = self.inputs(n)
                for query in (q, q[-(n // 2 + 1) :]):
                    expected = base(query, k, v).view(torch.int16)
                    for name in self.backend.FORWARD_VARIANTS:
                        candidate = self.kernel(width, variant=name)
                        with self.subTest(width=width, n=n, m=len(query), variant=name):
                            y = candidate(query, k, v)
                            self.assertTrue(torch.equal(y.view(torch.int16), expected))
                            if name == "head_major":
                                kt, vt = (
                                    x.transpose(0, 1).contiguous().transpose(0, 1)
                                    for x in (k, v)
                                )
                                for value in (v, vt):
                                    y = candidate(query, kt, value)
                                    self.assertTrue(
                                        torch.equal(y.view(torch.int16), expected)
                                    )

    def test_forward_group_tail_and_prefetch_graph(self):
        import torch

        q, k, v = self.inputs(8193)
        for width in (0, 32, 64):
            y = self.kernel(width, static=True)(q, k, v)
            z = self.kernel(width, variant="grouped")(q, k, v)
            self.assertTrue(torch.equal(y.view(torch.int16), z.view(torch.int16)))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            q, k, v = self.inputs(1031)
            for name in ("prefetch", "head_major", "no_lse"):
                candidate = self.kernel(32, variant=name)
                base = self.kernel(32, static=True)
                candidate(q, k, v)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out = candidate(q, k, v)
                for _ in range(2):
                    k.normal_(generator=self.generator)
                    graph.replay()
                    y = base(q, k, v)
                    self.assertTrue(
                        torch.equal(y.view(torch.int16), out.view(torch.int16))
                    )

    def test_forward_selectors_and_unsupported_inputs(self):
        with self.assertRaises(ValueError):
            self.backend.SM89Attention(variant="unknown")
        for width in (0, 64):
            self.assertEqual(self.kernel(width, variant="prefetch").variant, "no_lse")
        q, k, v = self.inputs(65)
        packed = k.transpose(0, 1).contiguous().transpose(0, 1)
        self.assertIsNone(self.kernel(32, variant="no_lse")(q, packed, v))
        self.assertIsNone(self.kernel(32, variant="head_major")(packed, k, v))
        padded = self.inputs(66)[1].transpose(0, 1).contiguous().transpose(0, 1)
        self.assertIsNone(self.kernel(32, variant="head_major")(q, padded[:65], v))
        for name in self.backend.FORWARD_VARIANTS:
            model = SimpleNamespace(_faceswap_invariants=True)
            self.assertTrue(
                self.backend.install_sm89_attention(model, wide_kv="auto", variant=name)
            )
            self.assertEqual(model._faceswap_sm89.long_kernel.variant, name)

    def test_unchanged_and_alternating_row_maxima(self):
        import torch

        kernel = self.kernel()
        q, k, v = self.inputs(289)
        q.zero_()
        k.zero_()
        # Flat scores take the skip path. On the second call some rows and
        # lanes see a new maximum in each preceding 32-key tile. Keep others
        # tied throughout, including all queries in odd heads.
        self.assert_matches(kernel, q, k, v)
        q[::3, ::2, 0] = 8
        k[::32, :, 0] = torch.arange(10, 0, -1, device=k.device)[:, None]
        self.assert_matches(kernel, q[-129:], k, v)

    def test_graph_replays_on_nondefault_stream(self):
        for width in (0, 32, 64):
            with self.subTest(wide_kv=width):
                self._graph_replay(self.kernel(width))
                self._graph_replay(self.kernel(width, static=True))

    def _graph_replay(self, kernel):
        import torch

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            q, k, v = self.inputs(257)
            q = q[-71:]
            self.assert_matches(kernel, q, k, v)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = kernel(q, k, v)
            for fill in (1.0, -1.0):
                v.fill_(fill)
                graph.replay()
                torch.testing.assert_close(captured, torch.full_like(q, fill))

    def test_rejected_layouts_do_not_launch(self):
        import torch

        # The ABI guard can run without the optional shared library.
        kernel = object.__new__(self.backend.SM89Attention)
        q, k, v = self.inputs(17)
        misaligned = torch.empty(q.numel() + 1, device=q.device, dtype=q.dtype)[
            1:
        ].view_as(q)
        for bad in (
            misaligned,
            q.float(),
            q.cpu(),
            q.detach().requires_grad_(),
            q.transpose(1, 2).contiguous().transpose(1, 2),
        ):
            for i in range(3):
                args = [q, k, v]
                args[i] = bad
                self.assertIsNone(kernel(*args))
        self.assertIsNone(kernel(q[:0], k, v))
        self.assertIsNone(kernel(q, k[:-1], v[:-1]))
        self.assertIsNone(kernel(q, k, v[:-1]))
        for bad in (q.flatten(1), q[:, :-1].contiguous(), q[:, :, :-1].contiguous()):
            self.assertIsNone(kernel(bad, bad, bad))

    def test_launch_failure_is_reported(self):
        kernel = object.__new__(self.backend.SM89Attention)
        kernel.launch = lambda *args: 1
        with self.assertRaisesRegex(RuntimeError, "CUDA 1"):
            kernel(*self.inputs(17))

    def test_checked_installation_and_fallbacks(self):
        model = SimpleNamespace(_faceswap_invariants=True)
        install = self.backend.install_sm89_attention
        self.assertFalse(install(SimpleNamespace()))
        with (
            patch.object(self.backend, "SM89Attention", side_effect=OSError("missing")),
            self.assertLogs(self.backend.logger, "WARNING"),
        ):
            self.assertFalse(install(model))
        with (
            patch.object(
                self.backend,
                "SM89Attention",
                side_effect=[object(), AttributeError("old library")],
            ),
            self.assertLogs(self.backend.logger, "WARNING"),
        ):
            self.assertFalse(install(model, wide_kv="auto"))
        self.assertFalse(hasattr(model, "_faceswap_sm89"))
        with (
            patch.object(self.backend, "SM89Attention", return_value=lambda q, k, v: q),
            self.assertLogs(self.backend.logger, "WARNING"),
        ):
            self.assertFalse(install(model))
        self.assertFalse(hasattr(model, "_faceswap_sm89"))

    def test_installs_without_rng_changes(self):
        import torch

        self.kernel()
        model = SimpleNamespace(_faceswap_invariants=True)
        before = torch.cuda.get_rng_state()
        self.assertTrue(self.backend.install_sm89_attention(model))
        self.assertIsInstance(model._faceswap_sm89, self.backend.SM89Attention)
        self.assertTrue(torch.equal(before, torch.cuda.get_rng_state()))
