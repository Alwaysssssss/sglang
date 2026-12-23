# SPDX-License-Identifier: Apache-2.0
"""Compare all BF16 gate/value bit patterns against the image's H3 path."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TestSwiGLU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen"
        search = patch.object(sys, "path", [str(root), *sys.path])
        search.start()
        cls.addClassCleanup(search.stop)
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires CUDA")

    def setUp(self):
        import torch

        tr = SimpleNamespace(use_compile=False, tp_size=1, infer_dtype=torch.bfloat16)
        self.model = SimpleNamespace(transformer_infer=tr, config={})

    def test_row_chunks_and_partial_tail(self):
        import torch
        from runtime.faceswap import swiglu

        table = swiglu._checked_table()
        x = torch.randn(19, 28672, dtype=torch.bfloat16, device="cuda")
        value, gate = x.chunk(2, -1)
        expected = value * torch.nn.functional.silu(gate)
        with patch.object(swiglu, "_ROWS_PER_LAUNCH", 8):
            out = swiglu._activate(x, table)
        self.assertTrue(torch.equal(out.view(torch.int16), expected.view(torch.int16)))

    def test_adaptive_ffn_checks_actual_suffix_and_weight_type(self):
        import torch
        from runtime.faceswap.placement import adaptive_ffn
        from runtime.faceswap.swiglu import _tile_rows, tiled_ff

        for n in (98304, 98347, 127711, 224031):
            tile = _tile_rows(n)
            self.assertLessEqual(tile, 32768)
            self.assertEqual(tile % 256, 0)
            self.assertEqual((n + tile - 1) // tile, (n + 32767) // 32768)
        tr = self.model.transformer_infer

        def original(w, x):
            return x

        tr._ff = original
        runner = SimpleNamespace(
            model=self.model,
            denoise_stats={"rows": 127711},
            execution_stats={"exact_swiglu": True},
        )
        x = torch.zeros((7, 5376), device="cuda", dtype=torch.bfloat16)
        with torch.no_grad(), adaptive_ffn(runner):
            self.assertIsNot(tr._ff, original)
            self.assertIs(tr._ff(None, x), x)
            stats = runner.denoise_stats["adaptive_ffn"]
            self.assertEqual(stats["tiled_calls"], 0)
            custom = SimpleNamespace(in_proj=object(), out_proj=object())
            with patch(
                "runtime.faceswap.offload.ffn_policy", return_value="stream_tiled"
            ):
                self.assertIs(tiled_ff(original, stats, custom, x), x)
            self.assertEqual(stats["fallback"], "projection")
        self.assertIs(tr._ff, original)
        self.assertEqual(stats["mode"], "stream")
        runner.execution_stats["exact_swiglu"] = False
        with adaptive_ffn(runner):
            self.assertIs(tr._ff, original)
            self.assertEqual(
                runner.denoise_stats["adaptive_ffn"]["fallback"], "swiglu_unavailable"
            )

    @staticmethod
    def _h3_weights():
        import torch
        from lightx2v.common.ops.mm.mm_weight import MMWeight

        weights = SimpleNamespace(
            in_proj=MMWeight("up.weight"), out_proj=MMWeight("down.weight")
        )
        for layer, shape in (
            (weights.in_proj, (28672, 5376)),
            (weights.out_proj, (5376, 14336)),
        ):
            layer.weight = torch.full(
                shape, 2**-12, dtype=torch.bfloat16, device="cuda"
            ).t()
        return weights

    def test_adaptive_real_projections_with_short_tail(self):
        import torch
        from runtime.faceswap import swiglu

        with torch.no_grad():
            weights = self._h3_weights()
            x = (
                torch.arange(1, 14, dtype=torch.bfloat16, device="cuda")[:, None]
                .expand(13, 5376)
                .contiguous()
            )
            expected = swiglu._ff(None, weights, x)
            stats = {"tiled_calls": 0}
            with (
                patch(
                    "runtime.faceswap.offload.ffn_policy", return_value="stream_tiled"
                ),
                patch.object(swiglu, "_tile_rows", return_value=5),
            ):
                actual = swiglu.tiled_ff(None, stats, weights, x)
            self.assertEqual(stats["tiled_calls"], 1)
            torch.testing.assert_close(actual, expected)

    def test_cached_ffn_tile_limits_and_request_scope(self):
        import torch
        from runtime.faceswap import swiglu

        for limit in (4096, 16384, 32000, 65536):
            for rows in (98304, 98305, 127711, 224031):
                tile = swiglu._tile_rows(rows, limit)
                self.assertLessEqual(tile, limit)
                self.assertEqual(tile % 256, 0)
                self.assertEqual((rows + tile - 1) // tile, (rows + limit - 1) // limit)
        self.assertEqual(swiglu._tile_rows(127711, 32000), 32000)
        self.assertTrue(swiglu.install_swiglu(self.model))
        tr = self.model.transformer_infer
        original = tr._ff
        runner = SimpleNamespace(model=self.model, denoise_stats={"rows": 98303})
        for invalid in (0, 2048, 32000.0, 32001, 65792):
            with self.assertRaises(ValueError), swiglu.tiled_ffn_scope(runner, invalid):
                self.fail("invalid tile size was accepted")
        with swiglu.tiled_ffn_scope(runner, 32000):
            self.assertIs(tr._ff, original)
        runner.denoise_stats["rows"] = 98304
        short = torch.zeros((7, 5376), device="cuda", dtype=torch.bfloat16)
        with (
            self.assertRaisesRegex(RuntimeError, "stop"),
            torch.no_grad(),
            swiglu.tiled_ffn_scope(runner, 32000),
        ):
            self.assertIsNot(tr._ff, original)
            # Even on a long sequence, a short target-only suffix uses
            # the original FFN, including any custom projection handling.
            weights = SimpleNamespace(
                in_proj=SimpleNamespace(apply=lambda x: x),
                out_proj=SimpleNamespace(apply=lambda x: x),
            )
            torch.testing.assert_close(tr._ff(weights, short), original(weights, short))
            raise RuntimeError("stop")
        self.assertIs(tr._ff, original)
        self.assertEqual(runner.denoise_stats["ffn_tiling"]["tiled_calls"], 0)
        tr._ff = lambda w, x: x
        custom = tr._ff
        with swiglu.tiled_ffn_scope(runner, 32000):
            self.assertIs(tr._ff, custom)
        self.assertEqual(
            runner.denoise_stats["ffn_tiling"]["fallback"], "swiglu_unavailable"
        )

    def test_cached_ffn_preserves_table_and_real_projections(self):
        import torch
        from runtime.faceswap import swiglu

        self.assertTrue(swiglu.install_swiglu(self.model))
        tr = self.model.transformer_infer
        original = tr._ff
        table = original.args[0]
        self.assertIsNotNone(table)
        runner = SimpleNamespace(model=self.model, denoise_stats={"rows": 127711})
        with torch.no_grad():
            weights = self._h3_weights()
            x = torch.linspace(0, 1, 257, device="cuda", dtype=torch.bfloat16)
            x = x[:, None].expand(-1, 5376).contiguous()
            expected = original(weights, x)
            with (
                patch(
                    "runtime.faceswap.offload.ffn_policy", return_value="stream_tiled"
                ),
                patch.object(swiglu, "_tile_rows", return_value=256) as tile,
                patch.object(swiglu, "_activate", wraps=swiglu._activate) as activate,
                swiglu.tiled_ffn_scope(runner, 32000),
            ):
                actual = tr._ff(weights, x)
                tile.assert_called_once_with(257, 32000)
                self.assertEqual(activate.call_count, 2)
                for call in activate.call_args_list:
                    self.assertIs(call.args[1], table)
        stats = runner.denoise_stats["ffn_tiling"]
        self.assertEqual(stats["tiled_calls"], 1)
        self.assertEqual(stats["max_tile_rows"], 256)
        self.assertTrue(stats["lookup_table"])
        self.assertIs(tr._ff, original)
        torch.testing.assert_close(actual, expected)

    def test_every_bf16_pair(self):
        import torch
        from lightx2v.common.ops.mm.optimized_linear import apply_swiglu_linear
        from runtime.faceswap.swiglu import _activate, _checked_table

        table = _checked_table()
        bits = torch.arange(65536, device="cuda", dtype=torch.int32).short()
        domain = bits.view(torch.bfloat16)
        self.assertTrue(
            torch.equal(
                table.view(torch.int16),
                torch.nn.functional.silu(domain).view(torch.int16),
            )
        )
        # 896 values times 65536 gates fill 4096 H3 rows. The last batch
        # wraps to the start so every launch uses the real projection stride.
        gate = domain.expand(896, -1).reshape(-1, 14336)
        identity = SimpleNamespace(apply=lambda x: x)
        for start in range(0, len(bits), 896):
            ids = (torch.arange(896, device="cuda") + start) % len(bits)
            value = domain[ids, None].expand(-1, len(bits)).reshape_as(gate)
            x = torch.cat((value, gate), dim=-1)
            expected = apply_swiglu_linear(identity, *x.chunk(2, -1))
            for lookup in (table, None):
                actual = _activate(x, lookup)
                self.assertTrue(
                    torch.equal(expected.view(torch.int16), actual.view(torch.int16)),
                    f"first value encoding in batch {start}, online={lookup is None}",
                )
            del expected, actual, value, x

    def test_online_without_table(self):
        from runtime.faceswap import swiglu

        self.assertTrue(swiglu.install_swiglu(self.model, online=True))
        self.assertIsNone(self.model.transformer_infer._ff.args[0])

    def test_both_gemms_rng_and_fallback(self):
        import torch
        from lightx2v.models.networks.minimax_h3.infer.transformer_infer import (
            MiniMaxH3TransformerInfer,
        )
        from runtime.faceswap import swiglu

        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
        self.assertTrue(swiglu.install_swiglu(self.model))
        self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
        self.assertTrue(torch.equal(gpu, torch.cuda.get_rng_state()))
        rng = torch.Generator(device="cuda").manual_seed(77)

        def rand(rows, width):
            return torch.randn(
                rows, width, generator=rng, device="cuda", dtype=torch.bfloat16
            )

        x = rand(37, 32)
        for width in (14336, 128):
            up, down = rand(32, 2 * width), rand(width, 32)
            weights = SimpleNamespace(
                in_proj=SimpleNamespace(apply=lambda x, w=up: x @ w),
                out_proj=SimpleNamespace(apply=lambda x, w=down: x @ w),
            )
            expected = MiniMaxH3TransformerInfer._ff(weights, x)
            actual = self.model.transformer_infer._ff(weights, x)
            self.assertTrue(
                torch.equal(expected.view(torch.int16), actual.view(torch.int16))
            )

    def test_unsupported_or_failed_checks_keep_native(self):
        from runtime.faceswap import swiglu

        self.model.config["dit_quantized"] = True
        self.assertFalse(swiglu.install_swiglu(self.model))
        self.model.config.clear()
        with (
            patch.object(swiglu, "_checked_table", side_effect=ValueError("mismatch")),
            self.assertLogs(swiglu.logger, "WARNING"),
        ):
            self.assertFalse(swiglu.install_swiglu(self.model))
        self.assertNotIn("_ff", vars(self.model.transformer_infer))
