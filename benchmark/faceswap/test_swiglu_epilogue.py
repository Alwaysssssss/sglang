# SPDX-License-Identifier: Apache-2.0
"""H3 BF16 SwiGLU epilogue checks on an SM89 model worker."""

import importlib.util
import sys
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TestSwiGLUEpilogue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen"
        search = patch.object(sys, "path", [str(root), *sys.path])
        search.start()
        cls.addClassCleanup(search.stop)
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            8,
            9,
        ):
            raise unittest.SkipTest("requires SM89")
        from lightx2v.common.ops.mm.mm_weight import MMWeight
        from runtime.faceswap import swiglu_epilogue as ep

        cls.ep = ep
        cls.torch = torch
        cls.up = MMWeight("up.weight")
        gen = torch.Generator(device="cuda").manual_seed(105)
        cls.up.weight = torch.randn(
            (2 * ep.F, ep.D), device="cuda", dtype=torch.bfloat16, generator=gen
        ).T

    def setUp(self):
        from runtime.faceswap import swiglu

        tr = SimpleNamespace(
            use_compile=False, tp_size=1, infer_dtype=self.torch.bfloat16
        )
        self.tr = tr
        self.runner = SimpleNamespace(
            model=SimpleNamespace(transformer_infer=tr, config={}),
            denoise_stats={"rows": 127711},
            execution={},
        )
        self.assertTrue(swiglu.install_swiglu(self.runner.model))
        self.original = tr._ff
        self.weights = SimpleNamespace(
            in_proj=self.up, out_proj=SimpleNamespace(apply=lambda x: x)
        )

    def test_bounds_and_guards(self):
        scope = self.ep.epilogue_scope
        self.runner.denoise_stats["rows"] = 98303
        with scope(self.runner):
            self.assertIs(self.tr._ff, self.original)
        self.runner.denoise_stats["rows"] = 98304
        with (
            patch.object(self.torch.cuda, "get_device_capability", return_value=(9, 0)),
            scope(self.runner),
        ):
            self.assertIs(self.tr._ff, self.original)
            self.assertEqual(
                self.runner.denoise_stats["ffn_epilogue"]["fallback"], "architecture"
            )
        self.tr._ff = partial(self.original.func, None)
        online = self.tr._ff
        with scope(self.runner):
            self.assertIs(self.tr._ff, online)
            self.assertEqual(
                self.runner.denoise_stats["ffn_epilogue"]["fallback"],
                "table_unavailable",
            )
        self.tr._ff = lambda w, x: x
        custom = self.tr._ff
        with scope(self.runner):
            self.assertIs(self.tr._ff, custom)
            self.assertEqual(
                self.runner.denoise_stats["ffn_epilogue"]["fallback"],
                "swiglu_unavailable",
            )

    def test_invalid_options(self):
        for field, values in (
            ("ffn_epilogue_tile_rows", [-1, 1024, 32001, 65537, 32000.0, False]),
            ("ffn_epilogue_min_rows", [0, 16383, 98305, 32768.0, False]),
            ("ffn_epilogue_tuned", [0, 1, "false", None]),
            ("ffn_epilogue_mid", [0, 1, "false", None]),
        ):
            for value in values:
                with (
                    self.subTest(field=field, value=value),
                    patch.dict(self.runner.execution, {field: value}),
                    self.assertRaises(ValueError),
                    self.ep.epilogue_scope(self.runner),
                ):
                    self.fail("invalid FFN option accepted")
        self.assertIs(self.tr._ff, self.original)

    def test_tuning_respects_long_only_tiling(self):
        ep = self.ep
        self.assertEqual(ep.tuned_config(127711, 16384), ep.CONFIG)
        self.assertEqual(ep.tuned_config(127711, 32000), ep.tuned_config(32000))
        self.assertEqual(ep.tuned_config(62838, 16384), ep.tuned_config(62838))
        self.assertEqual(ep.tuned_config(15852, 32000), ep.CONFIG)

    def test_mid_rows_enable_only_measured_lengths_and_suffix(self):
        ep, torch = self.ep, self.torch
        for n in (21991, 24575, 32768, 33739):
            self.assertIsNone(ep.mid_config(n))
        for n in (24576, 27867, 32767):
            self.assertEqual(ep.mid_config(n), (*ep.CONFIG[:-1], 48))
        self.runner.execution["ffn_epilogue_mid"] = True
        self.runner.denoise_stats["rows"] = 21991
        with ep.epilogue_scope(self.runner):
            self.assertIs(self.original, self.tr._ff)

        # The full sequence falls below the default 98,304-row gate, but
        # the final target-only suffix can still select the mid-length path.
        self.runner.denoise_stats["rows"] = 57231
        x = self.up.weight.new_zeros((27867, ep.D))
        x.diagonal().fill_(1)
        with torch.no_grad(), ep.epilogue_scope(self.runner):
            ref = self.original(self.weights, x)
            out = self.tr._ff(self.weights, x)
            self.assertTrue(torch.equal(ref.view(torch.int16), out.view(torch.int16)))
            self.tr._ff(self.weights, x[:21991])
        stats = self.runner.denoise_stats["ffn_epilogue"]
        self.assertEqual(stats["calls"], 1)
        self.assertEqual(stats["mid_calls"], 1)
        self.assertEqual(stats["tuned_calls"], 0)
        self.assertNotIn("fallback", stats)
        self.assertIs(self.tr._ff, self.original)

    def test_tuning_preserves_projection_and_rechecks_short_suffix(self):
        ep, torch = self.ep, self.torch
        self.runner.execution.update(
            ffn_epilogue_min_rows=16384, ffn_epilogue_tuned=True
        )
        for n in (32000, 33739, 62838, 127711, 131072):
            self.assertEqual(ep.tuned_config(n), (*ep.CONFIG[:-1], 48))
        for n in (16384, 31999, 131073):
            self.assertEqual(ep.tuned_config(n), ep.CONFIG)
        gen = torch.Generator(device="cuda").manual_seed(985)
        x = torch.randn(
            (33739, ep.D), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        with (
            torch.no_grad(),
            patch.object(ep, "_check", wraps=ep._check) as check,
            ep.epilogue_scope(self.runner),
        ):
            expected = ep.fused_up(x, self.up.weight.T, self.original.args[0])
            actual = self.tr._ff(self.weights, x)
            self.assertTrue(
                torch.equal(expected.view(torch.int16), actual.view(torch.int16))
            )
            for _ in range(2):
                self.tr._ff(self.weights, x[:16389])
            self.assertEqual(
                [call.args[-1] for call in check.call_args_list],
                [ep.tuned_config(len(x)), ep.CONFIG],
            )
        stats = self.runner.denoise_stats["ffn_epilogue"]
        self.assertEqual(stats["calls"], 3)
        self.assertEqual(stats["tuned_calls"], 1)
        self.assertTrue(stats["tuned"])
        self.assertIs(self.tr._ff, self.original)

    def test_tuning_uses_fixed_tile_size_including_tail(self):
        from lightx2v.common.ops.mm.mm_weight import MMWeight

        ep, torch = self.ep, self.torch
        self.runner.execution.update(
            ffn_epilogue_min_rows=16384, ffn_epilogue_tuned=True
        )
        down = self.weights.out_proj = MMWeight("down.weight")
        down.weight = self.up.weight.new_zeros((ep.D, ep.F)).T
        x = self.up.weight.new_ones((32771, ep.D))
        for tile in (16384, 32000):
            with (
                self.subTest(tile=tile),
                patch.dict(self.runner.execution, ffn_epilogue_tile_rows=tile),
                torch.no_grad(),
                patch.object(ep, "LONG_ROWS", 16384),
                patch.object(ep, "fused_up", wraps=ep.fused_up) as fused,
                ep.epilogue_scope(self.runner),
            ):
                self.tr._ff(self.weights, x)
                lengths = [tile] * (len(x) // tile) + [len(x) % tile]
                calls = fused.call_args_list[-len(lengths) :]
                self.assertEqual([len(c.args[0]) for c in calls], lengths)
                for call in calls:
                    self.assertEqual(call.args[3], ep.tuned_config(tile))
                stats = self.runner.denoise_stats["ffn_epilogue"]
                self.assertEqual(stats["tiled_calls"], 1)
                self.assertEqual(stats["tuned_calls"], int(tile == 32000))

    def test_fixed_tiles_keep_complete_down_projection_and_tail(self):
        from lightx2v.common.ops.mm.mm_weight import MMWeight

        ep, torch = self.ep, self.torch
        self.runner.execution.update(
            ffn_epilogue_min_rows=16384, ffn_epilogue_tile_rows=4096
        )
        down = self.weights.out_proj = MMWeight("down.weight")
        down.weight = self.up.weight.new_zeros((ep.D, ep.F)).T
        down.weight.diagonal().fill_(1)
        x = self.up.weight.new_zeros((16389, ep.D))
        # Vary the input rows, including the five-row tail.
        x[:, 0] = torch.arange(len(x), device=x.device) % 127 + 1
        with (
            torch.no_grad(),
            # Exercise the long-only branch without a full 98K-row reference.
            patch.object(ep, "LONG_ROWS", 16384),
            patch.object(ep, "fused_up", wraps=ep.fused_up) as fused,
            ep.epilogue_scope(self.runner),
        ):
            reference = self.original(self.weights, x)
            actual = self.tr._ff(self.weights, x)
            stats = self.runner.denoise_stats["ffn_epilogue"]
            self.assertTrue(torch.equal(reference, actual))
            self.assertEqual(stats["calls"], 1)
            self.assertEqual(stats["tiled_calls"], 1)
            self.assertFalse(stats["tuned"])
            self.assertEqual(stats["tuned_calls"], 0)
            self.assertEqual(stats["tile_rows"], 4096)
            self.assertEqual(
                [len(c.args[0]) for c in fused.call_args_list[-5:]], [4096] * 4 + [5]
            )
            self.tr._ff(self.weights, x[:17])
            self.assertEqual(stats["calls"], 1)
            self.assertNotIn("fallback", stats)
        self.assertIs(self.tr._ff, self.original)

    def test_custom_down_projection_keeps_original(self):
        self.runner.execution.update(
            ffn_epilogue_min_rows=16384, ffn_epilogue_tile_rows=4096
        )
        x = self.up.weight.new_ones((16384, self.ep.D))
        with (
            self.torch.no_grad(),
            patch.object(self.ep, "LONG_ROWS", 16384),
            patch.object(
                self.weights.out_proj, "apply", wraps=self.weights.out_proj.apply
            ) as apply,
            self.ep.epilogue_scope(self.runner),
        ):
            self.tr._ff(self.weights, x)
            apply.assert_called_once()
        stats = self.runner.denoise_stats["ffn_epilogue"]
        self.assertEqual(stats["fallback"], "projection")
        self.assertEqual(stats["tiled_calls"], 0)

    def test_tail_and_request_restore(self):
        torch = self.torch
        # More than one CTA group and an incomplete tail.
        self.runner.execution.update(
            ffn_epilogue_min_rows=16384, ffn_epilogue_tile_rows=4096
        )
        self.runner.denoise_stats["rows"] = 16387
        x = self.up.weight.new_zeros((16387, self.ep.D))
        x.diagonal().fill_(1)
        gpu_rng = torch.cuda.get_rng_state()
        with (
            self.assertRaisesRegex(RuntimeError, "stop"),
            torch.no_grad(),
            self.ep.epilogue_scope(self.runner),
        ):
            # Last-block short queries must retain the original FFN.
            self.assertIsNot(self.tr._ff, self.original)
            self.tr._ff(self.weights, x[:7])
            stats = self.runner.denoise_stats["ffn_epilogue"]
            self.assertEqual(stats["calls"], 0)
            expected = self.original(self.weights, x)
            actual = self.tr._ff(self.weights, x)
            self.assertTrue(
                torch.equal(expected.view(torch.int16), actual.view(torch.int16))
            )
            self.assertEqual(stats["calls"], 1)
            self.assertEqual(stats["tiled_calls"], 0)
            self.assertTrue(stats["checked"])
            self.assertEqual(stats["max_rows"], len(x))
            self.assertTrue(stats["lookup_table"])
            self.assertNotIn("fallback", stats)
            raise RuntimeError("stop")
        self.assertIs(self.tr._ff, self.original)
        self.assertTrue(torch.equal(gpu_rng, torch.cuda.get_rng_state()))

    def test_failed_check_keeps_original(self):
        from runtime.faceswap import swiglu_epilogue as ep

        self.runner.execution["ffn_epilogue_min_rows"] = 16384
        x = self.up.weight.new_ones((16384, ep.D))
        with (
            self.torch.no_grad(),
            self.assertLogs(ep.logger, "WARNING"),
            patch.object(ep, "_check", side_effect=ValueError("mismatch")) as check,
            ep.epilogue_scope(self.runner),
        ):
            for _ in range(2):
                expected = self.original(self.weights, x)
                self.assertTrue(
                    self.torch.equal(self.tr._ff(self.weights, x), expected)
                )
            check.assert_called_once()
        stats = self.runner.denoise_stats["ffn_epilogue"]
        self.assertEqual(stats["fallback"], "self_check")
        self.assertEqual(stats["calls"], 0)
        self.assertIs(self.tr._ff, self.original)

    def test_custom_projection_never_bypassed(self):
        self.runner.execution["ffn_epilogue_min_rows"] = 16384
        x = self.up.weight.new_ones((16384, self.ep.D))
        with (
            self.torch.no_grad(),
            patch.object(self.up, "apply", wraps=self.up.apply) as apply,
            self.ep.epilogue_scope(self.runner),
        ):
            self.tr._ff(self.weights, x)
            apply.assert_called_once()
        self.assertEqual(
            self.runner.denoise_stats["ffn_epilogue"]["fallback"], "projection"
        )
