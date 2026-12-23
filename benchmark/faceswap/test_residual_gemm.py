# SPDX-License-Identifier: Apache-2.0
"""SM89 residual GEMM dispatch, short attention, and pending FFN fallback."""

import importlib.util
import sys
import unittest
from functools import partial
from pathlib import Path
from types import MethodType
from types import SimpleNamespace as NS
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the H3 image")
class TestResidualGemm(unittest.TestCase):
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
        from runtime.faceswap import modulation, swiglu
        from runtime.faceswap import residual_gemm as gemm

        cls.gemm, cls.torch, cls.mod = gemm, torch, modulation
        gen = torch.Generator(device="cuda").manual_seed(105)

        def rand(n, w):
            return torch.randn(n, w, device="cuda", generator=gen, dtype=torch.bfloat16)

        def layer(k):
            layer = MMWeight("projection.weight")
            layer.weight = (rand(gemm.D, k) * 0.01).T
            return layer

        cls.attn = layer(gemm.ATTN_K)
        cls.down = layer(gemm.FFN_K)
        cls.state = rand(523, gemm.D)
        cls.table = rand(9, gemm.D * 6)
        cls.norm_weight = rand(1, gemm.D)[0]
        cls.ff = partial(swiglu._ff, swiglu._checked_table())

    def setUp(self):
        from runtime.faceswap.fused_norm import try_norm
        from runtime.faceswap.invariants import _RequestState

        g, t = self.gemm, self.torch
        # For these short matrices cuBLAS can reduce partial sums in BF16.
        # Match the Triton kernel's FP32 accumulator for the bitwise checks.
        matmul = t.backends.cuda.matmul
        self.addCleanup(
            setattr,
            matmul,
            "allow_bf16_reduced_precision_reduction",
            matmul.allow_bf16_reduced_precision_reduction,
        )
        matmul.allow_bf16_reduced_precision_reduction = False

        def attention(weights, x, pre):
            tail = x[pre.start :]
            return weights.to_out.apply(t.nn.functional.pad(tail, (0, g.ATTN_K - g.D)))

        tr = self.tr = NS(
            hidden_size=g.D,
            tp_size=1,
            infer_dtype=t.bfloat16,
            use_compile=False,
            _faceswap_norm=True,
            _faceswap_fused_norm=try_norm,
            _attention=MethodType(
                _RequestState.attention, NS(original_attention=attention)
            ),
            _ff=self.ff,
            block_idx=0,
        )
        tr.infer_block = MethodType(self.mod._infer_block, tr)
        self.runner = NS(
            model=NS(transformer_infer=tr),
            denoise_stats={},
            execution={"fused_residual_gemm": True},
        )
        self.pre = NS(
            start=0, adaln_indices=t.arange(len(self.state), device="cuda") % 9
        )
        norm = NS(_get_actual_weight=lambda: self.norm_weight)

        def up(x):
            return x.repeat(1, 6)[:, : 2 * g.FFN_K].contiguous()

        self.weights = NS(
            norm1=norm,
            norm2=norm,
            attn=NS(calculate=object(), to_out=self.attn),
            ff=NS(in_proj=NS(apply=up), out_proj=self.down),
        )

    def run_block(self, x=None):
        return self.tr.infer_block(
            self.weights, self.state if x is None else x, self.pre, self.table
        )

    def test_only_one_residual_with_last_suffix(self):
        t = self.torch
        self.pre.start = 129
        with t.no_grad():
            ref = self.run_block()
            rng = t.cuda.get_rng_state()
            with self.gemm.residual_gemm_scope(self.runner):
                out = self.run_block()
        self.assertTrue(t.equal(ref.view(t.int16), out.view(t.int16)))
        self.assertTrue(t.equal(out[:129], self.state[:129]))
        self.assertTrue(t.equal(rng, t.cuda.get_rng_state()))
        stats = self.runner.denoise_stats["fused_residual_gemm"]
        self.assertEqual(
            (stats["attn_calls"], stats["ffn_calls"], stats["checks"]), (1, 1, 2)
        )
        self.assertNotIn("fallback", stats)
        self.assertNotIn("_faceswap_residual_gemm", vars(self.tr))
        for layer in (self.attn, self.down):
            self.assertNotIn("apply", vars(layer))

    def test_chain_fallback_and_restore(self):
        t = self.torch
        self.tr._faceswap_chain = (1, {"cross_block_hits": 0})

        def both():
            self.tr.block_idx = 0
            prev = self.run_block()
            self.tr.block_idx = 1
            return self.run_block(prev)

        with t.no_grad():
            expected = both()
            self.assertEqual(self.tr._faceswap_chain[1]["cross_block_hits"], 1)
            with self.gemm.residual_gemm_scope(self.runner):
                self.assertTrue(t.equal(both(), expected))
                self.assertEqual(self.tr._faceswap_chain[1]["cross_block_hits"], 1)
                with patch.object(
                    self.down, "apply", wraps=self.down.apply
                ) as original:
                    self.assertTrue(t.equal(both(), expected))
                    self.assertEqual(original.call_count, 2)
                self.assertEqual(self.tr._faceswap_chain[1]["cross_block_hits"], 2)
        stats = self.runner.denoise_stats["fused_residual_gemm"]
        self.assertEqual(
            (stats["attn_calls"], stats["ffn_calls"], stats["fallbacks"]), (4, 2, 2)
        )

    def test_default_and_self_check_failure(self):
        with (
            patch.dict(self.runner.execution, fused_residual_gemm=False),
            self.gemm.residual_gemm_scope(self.runner),
        ):
            self.assertNotIn("_faceswap_residual_gemm", vars(self.tr))
        self.assertEqual(self.runner.denoise_stats, {})
        with self.torch.no_grad():
            expected = self.run_block()
            with (
                self.assertRaisesRegex(RuntimeError, "stop"),
                self.assertLogs(self.gemm.logger, "WARNING"),
                patch.object(
                    self.gemm, "_check", side_effect=ValueError("mismatch")
                ) as check,
                self.gemm.residual_gemm_scope(self.runner),
            ):
                self.assertTrue(self.torch.equal(self.run_block(), expected))
                check.assert_called_once()
                raise RuntimeError("stop")
        stats = self.runner.denoise_stats["fused_residual_gemm"]
        self.assertEqual(stats["fallback"], "self_check")
        self.assertEqual(stats["calls"], 0)
        self.assertNotIn("_faceswap_residual_gemm", vars(self.tr))
