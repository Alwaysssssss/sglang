# SPDX-License-Identifier: Apache-2.0
"""Opt-in E4M3 projections on the release Torch / L40S stack."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires Triton")
class TestFP8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            8,
            9,
        ):
            raise unittest.SkipTest("requires L40S")
        sysroot = Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen"
        with patch.object(sys, "path", [str(sysroot), *sys.path]):
            from runtime.faceswap import fp8
        cls.fp8 = fp8

    def test_peak_reductions_use_rounded_bf16(self):
        import torch
        from runtime.faceswap import fused_norm, swiglu

        def rand(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

        def compare(packed, ref):
            expected = self.fp8._quantize(ref)
            self.assertTrue(torch.equal(packed.scale, expected.scale))
            self.assertTrue(
                torch.equal(
                    packed.values.view(torch.uint8), expected.values.view(torch.uint8)
                )
            )

        x = rand(19, 28672)
        x[-1].mul_(50)
        table = swiglu._checked_table()
        with patch.object(swiglu, "_ROWS_PER_LAUNCH", 8):
            compare(
                swiglu._activate(x, table, quantize=self.fp8._quantize),
                swiglu._activate(x, table),
            )
        shift, gate, _, _ = rand(3, 32256).split((10752, 5376, 10752, 5376), -1)
        args = (rand(43, 5376), rand(5376), shift, torch.arange(43, device="cuda") % 3)
        for tail in ((), (rand(43, 5376), gate)):
            updated, packed = fused_norm.fused_norm(
                *args, *tail, quantize=self.fp8._quantize
            )
            actual, ref = fused_norm.fused_norm(*args, *tail)
            if tail:
                self.assertTrue(torch.equal(updated, actual))
            compare(packed, ref)

    @unittest.skipUnless(
        importlib.util.find_spec("sageattention"), "requires SageAttention"
    )
    def test_sage_v_padding_and_permutation(self):
        import torch
        from runtime.faceswap import sage_v
        from sageattention import sageattn_qk_int8_pv_fp8_cuda as original
        from sageattention.quant import per_channel_fp8

        fused = sage_v.install(original)
        self.assertIsNot(fused, original)
        for n in (64, 513, 1023, 1031):
            v = torch.randn((1, n, 56, 128), device="cuda", dtype=torch.bfloat16)
            v[0, -1, 2] = 64
            v[0, :, 3, 0] = 0
            y, s, _ = per_channel_fp8(v, tensor_layout="NHD", smooth_v=False)
            a, b = sage_v._pack(v)
            self.assertTrue(torch.equal(y.view(torch.uint8), a.view(torch.uint8)))
            self.assertTrue(torch.equal(s, b))

    def test_sage_v_fallback(self):
        import torch
        from runtime.faceswap import sage_v

        opts = {
            "tensor_layout": "NHD",
            "qk_quant_gran": "per_warp",
            "pv_accum_dtype": "fp32+fp32",
        }
        for x in (
            torch.zeros(1, 257, 56, 128),
            torch.zeros(1, 257, 8, 128, device="cuda"),
        ):
            fallback = Mock()
            y = sage_v._attention(fallback, None, None, x, x, x, **opts)
            self.assertIs(y, fallback.return_value)
            fallback.assert_called_once_with(x, x, x, **opts)

    def test_quantizer(self):
        import torch

        for x in (
            torch.zeros(67, 128, device="cuda", dtype=torch.bfloat16),
            torch.linspace(-980, 300, steps=8199, device="cuda").bfloat16(),
        ):
            a, s = self.fp8._quantize(x)
            self.assertGreater(s.item(), 0)
            ref = (x.float() / s).to(torch.float8_e4m3fn)
            self.assertTrue(torch.equal(a.view(torch.uint8), ref.view(torch.uint8)))
            self.assertTrue(a.float().isfinite().all())

    def test_logical_layer_scales_and_shared_input(self):
        import torch

        def block(size=None):
            def linear():
                m = NS(has_diff=False, has_lora_branch=False)
                if size is None:
                    m.weight_cuda_buffer = torch.empty(
                        64, 128, dtype=torch.bfloat16, device="cuda"
                    ).t()
                else:
                    m.pin_weight = torch.full(
                        (64, 128), size, dtype=torch.bfloat16, pin_memory=True
                    ).t()
                return m

            return NS(
                attn=NS(to_q=linear(), to_k=linear(), to_v=linear(), to_out=linear()),
                ff=NS(in_proj=linear(), out_proj=linear()),
            )

        def prepare(attn, x, rope):
            return [m.apply(x) for m in (attn.to_q, attn.to_k, attn.to_v)]

        tr = NS(
            infer_dtype=torch.bfloat16,
            tp_size=1,
            use_compile=False,
            use_fused_qkv=False,
            resident_blocks=NS(active=False),
            offload_manager=NS(contiguous_transfer=None),
            _prepare_qkv=prepare,
        )
        ff_src = block(2)
        ff_model = NS(
            transformer_infer=tr,
            transformer_weights=NS(
                blocks=[ff_src], offload_block_cuda_buffers=[block(), block()]
            ),
        )
        ff_report = self.fp8.install(ff_model, "ffn")
        self.assertEqual(ff_report["saved_bytes_per_block"], 2 * 64 * 128)
        self.assertIs(tr._prepare_qkv, prepare)
        self.assertEqual(ff_src.ff.in_proj.pin_weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(ff_src.attn.to_q.pin_weight.dtype, torch.bfloat16)
        self.assertNotIn("apply", vars(ff_src.attn.to_k))

        blocks = [block(1), block(2), block(4)]
        slots = [block(), block()]
        model = NS(
            transformer_infer=tr,
            transformer_weights=NS(blocks=blocks, offload_block_cuda_buffers=slots),
        )
        report = self.fp8.install(model)
        self.assertEqual(report["saved_bytes_per_block"], 6 * 64 * 128)
        x = torch.ones(37, 128, dtype=torch.bfloat16, device="cuda")
        for i in (0, 1, 2, 0):
            tr.block_idx = i
            slot = slots[i % 2]
            for dst, src in zip(
                self.fp8._projections(slot),
                self.fp8._projections(blocks[i]),
                strict=True,
            ):
                dst.weight = dst.weight_cuda_buffer.copy_(
                    src.pin_weight, non_blocking=True
                )
            with patch.object(self.fp8, "_quantize", wraps=self.fp8._quantize) as quant:
                q, k, v = tr._prepare_qkv(slot.attn, x, None)
                self.assertEqual(quant.call_count, 1)
            expect = torch.full_like(q, 128 * (2**i))
            torch.testing.assert_close(q, expect, atol=0, rtol=0.05)
            for result in (k, v, slot.ff.in_proj.apply(x)):
                self.assertTrue(torch.equal(q, result))
