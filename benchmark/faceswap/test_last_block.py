# SPDX-License-Identifier: Apache-2.0
"""Check the final H3 layer with an unsharded CPU attention stand-in."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import MethodType
from types import SimpleNamespace as NS
from unittest.mock import patch


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
    "requires torch and triton",
)
class LastBlockTest(unittest.TestCase):
    def setUp(self):
        import torch

        root = Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen"
        with patch.object(sys, "path", [str(root), *sys.path]):
            from runtime.faceswap.modulation import _infer_block

        self.calls = []

        def attention(q, k, v, cq, ck, nq, nk, **kwargs):
            self.assertEqual(cq.tolist(), [0, nq])
            self.assertEqual(ck.tolist(), [0, nk])
            self.assertEqual((len(q), len(k), len(v)), (nq, nk, nk))
            self.calls.append((nq, nk))
            return q + k.mean(0) + v.mean(0)

        # Avoid importing the image's device bootstrap on CPU-only runners.
        spec = importlib.util.spec_from_file_location(
            "runtime.faceswap._test_invariants",
            root / "runtime/faceswap/invariants.py",
        )
        self.module = importlib.util.module_from_spec(spec)
        mocks = {
            "lightx2v.common.ops.attn.flash_attn": NS(
                FlashAttn2Weight=object, flash_attn_varlen_func_v2=attention
            ),
            "lightx2v.utils.envs": NS(GET_DTYPE=lambda: torch.float32),
        }
        with patch.dict(sys.modules, mocks):
            spec.loader.exec_module(self.module)

        self.layout = NS(
            sequence_length=300,
            audio_indices=torch.tensor([1, 2, 160, 161]),
            video_indices=torch.cat((torch.arange(3, 160), torch.arange(162, 300))),
            num_condition_audio_rows=2,
            num_condition_video_rows=157,
        )
        self.pre = NS(
            video_indices=self.layout.video_indices,
            audio_indices=self.layout.audio_indices,
            sequence_parallel_state=None,
            rotary_emb=None,
            adaln_indices=torch.arange(300) % 3,
        )
        self.ff_lengths = []
        self.out_lengths = []

        def ff(weights, x):
            self.ff_lengths.append(len(x))
            return x.square()

        def project(x):
            self.out_lengths.append(len(x))
            return x * 0.25

        # _attention is normally a class method, shadowed for one request.
        class Transformer(NS):
            _attention = None

        self.tr = Transformer(
            hidden_size=8,
            infer_dtype=torch.float32,
            _faceswap_norm=False,
            _prepare_qkv=lambda weights, x, rope: (x, x, x),
            _ff=ff,
        )
        self.tr.infer_block = MethodType(_infer_block, self.tr)
        self.model = NS(
            pre_infer=NS(scheduler=NS(layout_cpu=self.layout, layout=self.layout)),
            transformer_infer=self.tr,
            transformer_weights=NS(blocks=[object(), object()]),
            _faceswap_invariants=True,
        )
        norm = NS(apply=lambda x: x)
        self.weights = NS(
            norm1=norm,
            norm2=norm,
            attn=NS(calculate=object(), to_out=NS(apply=project)),
            ff=None,
        )
        gen = torch.Generator().manual_seed(517)
        self.x = torch.randn(300, 8, generator=gen)
        self.table = torch.randn(3, 48, generator=gen)

    def block(self, index):
        self.tr.block_idx = index
        return self.tr.infer_block(self.weights, self.x, self.pre, self.table)

    def test_targets_and_repeated_steps(self):
        import torch

        with self.module.reuse_invariants(self.model) as stats:
            expected = self.block(1)
            self.assertEqual(stats["last_block_hits"], 0)
        self.model._faceswap_last_block = True
        with self.module.reuse_invariants(self.model) as stats:
            for _ in range(2):
                self.assertTrue(torch.equal(self.block(0), expected))
                out = self.block(1)
                self.assertTrue(torch.equal(out[:160], self.x[:160]))
                self.assertTrue(torch.equal(out[160:], expected[160:]))
            self.assertEqual(stats["last_block_hits"], 2)
            self.assertEqual(stats["last_block_rows"], 140)
            self.assertEqual(stats["last_block_skipped_rows"], 160)
        sizes = [300, 300, 140, 300, 140]
        self.assertEqual(self.calls, [(n, 300) for n in sizes])
        self.assertEqual(self.ff_lengths, sizes)
        self.assertEqual(self.out_lengths, sizes)
        self.assertNotIn("_attention", vars(self.tr))

    def test_online_keeps_native_inputs_and_rebuilds_lengths(self):
        import torch

        self.model.config = {"model_variant": "ref2av", "attn_type": "flash_attn2"}
        with self.module.reuse_invariants(self.model):
            expected = self.block(1)
        self.model._faceswap_last_block = True
        with self.module.online_attention(self.model) as stats:
            self.assertNotIn("prepare_inputs", vars(self.model.pre_infer))
            for _ in range(3):
                self.assertTrue(torch.equal(self.block(0), expected))
                self.assertTrue(torch.equal(self.block(1)[160:], expected[160:]))
            self.assertEqual(stats["last_block_hits"], 3)
            self.assertEqual(stats["seqlens_builds"], 6)
            self.assertEqual(stats["seqlens_hits"], 0)
        self.assertNotIn("_attention", vars(self.tr))
        with self.assertRaises(RuntimeError), self.module.online_attention(self.model):
            raise RuntimeError("cancelled")
        self.assertNotIn("_attention", vars(self.tr))

    def test_cross_block_residual_and_fallback(self):
        import torch

        self.model._faceswap_last_block = True

        def stack():
            first = self.block(0)
            self.tr.block_idx = 1
            # Vary the second layer's table to detect incorrect gate lookups.
            return self.tr.infer_block(
                self.weights, first, self.pre, self.table.roll(1, 0)
            )

        with self.module.reuse_invariants(self.model):
            expected = stack()
        self.model._faceswap_cross_block = True

        def fused(x, norm, table, rows, residual=None, gate=None):
            if residual is not None:
                x = residual + gate[rows] * x
            shift, scale = table.chunk(2, dim=-1)
            return x, norm.apply(x) * (1 + scale[rows]) + shift[rows]

        for hook, hits in ((fused, 1), (lambda *args: None, 0)):
            self.tr._faceswap_fused_norm = hook
            with self.module.reuse_invariants(self.model) as stats:
                self.assertTrue(torch.equal(expected, stack()))
                self.assertTrue(torch.equal(expected, stack()))
                self.assertEqual(stats["last_block_hits"], 2)
                self.assertEqual(stats["cross_block_hits"], 2 * hits)
            self.assertNotIn("_faceswap_chain", vars(self.tr))
        with self.assertRaises(RuntimeError), self.module.reuse_invariants(self.model):
            self.block(0)
            raise RuntimeError("cancelled")
        self.assertNotIn("_faceswap_chain", vars(self.tr))

    def test_sage_only_for_equal_lengths(self):
        calls = []

        def sage(q, k, v, **kwargs):
            calls.append((q.shape, kwargs))
            return q + k + v

        self.model._faceswap_sage = sage
        self.model._faceswap_last_block = True
        with (
            patch("torch.cuda.current_stream") as current,
            patch("torch.cuda.default_stream") as default,
            patch("torch.cuda.stream"),
            self.module.reuse_invariants(self.model) as stats,
        ):
            self.block(0)
            self.block(1)
            self.assertEqual(default.return_value.wait_stream.call_count, 2)
            default.return_value.wait_stream.assert_called_with(current.return_value)
            current.return_value.wait_stream.assert_called_once_with(
                default.return_value
            )
            self.assertEqual(stats["sage_hits"], 1)
            self.assertEqual(stats["last_block_hits"], 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], (1, 300, 8))
        self.assertEqual(calls[0][1]["tensor_layout"], "NHD")
        self.assertEqual(calls[0][1]["pv_accum_dtype"], "fp16+fp32")
        self.assertEqual(self.calls, [(140, 300)])

    def test_sage_offload_stream(self):
        import torch

        if (
            not torch.cuda.is_available()
            or torch.cuda.get_device_capability() != (8, 9)
            or not importlib.util.find_spec("sageattention")
        ):
            self.skipTest("requires SageAttention on L40S")
        import sageattention as sa

        default = torch.cuda.default_stream()
        worker = torch.cuda.Stream()
        with torch.cuda.stream(default):
            q, k, v = torch.randn(3, 1024, 56, 128, device="cuda", dtype=torch.bfloat16)
        for kernel, accum in (
            (sa.sageattn_qk_int8_pv_fp16_cuda, "fp16+fp32"),
            (sa.sageattn_qk_int8_pv_fp16_cuda, "fp32"),
            (sa.sageattn_qk_int8_pv_fp8_cuda, "fp32+fp32"),
        ):
            with self.subTest(accum=accum):
                with torch.cuda.stream(default):
                    ref = kernel(
                        q[None],
                        k[None],
                        v[None],
                        tensor_layout="NHD",
                        qk_quant_gran="per_warp",
                        pv_accum_dtype=accum,
                    )
                worker.wait_stream(default)
                with torch.cuda.stream(worker):
                    out = self.module._sage_on_default_stream(
                        kernel, q.clone(), k.clone(), v.clone(), accum, torch.clone
                    )
                torch.cuda.current_stream().wait_stream(worker)
                self.assertTrue(out.isfinite().all())
                torch.testing.assert_close(out, ref, atol=0, rtol=0)

    def test_noncontiguous_targets_use_full_block(self):
        self.model._faceswap_last_block = True
        self.layout.audio_indices[-1] = 42
        with self.module.reuse_invariants(self.model) as stats:
            self.block(1)
            self.assertEqual(stats["last_block_hits"], 0)
        self.assertEqual(self.calls, [(300, 300)])
        self.assertEqual(self.ff_lengths, [300])

    def test_native_block_does_not_shorten_attention(self):
        self.model._faceswap_last_block = True
        self.tr.infer_block = lambda *args: None
        self.assertIsNone(self.module._target_start(self.model))
