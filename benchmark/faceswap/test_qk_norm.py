# SPDX-License-Identifier: Apache-2.0
"""Check Q/K RMSNorm with the image's BF16 operators and offload weights."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TestQkNorm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen"
        search = patch.object(sys, "path", [str(root), *sys.path])
        search.start()
        cls.addClassCleanup(search.stop)
        import torch
        import triton

        if (
            torch.__version__ != "2.5.1+cu124"
            or triton.__version__ != "3.1.0"
            or torch.cuda.device_count() != 1
            or torch.cuda.get_device_capability() != (8, 9)
        ):
            raise unittest.SkipTest("requires the supported single-device image")

    def setUp(self):
        import torch
        from lightx2v.common.ops.norm.rms_norm_weight import RMSWeightNative

        def block():
            attn = SimpleNamespace(
                norm_q=RMSWeightNative(
                    "transformer_blocks.0.attn.norm_q.weight", eps=1e-5
                ),
                norm_k=RMSWeightNative(
                    "transformer_blocks.0.attn.norm_k.weight", eps=1e-5
                ),
            )
            return SimpleNamespace(attn=attn)

        layers = [block(), block(), block()]
        self.model = SimpleNamespace(
            transformer_weights=SimpleNamespace(
                blocks=layers[:1], offload_block_cuda_buffers=layers[1:]
            )
        )
        self.norms = [n for b in layers for n in (b.attn.norm_q, b.attn.norm_k)]
        self.rng = torch.Generator(device="cuda").manual_seed(904)

    def random(self, *size):
        import torch

        return torch.randn(
            *size, device="cuda", dtype=torch.bfloat16, generator=self.rng
        )

    def test_runtime_weights_and_rounding(self):
        import torch
        from runtime.faceswap.qk_norm import RMSWeightNative, install_qk_norm

        cpu = torch.get_rng_state()
        gpu = torch.cuda.get_rng_state()
        self.assertTrue(install_qk_norm(self.model))
        self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
        self.assertTrue(torch.equal(gpu, torch.cuda.get_rng_state()))
        for n, norm in zip((1, 13, 257, 10248, 16120, 21991), self.norms, strict=True):
            with self.subTest(length=n):
                self.assertIn("apply", vars(norm))
                x = self.random(n, 56, 128)
                x[0, 0, ::2] = -0.0
                for _ in range(2):
                    norm.weight = self.random(128)
                    norm.weight_diff = self.random(128)
                    native = RMSWeightNative.apply(norm, x)
                    accelerated = norm.apply(x)
                    self.assertTrue(
                        torch.equal(
                            native.view(torch.int16), accelerated.view(torch.int16)
                        )
                    )
                    del native, accelerated

    def test_reduction_ties(self):
        import torch
        from runtime.faceswap.qk_norm import install_qk_norm

        self.assertTrue(install_qk_norm(self.model))
        norm = self.norms[0]
        opts = {"device": "cuda", "dtype": torch.bfloat16}
        x = torch.zeros((1, 56, 128), **opts)
        norm.weight = torch.ones(128, **opts)
        edge = torch.tensor([1.0, 2**-4, 2**-12, 2**-12], **opts)
        x[0, 0, :4] = edge
        x[0, 1, ::32] = edge
        # Reversing warp shuffle order changes row 0. Replacing left-to-right
        # accumulation with pairwise summation within each lane changes row 1.
        self.assertEqual(norm.apply(x)[0, :2, 0].tolist(), [11.25, 11.3125])

    def test_fallback(self):
        import torch
        from runtime.faceswap import qk_norm

        with (
            patch.object(qk_norm, "_run", return_value=torch.empty(0)),
            self.assertLogs(qk_norm.logger, "WARNING"),
        ):
            self.assertFalse(qk_norm.install_qk_norm(self.model))
        self.norms[-1].eps = 1e-6
        with self.assertLogs(qk_norm.logger, "WARNING"):
            self.assertFalse(qk_norm.install_qk_norm(self.model))
        for norm in self.norms:
            self.assertNotIn("apply", vars(norm))
        self.norms[-1].eps = 1e-5
        self.assertTrue(qk_norm.install_qk_norm(self.model))
        norm = self.norms[0]
        norm.weight = self.random(128)
        x = self.random(3, 56, 128)
        with patch.object(qk_norm, "_run", side_effect=AssertionError):
            for data in (x.float(), x[:, ::2], x[:, :7].contiguous()):
                expected = qk_norm.RMSWeightNative.apply(norm, data)
                self.assertTrue(torch.equal(expected, norm.apply(data)))

    def test_fused_image_backend(self):
        import torch
        from lightx2v.common.ops.rope import TorchRealRope
        from lightx2v.models.networks.minimax_h3.infer.transformer_infer import (
            MiniMaxH3TransformerInfer,
        )
        from runtime.faceswap.offload import configure_execution

        tr = self.model.transformer_infer = SimpleNamespace(
            num_heads=56,
            head_dim=128,
            use_fused_qkv=False,
            use_fused_qkv_norm_rope=False,
        )
        weights = self.model.transformer_weights
        layers = weights.blocks + weights.offload_block_cuda_buffers
        for b in layers:
            b.attn.rope = TorchRealRope(
                layout="split_half", compute_dtype=torch.float32
            )
        opts = {"exact_qk_norm": True, "exact_rope": True, "exact_qk_rope": True}
        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
        self.assertEqual(configure_execution(self.model, opts), opts)
        self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
        self.assertTrue(torch.equal(gpu, torch.cuda.get_rng_state()))
        rope = TorchRealRope(layout="split_half", compute_dtype=torch.float32)
        for layer in layers:
            w = layer.attn
            q, k, v = (self.random(257, 56 * 128) for _ in range(3))
            w.to_q = SimpleNamespace(apply=lambda _, a=q: a)
            w.to_k = SimpleNamespace(apply=lambda _, a=k: a)
            w.to_v = SimpleNamespace(apply=lambda _, a=v: a)
            q[0].zero_()
            k[0].fill_(-0.0)
            angles = torch.randn(257, 96, device="cuda", generator=self.rng) * 1000
            freqs = (angles.cos(), angles.sin())
            for _ in range(2):
                w.norm_q.weight = self.random(128)
                w.norm_k.weight = self.random(128)
                expected = [
                    rope.apply_single(
                        torch.nn.functional.rms_norm(
                            t.view(-1, 56, 128), (128,), n.weight, 1e-5
                        ),
                        freqs,
                        rotary_dim=96,
                    )
                    for t, n in ((q, w.norm_q), (k, w.norm_k))
                ]
                with patch("runtime.faceswap.qk_norm._run", side_effect=AssertionError):
                    a, b, c = MiniMaxH3TransformerInfer._prepare_qkv(tr, w, None, freqs)
                self.assertEqual(c.data_ptr(), v.data_ptr())
                for got, want in zip((a, b), expected, strict=True):
                    self.assertTrue(
                        torch.equal(got.view(torch.int16), want.view(torch.int16))
                    )
            for unsupported in (
                None,
                (angles, angles[:, :48]),
                (angles.half(), angles),
            ):
                self.assertIsNone(
                    tr.qkv_norm_rope.apply(
                        q, k, v, w.norm_q, w.norm_k, w.rope, unsupported
                    )
                )

    def test_failed_fused_check_keeps_split_kernels(self):
        from runtime.faceswap import qk_rope

        tr = self.model.transformer_infer = SimpleNamespace(
            num_heads=56, head_dim=128, use_fused_qkv_norm_rope=False
        )
        with (
            patch.object(qk_rope, "_check", side_effect=ValueError("mismatch")),
            self.assertLogs(qk_rope.logger, "WARNING"),
        ):
            self.assertFalse(qk_rope.install_qk_rope(self.model))
        self.assertFalse(tr.use_fused_qkv_norm_rope)
        self.assertNotIn("qkv_norm_rope", vars(tr))
