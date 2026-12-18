# SPDX-License-Identifier: Apache-2.0
"""Check partial RoPE against TorchRealRope at the actual H3 packed lengths."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TestRotary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen"
        search = patch.object(sys, "path", [str(root), *sys.path])
        search.start()
        cls.addClassCleanup(search.stop)
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires L40S CUDA")

    def setUp(self):
        import torch
        from lightx2v.common.ops.rope import TorchRealRope

        def block():
            rope = TorchRealRope(layout="split_half", compute_dtype=torch.float32)
            return SimpleNamespace(attn=SimpleNamespace(rope=rope))

        self.reference = block().attn.rope
        self.weights = SimpleNamespace(
            blocks=[block(), block()],
            offload_block_cuda_buffers=[block(), block()],
        )
        self.model = SimpleNamespace(transformer_weights=self.weights)
        self.layers = self.weights.blocks + self.weights.offload_block_cuda_buffers
        self.rng = torch.Generator(device="cuda").manual_seed(1204)

    def test_bf16_bits(self):
        import torch
        from runtime.faceswap.rotary import install_rotary

        cpu = torch.get_rng_state()
        gpu = torch.cuda.get_rng_state()
        self.assertTrue(install_rotary(self.model))
        self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
        self.assertTrue(torch.equal(gpu, torch.cuda.get_rng_state()))
        for b in self.layers:
            self.assertIn("apply_single", vars(b.attn.rope))
        for n, b in zip((1, 10248, 16120, 21991), self.layers, strict=True):
            with self.subTest(length=n):
                x = torch.randn(
                    n, 56, 128, device="cuda", generator=self.rng, dtype=torch.bfloat16
                )
                x[0, 0, ::2] = -0.0
                x[0, 1].zero_()
                x[0, 2].fill_(-0.0)
                angles = torch.randn(n, 96, device="cuda", generator=self.rng) * 5000
                freqs = angles.cos(), angles.sin()
                expected = self.reference.apply_single(x, freqs, rotary_dim=96)
                actual = b.attn.rope.apply_single(x, freqs, rotary_dim=96)
                self.assertTrue(
                    torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                )
                del expected, actual, x

    def test_unsupported_shape_or_dtype_falls_back(self):
        import torch
        from runtime.faceswap import rotary

        self.assertTrue(rotary.install_rotary(self.model))
        rope = self.layers[-1].attn.rope
        x = torch.randn(3, 56, 128, device="cuda", generator=self.rng)
        angles = torch.randn(3, 96, device="cuda", generator=self.rng)
        freqs = angles.cos(), angles.sin()
        with patch.object(rotary, "_rotary", None):
            for data in (x, x.bfloat16()[:, ::2], x.bfloat16()[:, :32].contiguous()):
                expected = self.reference.apply_single(data, freqs, rotary_dim=96)
                actual = rope.apply_single(data, freqs, rotary_dim=96)
                self.assertTrue(torch.equal(actual, expected))

    def test_failed_startup_keeps_all_original_methods(self):
        import torch
        from runtime.faceswap import rotary

        with (
            patch.object(rotary, "_apply_single", return_value=torch.zeros(1)),
            self.assertLogs(rotary.logger, "WARNING"),
        ):
            self.assertFalse(rotary.install_rotary(self.model))
        self.layers[-1].attn.rope.layout = "interleaved"
        with self.assertLogs(rotary.logger, "WARNING"):
            self.assertFalse(rotary.install_rotary(self.model))
        for b in self.layers:
            self.assertNotIn("apply_single", vars(b.attn.rope))
