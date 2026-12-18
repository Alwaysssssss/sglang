# SPDX-License-Identifier: Apache-2.0
"""Native-precision MiniMax-H3 decoder boundaries and instance-local fallback."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TestVAEDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            8,
            9,
        ):
            raise unittest.SkipTest("requires SM89")
        from lightx2v.common import ops  # noqa: F401
        from runtime.faceswap import vae_decoder

        cls.vae = vae_decoder

    def setUp(self):
        import torch

        self.decoder = self.vae.MiniMaxH3VideoViTDecoder3d(num_layers=1).eval().cuda()
        for layer in self.decoder.modules():
            if type(layer) is torch.nn.Linear:
                layer.half()
        self.block = self.decoder.transformer_blocks[0]
        # The uninitialized residual gates default to zero (the identity).
        with torch.no_grad():
            self.block.scale1.fill_(0.6)
            self.block.scale2.fill_(0.9)
        self.decoder.transformer_blocks = torch.nn.ModuleList([self.block] * 36)
        self.model = SimpleNamespace(decode_parallel=False, decoder=self.decoder)

    def test_block_matches_native_on_partial_rotary_and_odd_sequences(self):
        import torch

        with torch.no_grad():
            rng = torch.cuda.get_rng_state()
            stats = self.vae.install_vae_decoder(self.model)
            self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
            self.assertTrue(stats)
            self.assertFalse(self.vae.install_vae_decoder(self.model))
            for b, n, dtype in ((1, 1797, torch.float32), (2, 53, torch.float16)):
                x = torch.randn((b, n, 2048), device="cuda")
                pos = torch.randn((b, n, 3), device="cuda")
                rotary = tuple(t.to(dtype) for t in self.decoder.rope(pos))
                ref = self.block(x, rotary)
                got = self.decoder._run_block(0, self.block, x, rotary)
                self.assertEqual(got.shape, ref.shape)
                self.assertEqual(got.dtype, ref.dtype)
                self.assertLess(((got - ref).norm() / ref.norm()).item(), 1e-3)
            self.assertEqual(stats, {"layers": 36, "calls": 2, "fallbacks": 0})

    def test_native_fallback_and_incompatible_weights(self):
        import torch

        self.block.norm1.eps = 1e-4
        self.assertFalse(self.vae.install_vae_decoder(self.model))
        self.block.norm1.eps = 1e-5
        with patch.object(self.vae, "_check", return_value=False):
            self.assertFalse(self.vae.install_vae_decoder(self.model))
        self.assertNotIn("_run_block", vars(self.decoder))
        stats = self.vae.install_vae_decoder(self.model)
        x = torch.randn((1, 41, 2048), device="cuda")
        rotary = self.decoder.rope(torch.randn((1, 41, 3), device="cuda"))
        self.assertFalse(self.vae._can_run(x, rotary))  # Gradients enabled.
        with (
            torch.no_grad(),
            patch.object(self.vae, "_forward", side_effect=AssertionError),
        ):
            for angles in (None, tuple(t[..., :32].contiguous() for t in rotary)):
                ref = self.block(x, angles)
                got = self.decoder._run_block(0, self.block, x, angles)
                self.assertTrue(torch.equal(ref, got))
            with torch.autocast("cuda"):
                self.assertFalse(self.vae._can_run(x, rotary))
            self.assertFalse(self.vae._can_run(x.expand(2, -1, -1), rotary))
        self.assertEqual(stats["fallbacks"], 2)
        self.assertEqual(stats["calls"], 0)
