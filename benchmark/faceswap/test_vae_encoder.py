# SPDX-License-Identifier: Apache-2.0
"""Check the actual VAE encoder layer boundaries, including native fallbacks."""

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
class TestVAEEncoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires CUDA")

    def test_padding_is_bitwise_even_for_odd_rectangles_and_signed_zero(self):
        import torch
        import torch.nn.functional as F
        from runtime.faceswap.vae_encoder import _pad

        for shape in ((1, 3, 1, 2, 2), (2, 5, 9, 63, 93), (1, 2, 17, 256, 256)):
            x = torch.randn(shape, device="cuda", dtype=torch.float16)
            x.flatten()[::3] = -0.0
            native = F.pad(
                F.pad(x, (1, 1, 1, 1, 0, 0), mode="reflect"), (0, 0, 0, 0, 2, 0)
            )
            actual = _pad(x)
            self.assertEqual(actual.stride(), native.stride())
            self.assertTrue(
                torch.equal(actual.view(torch.int16), native.view(torch.int16))
            )

    def test_down_blocks_keep_convolution_and_norm_rounding(self):
        import torch
        from runtime.faceswap import vae_encoder as vae

        conv = (
            vae.MiniMaxH3VideoCausalConv3d(
                32, 32, 3, spatial_padding=1, temporal_padding=2
            )
            .cuda()
            .half()
        )
        norm = vae.MiniMaxH3VideoGroupNorm(8, 32, eps=1e-6).cuda()
        skip = vae.MiniMaxH3VideoCausalConv3d(32, 64, 1)
        video = SimpleNamespace(
            encoder=SimpleNamespace(
                down_blocks=torch.nn.ModuleList([conv, norm, skip])
            ),
            sensitive_layer_dtype=torch.float32,
            _use_channels_last_encoder_input=False,
            encode_parallel=False,
        )
        self.assertEqual(vae.install_vae_encoder(video), {"pad": 1, "norm": 1})
        self.assertNotIn("forward", vars(skip))
        with torch.no_grad():
            for frames in (1, 5, 17):
                x = torch.randn(
                    (1, 32, frames, 32, 48), device="cuda", dtype=torch.float16
                )
                for layer in (conv, norm):
                    expected = type(layer).forward(layer, x)
                    actual = layer(x)
                    self.assertTrue(
                        torch.equal(
                            expected.view(torch.int16), actual.view(torch.int16)
                        )
                    )
            with patch.object(vae, "_pad", side_effect=AssertionError):
                view = x.transpose(-1, -2)
                self.assertTrue(torch.equal(conv(view), type(conv).forward(conv, view)))
        video._use_channels_last_encoder_input = True
        self.assertFalse(vae.install_vae_encoder(video))

    def test_residual_fusion_preserves_both_rounding_boundaries(self):
        import torch
        from runtime.faceswap import vae_encoder as vae

        for channels in (32, 64):
            block = vae.MiniMaxH3VideoResnetBlock3d(32, channels).eval().cuda()
            for layer in block.modules():
                if isinstance(layer, torch.nn.Conv3d):
                    layer.half()
            model = SimpleNamespace(
                encoder=SimpleNamespace(down_blocks=torch.nn.ModuleList([block])),
                sensitive_layer_dtype=torch.float32,
                _use_channels_last_encoder_input=False,
                encode_parallel=False,
            )
            with torch.no_grad():
                x = torch.randn((2, 32, 3, 17, 15), device="cuda", dtype=torch.float16)
                expected = block(x)
                counts = vae.install_vae_encoder(model, fused=True)
                self.assertEqual(counts, {"pad": 2, "norm": 2, "resnet": 1})
                with patch.object(vae, "_activate_pad", wraps=vae._activate_pad) as op:
                    got = block(x)
                    self.assertEqual(op.call_count, 2)
                    self.assertTrue(
                        torch.equal(expected.view(torch.int16), got.view(torch.int16))
                    )
                    view = x.transpose(-2, -1)
                    self.assertTrue(
                        torch.equal(block(view), type(block).forward(block, view))
                    )
                    self.assertEqual(op.call_count, 2)
