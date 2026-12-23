# SPDX-License-Identifier: Apache-2.0
"""Exercise the single-device H3 target projections at checkpoint widths."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TestTargetOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen"
        search = patch.object(sys, "path", [str(root), *sys.path])
        search.start()
        cls.addClassCleanup(search.stop)
        import torch

        if (
            torch.__version__ != "2.5.1+cu124"
            or torch.cuda.device_count() != 1
            or torch.cuda.get_device_capability() != (8, 9)
        ):
            raise unittest.SkipTest("requires the supported single-device image")

    def setUp(self):
        import torch
        from lightx2v.models.networks.minimax_h3.infer.post_infer import (
            MiniMaxH3PostInfer,
        )
        from lightx2v.models.networks.minimax_h3.infer.transformer_infer import (
            MiniMaxH3TransformerInfer,
        )
        from runtime.faceswap import fused_norm, qk_rope
        from runtime.faceswap.target_output import TargetOutput

        self.rng = torch.Generator(device="cuda").manual_seed(731)
        self.post = MiniMaxH3PostInfer({})
        self.tr = MiniMaxH3TransformerInfer({})
        self.tr._faceswap_fused_norm = fused_norm.try_norm
        self.tr.qkv_norm_rope = qk_rope.QKRotary()
        self.tr.use_fused_qkv_norm_rope = True
        self.start = 139
        self.layout = NS(
            sequence_length=393,
            num_condition_audio_rows=7,
            num_condition_video_rows=129,
            audio_indices=torch.cat(
                (torch.arange(3, 10), torch.arange(139, 156))
            ).cuda(),
            video_indices=torch.cat(
                (torch.arange(10, 139), torch.arange(156, 393))
            ).cuda(),
        )
        self.pre = NS(
            video_indices=self.layout.video_indices,
            audio_indices=self.layout.audio_indices,
            sequence_parallel_state=None,
            norm_out_modulation=self.rand(4, 2 * 5376),
            timestep_indices=torch.arange(393, device="cuda") % 4,
            temb=self.rand(4, 8).float(),
        )
        self.stats = {"target_q_hits": 0, "target_output_hits": 0}
        self.target = TargetOutput(
            self.post, self.tr, self.layout, self.start, self.stats
        )

    def rand(self, *size):
        import torch

        return torch.randn(
            *size, device="cuda", dtype=torch.bfloat16, generator=self.rng
        )

    def norm(self, width):
        from lightx2v.common.ops.norm.rms_norm_weight import RMSWeightNative

        result = RMSWeightNative("norm.weight", eps=1e-5)
        result.weight = self.rand(width)
        return result

    def test_batched_projection_and_rebound_plane(self):
        import torch
        from lightx2v.common.ops.mm.mm_weight import MMWeight
        from lightx2v.common.ops.rope import TorchRealRope
        from runtime.faceswap import qkv_bmm

        def projection(label):
            layer = MMWeight(label + ".weight")
            layer.weight = self.rand(7168, 5376).t() / 64
            return layer

        attn = NS(
            to_q=projection("q"),
            to_k=projection("k"),
            to_v=projection("v"),
            norm_q=self.norm(128),
            norm_k=self.norm(128),
            rope=TorchRealRope(layout="split_half", compute_dtype=torch.float32),
        )
        x = self.rand(33739, 5376)
        phase = self.rand(len(x), 96).float()
        freqs = phase.cos(), phase.sin()
        self.tr.qkv_norm_rope.inplace = True
        expected = self.tr._prepare_qkv(attn, x, freqs)
        self.assertTrue(qkv_bmm._pack(attn, "weight"))
        self.assertIsNone(qkv_bmm.project(self.tr.qkv_norm_rope, attn, x[:257], freqs))
        actual = qkv_bmm.project(self.tr.qkv_norm_rope, attn, x, freqs)
        for ref, value in zip(expected, actual, strict=True):
            self.assertTrue(value.is_contiguous())
            self.assertTrue(torch.equal(ref.view(torch.int16), value.view(torch.int16)))
        attn.to_k.weight = attn.to_k.weight.clone()
        self.assertIsNone(qkv_bmm.project(self.tr.qkv_norm_rope, attn, x, freqs))
        attn.to_v.has_lora_branch = True
        self.assertFalse(qkv_bmm._supported(attn.to_v))

    def test_fused_query_uses_suffix_positions_and_preserves_kv(self):
        import torch
        from lightx2v.common.ops.rope import TorchRealRope

        x = self.rand(393, 56 * 128)
        weights = NS(
            to_q=NS(apply=lambda x: x),
            to_k=NS(apply=lambda x: -x),
            to_v=NS(apply=lambda x: x * 2),
            norm_q=self.norm(128),
            norm_k=self.norm(128),
            rope=TorchRealRope(layout="split_half", compute_dtype=torch.float32),
        )
        phase = self.rand(393, 96).float() * 2000
        freqs = phase.cos(), phase.sin()
        q, k, v = self.tr._prepare_qkv(weights, x, freqs)
        actual = self.target.prepare_qkv(weights, x, freqs)
        for got, ref in zip(actual, (q[self.start :], k, v), strict=True):
            self.assertTrue(torch.equal(got.view(torch.int16), ref.view(torch.int16)))
        self.tr.use_fused_qkv = True
        self.assertIsNone(self.target.prepare_qkv(weights, x, freqs))
        self.assertEqual(self.stats["target_q_hits"], 1)

    def test_compact_heads_and_target_updates(self):
        import torch
        from lightx2v.common.ops.mm.mm_weight import MMWeightForceFp32
        from runtime.faceswap.sampling import Target

        calls = []

        def head(name, width):
            layer = MMWeightForceFp32(name + ".weight", name + ".bias")
            layer.weight = self.rand(width, 5376).float().t() / 64
            layer.bias = self.rand(width).float()

            def project(rows):
                self.assertEqual(rows.dtype, torch.float32)
                calls.append((name, len(rows)))
                return layer.apply(rows)

            return NS(apply=project)

        x = self.rand(393, 5376)
        linear = self.rand(8, 2 * 5376)
        weights = NS(
            norm_out=self.norm(5376),
            norm_out_linear=NS(apply=lambda t: t @ linear),
            proj_out=head("proj_out", 128),
            audio_proj_out=head("audio_proj_out", 64),
        )
        c = torch.tensor([0.5], device="cuda")
        coeff = NS(sigma_t=c, grid=[0.5], ratio=c, complement=c)
        pre = self.pre
        for table in (pre.norm_out_modulation, None):
            pre.norm_out_modulation = table
            expected = self.post.infer(weights, x, pre)
            full = self.post.norm_out(weights, x, pre)
            actual = self.target._normalize(weights, x[self.start :], pre)
            self.assertTrue(torch.equal(actual, full[self.start :]))
            calls.clear()
            compact = self.target.infer(weights, x, pre)
            self.assertEqual(calls, [("proj_out", 237), ("audio_proj_out", 17)])
            for name, n in (("audio", 7), ("video", 129)):
                ref, got = getattr(expected, name), getattr(compact, name)
                self.assertEqual(ref.shape, got.shape)
                self.assertEqual(got.dtype, torch.float32)
                self.assertFalse(got[:n].count_nonzero())
                torch.testing.assert_close(got[n:], ref[n:], atol=3e-5, rtol=3e-5)
                a = self.rand(*got.shape).float()
                b = a.clone()
                Target(a, n, coeff).step(ref, 0)
                Target(b, n, coeff).step(got, 0)
                torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)
        self.assertEqual(self.stats["target_output_hits"], 2)

        # Unexpected per-forward indices must retain the original row selection.
        pre.audio_indices = pre.audio_indices.flip(0)
        expected = self.post.infer(weights, x, pre)
        actual = self.target.infer(weights, x, pre)
        self.assertTrue(torch.equal(actual.audio, expected.audio))
        self.assertTrue(torch.equal(actual.video, expected.video))
        self.assertEqual(self.stats["target_output_hits"], 2)
