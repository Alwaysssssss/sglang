# SPDX-License-Identifier: Apache-2.0
"""Compare request caching to the image's native H3 prelude and FA2 branch."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TestInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen"
        search = patch.object(sys, "path", [str(root), *sys.path])
        search.start()
        cls.addClassCleanup(search.stop)
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires CUDA FlashAttention 2")

    def setUp(self):
        import torch
        from lightx2v.common.ops.attn.flash_attn import FlashAttn2Weight
        from lightx2v.common.ops.rope.torch_rope import TorchRealRope
        from lightx2v.models.networks.minimax_h3.infer.pre_infer import (
            MiniMaxH3PreInfer,
        )
        from lightx2v.models.networks.minimax_h3.infer.transformer_infer import (
            MiniMaxH3TransformerInfer,
        )

        config = {
            "model_variant": "ref2av",
            "attn_type": "flash_attn2",
            "num_attention_heads": 2,
            "attention_head_dim": 32,
            "hidden_size": 64,
            "rope_freq_dim": 4,
        }
        pre = MiniMaxH3PreInfer(config)
        tr = MiniMaxH3TransformerInfer(config)
        self.model = NS(config=config, pre_infer=pre, transformer_infer=tr)
        self.state = NS(
            layout=NS(
                sequence_length=303,
                text_indices=torch.arange(3, device="cuda"),
                audio_indices=torch.arange(3, 7, device="cuda"),
                video_indices=torch.arange(7, 303, device="cuda"),
                position_ids=torch.arange(303 * 3, device="cuda").view(303, 3),
            ),
            video_latents=torch.randn(296, 64, device="cuda"),
            audio_latents=torch.randn(4, 64, device="cuda"),
        )
        pre.set_scheduler(self.state)
        tr.set_scheduler(self.state)
        tr.block_idx = 0
        identity = NS(apply=lambda t: t)
        self.attn = NS(
            to_q=identity,
            to_k=identity,
            to_v=identity,
            to_out=identity,
            norm_q=identity,
            norm_k=identity,
            calculate=FlashAttn2Weight(),
            rope=TorchRealRope(layout="split_half", compute_dtype=torch.float32),
        )
        refiner = NS(
            attn=self.attn,
            norm1=identity,
            norm2=identity,
            ff=NS(in_proj=NS(apply=lambda x: torch.cat((x, x), -1)), out_proj=identity),
        )
        self.weights = NS(
            context_embedder=NS(apply=lambda t: t * 0.5),
            refiner_blocks=[refiner],
            refiner_final_norm=identity,
            proj_in=identity,
            audio_proj_in=identity,
        )

    def test_sm89_dispatch_and_per_call_fallback(self):
        import torch
        from runtime.faceswap.invariants import install_invariants, reuse_invariants

        tr = self.model.transformer_infer
        prompt = torch.randn(3, 64, device="cuda", dtype=torch.bfloat16)
        x, rotary = self.model.pre_infer.prepare_inputs(self.weights, prompt)
        args = (self.attn, x, NS(rotary_emb=rotary, sequence_parallel_state=None))
        expected = tr._attention(*args)
        self.assertTrue(install_invariants(self.model))

        def selected(q, k, v):
            return torch.zeros_like(q)

        selected.wide_kv = 32
        self.model._faceswap_sm89 = NS(
            for_rows=lambda n: selected if n == 303 else None
        )
        with reuse_invariants(self.model) as stats:
            self.assertTrue(
                torch.equal(tr._attention(*args), torch.zeros_like(expected))
            )
            self.assertEqual((stats["sm89_calls"], stats["sm89_fallbacks"]), (1, 0))
            self.assertEqual(stats["sm89_wide_kv"], 32)
        self.model._faceswap_sm89 = lambda q, k, v: None
        with reuse_invariants(self.model) as stats:
            self.assertTrue(torch.equal(tr._attention(*args), expected))
            self.assertEqual((stats["sm89_calls"], stats["sm89_fallbacks"]), (0, 1))

    def test_dynamic_latents_and_immutable_prompt(self):
        import torch
        from runtime.faceswap.invariants import install_invariants, reuse_invariants

        pre = self.model.pre_infer
        tr = self.model.transformer_infer
        original_inputs = pre.prepare_inputs
        original_attention = tr._attention
        self.assertTrue(install_invariants(self.model))
        with torch.inference_mode():
            prompt = torch.randn(3, 64, device="cuda", dtype=torch.bfloat16)
        with reuse_invariants(self.model) as stats:
            for step in range(29):
                self.state.video_latents.add_(0.005)
                self.state.audio_latents.sub_(0.02)
                expected, rope = original_inputs(self.weights, prompt)
                actual, reused = pre.prepare_inputs(self.weights, prompt)
                self.assertTrue(torch.equal(actual, expected), step)
                for x, y in zip(rope, reused, strict=True):
                    self.assertTrue(torch.equal(x, y), step)
                args = (
                    self.attn,
                    actual,
                    NS(rotary_emb=reused, sequence_parallel_state=None),
                )
                self.assertTrue(
                    torch.equal(original_attention(*args), tr._attention(*args)), step
                )
        for field in ("text", "rope", "seqlens"):
            self.assertEqual(stats[field + "_builds"], 1)
            self.assertEqual(stats[field + "_hits"], 28)
        self.assertNotIn("prepare_inputs", vars(pre))
        self.assertNotIn("_attention", vars(tr))
        with reuse_invariants(self.model) as fresh:
            pre.prepare_inputs(self.weights, prompt)
            self.assertEqual(fresh["text_hits"], 0)

    def test_seqlens_follow_packed_length(self):
        import torch
        from runtime.faceswap.invariants import install_invariants, reuse_invariants

        tr = self.model.transformer_infer
        original = tr._attention
        self.assertTrue(install_invariants(self.model))
        pre = NS(rotary_emb=None, sequence_parallel_state=None)
        with reuse_invariants(self.model) as stats:
            for n in (256, 257, 257, 527, 527, 527):
                x = torch.randn(n, 64, device="cuda", dtype=torch.bfloat16)
                self.assertTrue(
                    torch.equal(
                        tr._attention(self.attn, x, pre),
                        original(self.attn, x, pre),
                    )
                )
        # 256 tokens use FA2's dense path. Only the two longer layouts
        # allocate and reuse length arrays.
        self.assertEqual(stats["seqlens_builds"], 2)
        self.assertEqual(stats["seqlens_hits"], 3)

    def test_only_last_q_is_shortened_and_post_hook_is_request_local(self):
        from types import MethodType

        import torch
        from lightx2v.models.networks.minimax_h3.infer.post_infer import (
            MiniMaxH3PostInfer,
        )
        from runtime.faceswap.invariants import install_invariants, reuse_invariants
        from runtime.faceswap.modulation import _infer_block

        model, state = self.model, self.state
        tr = model.transformer_infer
        tr._faceswap_norm = False
        tr.infer_block = MethodType(_infer_block, tr)
        model.transformer_weights = NS(blocks=[None, None])
        model._faceswap_last_block = True
        model.post_infer = MiniMaxH3PostInfer(model.config)
        layout = state.layout
        layout.num_condition_audio_rows = 2
        layout.num_condition_video_rows = 0
        state.layout_cpu = NS(
            **{
                k: v.cpu() if isinstance(v, torch.Tensor) else v
                for k, v in vars(layout).items()
            }
        )
        pre = NS(
            sequence_parallel_state=None,
            rotary_emb=model.pre_infer._rotary_embedding(layout.position_ids),
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
        )
        x = torch.randn(303, 64, dtype=torch.bfloat16, device="cuda")
        self.assertTrue(install_invariants(model))
        tr.block_idx = 1
        with reuse_invariants(model) as stats:
            expected = tr._attention(self.attn, x, pre)
            self.assertEqual(expected.shape, (298, 64))
            self.assertNotIn("infer", vars(model.post_infer))
        calls = []

        def record(name):
            def apply(t):
                calls.append((name, len(t)))
                return t

            return NS(apply=apply)

        self.attn.to_q, self.attn.to_k, self.attn.to_v = map(record, "qkv")
        model._faceswap_target_output = True
        with (
            self.assertRaisesRegex(RuntimeError, "cancelled"),
            reuse_invariants(model) as stats,
        ):
            self.assertIn("infer", vars(model.post_infer))
            tr.block_idx = 0
            self.assertEqual(tr._attention(self.attn, x, pre).shape, x.shape)
            self.assertEqual(calls, [("q", 303), ("k", 303), ("v", 303)])
            calls.clear()
            tr.block_idx = 1
            self.assertTrue(torch.equal(expected, tr._attention(self.attn, x, pre)))
            self.assertEqual(calls, [("q", 298), ("k", 303), ("v", 303)])
            pre.rotary_emb = None  # Unsupported RoPE uses the original QKV path.
            tr._attention(self.attn, x, pre)
            self.assertEqual(calls[-3:], [("q", 303), ("k", 303), ("v", 303)])
            self.assertEqual(stats["target_q_hits"], 1)
            self.assertEqual(stats["last_block_hits"], 2)
            raise RuntimeError("cancelled")
        self.assertNotIn("infer", vars(model.post_infer))
        self.assertNotIn("_attention", vars(tr))
        # The final layer and all regular layers should select their shape
        # at request entry, preserving the original full K/V for both.
        selected = []

        def choose(rows, queries=None):
            def run(q, k, v):
                selected.append((rows, queries, len(q), len(k), len(v)))
                return torch.zeros_like(q)

            run.wide_kv = 64 if queries is None else 0
            return run

        model._faceswap_sm89 = NS(for_rows=choose)
        with reuse_invariants(model) as stats:
            for tr.block_idx in (0, 1):
                tr._attention(self.attn, x, pre)
            self.assertEqual(
                selected, [(303, None, 303, 303, 303), (303, 298, 298, 303, 303)]
            )
            self.assertEqual(stats["sm89_wide_kv"], 64)
            self.assertEqual(stats["sm89_last_wide_kv"], 0)
        del model._faceswap_sm89
        state.layout_cpu.audio_indices[-1] = 1
        with reuse_invariants(model) as stats:
            self.assertEqual(tr._attention(self.attn, x, pre).shape, x.shape)
            self.assertEqual(stats["target_q_hits"], 0)
            self.assertNotIn("infer", vars(model.post_infer))

    def test_invalidation_and_cancellation(self):
        import torch
        from runtime.faceswap.invariants import install_invariants, reuse_invariants

        pre = self.model.pre_infer
        original = pre.prepare_inputs
        prompt = torch.randn(3, 64, device="cuda")
        with reuse_invariants(self.model) as disabled:
            self.assertFalse(disabled["enabled"])
        self.assertTrue(install_invariants(self.model))
        with (
            self.assertRaisesRegex(RuntimeError, "cancelled"),
            reuse_invariants(self.model) as stats,
        ):
            for _ in range(2):
                actual, cached = pre.prepare_inputs(self.weights, prompt)
                expected, rope = original(self.weights, prompt)
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.equal(cached[0], rope[0]))
                prompt.mul_(0.75)
                self.state.layout.position_ids.add_(1)
            self.assertEqual((stats["text_hits"], stats["rope_hits"]), (0, 0))
            raise RuntimeError("cancelled")
        self.assertNotIn("prepare_inputs", vars(pre))
        self.assertNotIn("_attention", vars(self.model.transformer_infer))
        self.model.config["lora_dynamic_apply"] = True
        self.assertFalse(install_invariants(self.model))

    def test_condition_reuse_on_packed_suffix(self):
        import torch
        from runtime.faceswap.conditions import ConditionTables
        from runtime.faceswap.invariants import install_invariants, reuse_invariants

        model, state = self.model, self.state
        model.pre_weight = self.weights
        pre, tr = model.pre_infer, model.transformer_infer
        original, original_attention = pre.prepare_inputs, tr._attention
        layout = state.layout
        layout.num_condition_audio_rows = 2
        layout.num_condition_video_rows = 4
        layout.video_indices[:4] = torch.arange(5, 9, device="cuda")
        layout.audio_indices[2:] = torch.arange(9, 11, device="cuda")
        state.layout_cpu = NS(
            **{
                k: v.cpu() if isinstance(v, torch.Tensor) else v
                for k, v in vars(layout).items()
            }
        )
        self.assertTrue(install_invariants(model))
        tables = ConditionTables({})
        prompt = torch.randn(3, 64, device="cuda", dtype=torch.bfloat16)
        output = {
            "prompt_embeds": prompt,
            "faceswap_refined": tables.refine(model, prompt),
        }
        tables.rope(pre, layout.position_ids.clone())
        tables.dynamic_prefix = True
        with (
            patch("runtime.faceswap.invariants.prefix_budget", return_value=0),
            reuse_invariants(model, tables, output) as stats,
        ):
            for _ in range(2):
                pre.prepare_inputs(self.weights, prompt)
            self.assertEqual(stats["prefix_hits"], 0)
            self.assertEqual(stats["prefix_bytes"], 0)
        # A real FA2 length can be incompatible even if the short probe passed.
        # Check full-query reconstruction, and priority for QKV over partials.
        model._faceswap_partial_attention = object()
        budget = 1 << 30
        for reason in ("ValueError", "budget"):
            with (
                patch("runtime.faceswap.invariants.prefix_budget", return_value=budget),
                patch(
                    "runtime.faceswap.static_attention.StaticMedia.apply",
                    side_effect=ValueError("unsupported layout"),
                ) as partial,
                reuse_invariants(model, tables, output) as stats,
            ):
                for _ in range(3):
                    x, rotary = pre.prepare_inputs(self.weights, prompt)
                    args = (
                        self.attn,
                        x,
                        NS(rotary_emb=rotary, sequence_parallel_state=None),
                    )
                    self.assertTrue(
                        torch.equal(tr._attention(*args), original_attention(*args))
                    )
                self.assertEqual(stats["qkv_hits"], 2)
                self.assertEqual(stats["static_attention_fallback"], reason)
                self.assertEqual(partial.call_count, int(reason == "ValueError"))
                budget = stats["prefix_bytes"] + stats["qkv_bytes"]
        del model._faceswap_partial_attention
        tables.dynamic_prefix = False
        for _ in range(2):
            state.video_latents.add_(0.5)
            with reuse_invariants(model, tables, output) as stats:
                for step in range(3):
                    state.video_latents[4:].add_(0.3)
                    state.audio_latents[2:].sub_(0.4)
                    expected, _ = original(self.weights, prompt)
                    x, rotary = pre.prepare_inputs(self.weights, prompt)
                    self.assertTrue(torch.equal(x, expected))
                    # Vary the text and finally one condition after AdaLN.
                    x[:3].add_(step)
                    if step == 2:
                        x[6].add_(1)
                    args = (
                        self.attn,
                        x,
                        NS(rotary_emb=rotary, sequence_parallel_state=None),
                    )
                    self.assertTrue(
                        torch.equal(tr._attention(*args), original_attention(*args))
                    )
                self.assertEqual(stats["prefix_hits"], 2)
                self.assertEqual(stats["worker_text_hits"], 1)
                self.assertEqual(stats["worker_rope_hits"], 1)
                self.assertEqual((stats["text_builds"], stats["rope_builds"]), (0, 0))
                self.assertEqual((stats["qkv_hits"], stats["qkv_misses"]), (1, 1))
                tr.block_idx = 1
                tr._attention(*args)
                self.assertEqual(stats["qkv_misses"], 1)
                tr.block_idx = 0
        # Simulate cuBLAS selecting a different reduction for a shorter M.
        self.weights.proj_in = NS(apply=lambda t: t if len(t) == 296 else t + 1)
        with reuse_invariants(model, tables, output) as stats:
            for _ in range(2):
                state.video_latents[4:].add_(0.1)
                expected, _ = original(self.weights, prompt)
                actual, _ = pre.prepare_inputs(self.weights, prompt)
                self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(stats["full_projection_fallbacks"], ["video"])
            self.assertEqual(stats["prefix_hits"], 1)
        # Same number of tokens, different time origin.
        layout.position_ids[6, 0].add_(1)
        with reuse_invariants(model, tables) as stats:
            _, rotary = pre.prepare_inputs(self.weights, prompt)
            self.assertEqual(stats["rope_builds"], 1)
            self.assertTrue(
                torch.equal(rotary[0], pre._rotary_embedding(layout.position_ids)[0])
            )
        self.assertFalse(ConditionTables({"fp8_projections": "all"}).cache_qkv)
        state.layout_cpu.audio_indices[-1] = 1
        with reuse_invariants(model, tables) as stats:
            for _ in range(2):
                pre.prepare_inputs(self.weights, prompt)
            self.assertEqual(stats["prefix_bytes"], 0)

    def test_rope_alternating_layouts_and_eviction(self):
        import torch
        from runtime.faceswap.conditions import ConditionTables

        tables = ConditionTables({})
        pre = self.model.pre_infer
        # Equal sequence length, different spatial axes. Never rely on the
        # number of tokens, the requested frame count or a particular prompt.
        a = self.state.layout.position_ids.float()
        b = a[:, [0, 2, 1]]
        for x, hit in (
            (a, False),
            (b, False),
            (a.clone(), True),
            (a[:44], False),
            (b.clone(), True),
        ):
            table, reused = tables.rope(pre, x)
            self.assertEqual(hit, reused)
            for result, fresh in zip(table, pre._rotary_embedding(x), strict=True):
                self.assertTrue(torch.equal(result, fresh))
        a.add_(5)
        self.assertFalse(tables.rope(pre, a)[1])
        self.assertEqual(len(tables.dit.entries), 4)
        self.assertTrue(tables.rope(pre, b)[1])
        self.assertFalse(tables.rope(pre, a[:12])[1])
        self.assertTrue(tables.rope(pre, b)[1])
        self.assertFalse(tables.rope(pre, a - 5)[1])
        pre.rope_theta += 10
        self.assertFalse(tables.rope(pre, b)[1])
        self.assertEqual(len(tables.dit.entries), 4)

    def test_rotary_byte_budget(self):
        import torch
        from runtime.faceswap.conditions import _RotaryCache

        cache = _RotaryCache(64)
        x = torch.zeros(8, dtype=torch.float32)
        cache.remember("one", (x,), x)
        self.assertEqual(cache.nbytes, 64)
        cache.remember("large", (x, x), x)
        self.assertIsNone(cache.lookup("large", x))
        self.assertIsNotNone(cache.lookup("one", x))
        cache.remember("two", (x,))
        self.assertEqual(cache.nbytes, 32)
        self.assertIsNone(cache.lookup("one", x))
        self.assertIsNotNone(cache.lookup("two"))

    def test_decoder_tables_follow_grid(self):
        import torch
        from lightx2v.models.video_encoders.hf.minimax_h3.video_vae import (
            MiniMaxH3VideoViTDecoder3d,
        )
        from runtime.faceswap.conditions import ConditionTables

        decoder = (
            MiniMaxH3VideoViTDecoder3d(
                in_channels=4,
                num_layers=1,
                num_attention_heads=2,
                attention_head_dim=32,
                patch_size=2,
                patch_size_t=1,
                sensitive_layer_dtype=torch.float16,
            )
            .to("cuda", dtype=torch.float16)
            .eval()
        )
        with torch.no_grad():
            decoder.transformer_blocks[0].scale1.fill_(1)
            tiles = [
                torch.randn(1, 4, 2, h, w, device="cuda", dtype=torch.float16)
                for h, w in ((3, 4), (3, 4), (4, 3), (3, 4))
            ]
            expected = [decoder(x) for x in tiles]
            stats = ConditionTables({}).install_decoder(NS(decoder=decoder))
            for x, y in zip(tiles, expected, strict=True):
                self.assertTrue(torch.equal(decoder(x), y))
            self.assertEqual((stats["builds"], stats["hits"]), (2, 2))
            self.assertEqual(stats["entries"], 2)
