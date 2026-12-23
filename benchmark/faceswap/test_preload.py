# SPDX-License-Identifier: Apache-2.0
"""Cache identity, copy ownership and fallbacks of the launch-time optimizations."""

import argparse
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.cli import add_preload_args, validate_preload_args


class TestOptions(unittest.TestCase):
    def parse(self, *args, serve=True):
        p = argparse.ArgumentParser()
        p.add_argument("--reference", action="store_true")
        add_preload_args(p, default=serve)
        parsed = p.parse_args(args)
        validate_preload_args(p, parsed)
        return parsed

    def test_preload_defaults(self):
        self.assertTrue(self.parse().preload)
        self.assertTrue(self.parse().adaln)
        self.assertFalse(self.parse("--no-adaln").adaln)
        self.assertFalse(self.parse("--no-preload").preload)
        self.assertFalse(self.parse(serve=False).preload)
        self.assertTrue(self.parse("--preload", serve=False).preload)

    def test_online_overlap_is_opt_in(self):
        keys = (
            "parallel_prepare",
            "gpu_guide",
            "overlap_encoders",
            "exact_vae_encoder",
            "fused_vae_encoder",
            "fused_vae_decoder",
            "parallel_post",
        )
        flags = ["--" + key.replace("_", "-") for key in keys]
        for serve in (False, True):
            base = ["--optimize", "--no-cache"]
            self.assertFalse(
                set(keys) & self.parse(*base, serve=serve).execution.keys()
            )
            for gpu in ([], ["--gpu-ffn"]):
                opts = self.parse(*base, *flags, *gpu, serve=serve).execution
                self.assertTrue(all(opts[key] for key in keys))
                self.assertFalse(opts["resident_blocks"])
                self.assertFalse(opts["reuse_invariants"])
        for profile in ("exact", "fast", "faster"):
            opts = self.parse("--denoise-profile", profile, *flags).execution
            self.assertTrue(all(opts[key] for key in keys))
            self.assertTrue(opts["cache_guide"])
            self.assertNotIn("no_cache", opts)
        for flag in flags:
            for args in (
                ["--reference"],
                ["--no-cache", "--reference"],
                ["--optimize", "--sage-attention", "fp8"],
                ["--optimize", "--fp8-projections", "all"],
            ):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.parse(flag, *args)
        self.assertTrue(
            self.parse("--no-cache", "--split-prefetch").execution["split_prefetch"]
        )
        for args in (
            [],
            ["--no-cache", "--reference"],
            ["--no-cache", "--optimize", "--fp8-projections", "all"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse("--split-prefetch", *args)
        for flag in (
            "--no-event-offload",
            "--no-exact-modulation",
            "--contiguous-blocks",
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse("--no-cache", "--split-prefetch", flag)

    def test_no_cache(self):
        for serve in (True, False):
            args = self.parse(
                "--optimize",
                "--no-cache",
                "--pin-before-merge",
                "--stage-conditioner",
                serve=serve,
            )
            self.assertEqual(args.preload, serve)
            self.assertFalse(args.adaln)
            for key in ("cache_guide", "reuse_invariants", "resident_blocks"):
                self.assertFalse(args.execution[key])
            for key in (
                "no_cache",
                "pin_before_merge",
                "stage_conditioner",
                "exact_swiglu",
            ):
                self.assertTrue(args.execution[key])
            for key in ("sage_attention", "fp8_projections", "reuse_conditions"):
                self.assertNotIn(key, args.execution)
        for options in (
            ["--adaln"],
            ["--denoise-profile", "fast"],
            ["--reuse-conditions"],
            ["--cache-guide"],
            ["--reuse-invariants"],
            ["--resident-blocks", "1"],
            ["--precompute-head", "head.png", "1024", "576", "42"],
            ["--reference", "--pin-before-merge"],
            ["--reference", "--stage-conditioner"],
        ):
            with (
                self.subTest(options=options),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.parse("--no-cache", *options)

    def test_execution_settings(self):
        self.assertEqual(self.parse().execution["denoise_profile"], "exact")
        self.assertEqual(
            self.parse("--denoise-profile", "fast").execution["denoise_profile"], "fast"
        )
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse("--denoise-profile", "full")
        offline = self.parse("--optimize", serve=False)
        self.assertEqual(offline.execution["denoise_profile"], "exact")
        self.assertFalse(offline.preload)
        self.assertTrue(offline.execution["exact_block_norm"])
        self.assertTrue(offline.execution["reuse_invariants"])
        self.assertTrue(self.parse().execution["event_offload"])
        self.assertFalse(self.parse().execution["contiguous_blocks"])
        self.assertNotIn("gpu_ffn", self.parse().execution)
        self.assertFalse(self.parse("--no-optimize").execution["exact_rope"])
        self.assertFalse(self.parse("--no-preload").execution["cache_guide"])
        self.assertEqual(
            self.parse("--no-event-offload").execution["resident_blocks"], 0
        )
        self.assertEqual(
            self.parse("--reference", "--trace-latents").execution,
            {"trace_latents": True},
        )
        self.assertEqual(
            self.parse("--resident-blocks", "6").execution["resident_blocks"], 6
        )
        for opts in (
            ("--reference", "--fused-norm"),
            ("--no-optimize", "--target-only-last-block"),
            ("--reference", "--denoise-profile", "fast"),
            ("--no-optimize", "--denoise-profile", "fast"),
            ("--resident-blocks", "51"),
            ("--resident-blocks", "-1"),
            ("--resident-blocks", "1", "--no-event-offload"),
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse(*opts)

    def test_faster_steps(self):
        flags = ("--denoise-profile", "faster")
        automatic = self.parse(*flags).execution
        self.assertEqual(automatic["denoise_profile"], "faster")
        self.assertNotIn("faster_steps", automatic)
        for steps in (7, 9):
            for sp in (1, 4):
                args = self.parse(
                    *flags, "--faster-steps", str(steps), "--dit-sp", str(sp)
                )
                self.assertEqual(args.execution["faster_steps"], steps)
        for opts in (
            ("--faster-steps", "7"),
            ("--denoise-profile", "fast", "--faster-steps", "9"),
            ("--denoise-profile", "exact", "--faster-steps", "7"),
            (*flags, "--faster-steps", "8"),
            (*flags, "--no-cache"),
            (*flags, "--no-optimize"),
            (*flags, "--reference"),
        ):
            with (
                self.subTest(opts=opts),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.parse(*opts)

    def test_ffn_storage_requires_separate_bf16_transfers(self):
        base = ("--optimize",)
        options = self.parse(*base, "--no-cache", "--gpu-ffn", serve=False).execution
        self.assertTrue(options["gpu_ffn"])
        self.assertTrue(options["event_offload"])
        self.assertEqual(options["resident_blocks"], 0)
        for flags in (
            (),
            ("--no-cache", "--no-event-offload"),
            ("--no-cache", "--contiguous-blocks"),
            ("--no-cache", "--fp8-projections"),
            ("--no-cache", "--sage-attention"),
        ):
            with (
                self.subTest(flags=flags),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.parse(*base, "--gpu-ffn", *flags)

    def test_adaptive_ffn_requires_online_bf16(self):
        flags = ("--optimize", "--no-cache")
        for serve in (False, True):
            self.assertNotIn("adaptive_ffn", self.parse(*flags, serve=serve).execution)
            options = self.parse(*flags, "--adaptive-ffn", serve=serve).execution
            self.assertTrue(options["adaptive_ffn"])
            self.assertEqual(options["resident_blocks"], 0)
        for args in (
            ["--optimize"],
            ["--no-cache", "--no-optimize"],
            [*flags, "--gpu-ffn"],
            [*flags, "--gpu-adaln"],
            [*flags, "--no-event-offload"],
            [*flags, "--no-exact-swiglu"],
            [*flags, "--bf16-gemm"],
            [*flags, "--split-prefetch"],
            [*flags, "--contiguous-blocks"],
            [*flags, "--fp8-projections"],
            [*flags, "--sage-attention"],
        ):
            with (
                self.subTest(args=args),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.parse("--adaptive-ffn", *args)

    def test_adaln_placement_and_bf16_profiles(self):
        base = ("--optimize", "--no-cache")
        flags = ("--gpu-adaln", "--split-prefetch", "--bf16-gemm")
        for serve in (False, True):
            default = self.parse(*base, serve=serve).execution
            self.assertFalse({"gpu_adaln", "bf16_gemm", "gemm_plan"} & default.keys())
            args = self.parse(*base, *flags, "--verify-bf16-gemm", serve=serve)
            self.assertFalse(args.adaln)
            self.assertTrue(args.execution["gpu_adaln"])
            self.assertTrue(args.execution["bf16_gemm"])
            self.assertTrue(args.execution["verify_bf16_gemm"])
            self.assertFalse(args.execution["resident_blocks"])
        for options in (
            ["--gpu-adaln"],
            ["--bf16-gemm"],
            [*base, "--gpu-adaln", "--gpu-ffn"],
            [*base, "--gpu-adaln", "--contiguous-blocks"],
            [*base, "--bf16-gemm", "--no-event-offload"],
            [*base, "--bf16-gemm", "--fp8-projections"],
            [*base, "--verify-bf16-gemm"],
        ):
            with (
                self.subTest(options=options),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.parse(*options)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "profile.json"
            profile = args.execution["gemm_plan"]
            path.write_text(json.dumps(dict(profile, measurements={"unused": []})))
            read = self.parse(*base, "--bf16-gemm", str(path)).execution["gemm_plan"]
            self.assertEqual(read, profile)
            for config in (
                [0] * 8,
                [0, 0, 2, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 0, 0, 0, 0, 0],
                [False] * 9,
            ):
                path.write_text(json.dumps(dict(profile, algorithms={"1x2x3": config})))
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.parse(*base, "--bf16-gemm", str(path))

    def test_operator_fusion_is_independent_of_schedule(self):
        for profile in ("exact", "fast", "faster"):
            base = ("--denoise-profile", profile)
            opts = self.parse(*base).execution
            for key in (
                "operator_fusion",
                "fused_norm",
                "target_only_last_block",
                "fp8_projections",
                "sage_attention",
            ):
                self.assertNotIn(key, opts)
            opts = self.parse(*base, "--operator-fusion").execution
            self.assertTrue(opts["operator_fusion"])
            self.assertTrue(opts["fused_norm"])
            self.assertNotIn("target_only_last_block", opts)
            self.assertNotIn("fp8_projections", opts)
            self.assertNotIn("sage_attention", opts)
            opts = self.parse(
                *base, "--fused-norm", "--target-only-last-block"
            ).execution
            self.assertTrue(opts["fused_norm"])
            self.assertTrue(opts["target_only_last_block"])
            self.assertNotIn("operator_fusion", opts)
        for args in (
            ("--no-event-offload", "--operator-fusion"),
            ("--no-reuse-invariants", "--operator-fusion"),
            ("--no-exact-modulation", "--operator-fusion"),
            ("--no-exact-block-norm", "--operator-fusion"),
            ("--no-exact-block-norm", "--fused-norm"),
            ("--no-reuse-invariants", "--target-only-last-block"),
            ("--reference", "--target-only-last-block"),
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse(*args)

    def test_reduced_precision_is_opt_in(self):
        for profile in ("exact", "fast", "faster"):
            base = ("--denoise-profile", profile)
            for flag, name in (
                ("--fp8-projections", "fp8_projections"),
                ("--sage-attention", "sage_attention"),
            ):
                self.assertNotIn(name, self.parse(*base).execution)
                opts = self.parse(*base, flag).execution
                self.assertTrue(opts[name])
                self.assertNotIn("fused_norm", opts)
                self.assertNotIn("operator_fusion", opts)
            for mode in ("mixed", "fp32", "fp8"):
                opts = self.parse(
                    *base, "--sage-attention", mode, "--fp8-projections", "all"
                )
                self.assertEqual(opts.execution["sage_attention"], mode)
                self.assertEqual(opts.execution["fp8_projections"], "all")
        self.assertEqual(
            self.parse("--fp8-projections", "ffn").execution["fp8_projections"],
            "ffn",
        )
        for opts in (
            ("--fp8-projections", "--contiguous-blocks"),
            ("--fp8-projections", "--no-event-offload"),
            ("--sage-attention", "--no-reuse-invariants"),
            ("--reference", "--sage-attention"),
            ("--reference", "--fp8-projections"),
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse(*opts)

    def test_condition_options(self):
        head = ("--precompute-head", "head.png", "1024", "576", "42")
        self.assertNotIn("reuse_conditions", self.parse(*head).execution)
        self.assertTrue(self.parse("--reuse-conditions").execution["reuse_conditions"])
        opts = self.parse(*head, "--precompute-frames", "90").execution
        self.assertTrue(opts["reuse_conditions"])
        self.assertEqual(opts["precompute_frames"], 90)
        warm = (*head, "--precompute-frames", "90", "--precompute-video", "a.mp4")
        self.assertEqual(self.parse(*warm).execution["precompute_video"], "a.mp4")
        for opts in (
            ("--precompute-frames", "90"),
            ("--precompute-video", "a.mp4"),
            (*warm, "--no-cache-guide"),
            (*head, "--precompute-frames", "91"),
            (*head, "--precompute-frames", "379"),
            ("--reference", "--reuse-conditions"),
            ("--no-preload", "--reuse-conditions"),
            ("--no-reuse-invariants", "--reuse-conditions"),
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse(*opts)

    def test_precompute_head(self):
        head = ["--precompute-head", "head.png", "1024", "576", "42"]
        self.assertEqual(self.parse(*head).precompute_head, ["head.png", 1024, 576, 42])
        for opts in (
            ["--no-preload", *head],
            ["--reference", *head],
            [*head[:-1], "-1"],
            [*head[:-1], str(2**32)],
            [*head[:-2], "575", "42"],
        ):
            with (
                self.subTest(opts=opts),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.parse(*opts)


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TestRunnerLifecycle(unittest.TestCase):
    def test_inference_and_vae_cleanup_failure_retire_runner(self):
        import torch
        from runtime.faceswap.pipeline import FaceSwapEngine

        with patch("lightx2v_platform.check_ai_device"):
            from runtime.faceswap.runner import FaceSwapRunner, MiniMaxH3Runner

        engine = object.__new__(FaceSwapEngine)
        engine.model, engine.config, engine.reference = "h3", {}, False
        engine.execution = {"dit_sp": 2, "vae_parallel_size": 2}
        runner = engine.runner = object.__new__(FaceSwapRunner)
        runner._guide_pool = None
        runner.parallel_dit = object()
        media = runner.parallel_vae = SimpleNamespace(stats={}, close=Mock())
        media.close.side_effect = RuntimeError("graph reset failed")
        error = InterruptedError("request cancelled")
        engine._infer = Mock(side_effect=[error, None])
        job = SimpleNamespace(
            row={},
            request=SimpleNamespace(denoise_profile=None, faster_steps=None, seed=42),
            metrics={"cold": False},
        )
        with (
            patch.object(MiniMaxH3Runner, "close") as close,
            self.assertLogs("runtime.faceswap.pipeline", "ERROR") as logs,
            self.assertRaises(InterruptedError) as caught,
        ):
            engine.infer(job, Mock())
        self.assertIs(caught.exception, error)
        self.assertIn("graph reset failed", logs.output[0])
        self.assertIsNone(engine.runner)
        self.assertIsNone(runner.parallel_dit)
        self.assertIsNone(runner.parallel_vae)
        media.close.assert_called_once()
        close.assert_called_once()

        fresh = SimpleNamespace(conditioner_hit=False)
        job.metrics = {"cold": True}
        with (
            patch("runtime.faceswap.runner.load_runner", return_value=fresh) as load,
            patch.object(torch.cuda, "synchronize"),
        ):
            engine.infer(job, Mock())
        load.assert_called_once()
        self.assertIs(engine.runner, fresh)
        self.assertIsNone(fresh.request_denoising)


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TestConditionCaches(unittest.TestCase):
    def setUp(self):
        import torch
        from runtime.faceswap.runner import FaceSwapRunner

        runner = self.runner = object.__new__(FaceSwapRunner)
        runner.reference = False
        runner.request_num_frames = 22
        runner.input_info = SimpleNamespace(guide_audio="silence")
        runner.video_vae = Mock()
        runner.video_vae.encode_condition.return_value = torch.ones(1, 24, 1, 4, 6)
        runner.audio_vae = Mock()
        runner.audio_vae.encode.return_value = torch.ones(2, 32, 37)
        runner.reference_latent = None
        runner.execution = {}
        runner.guide_latent = None
        runner.silence = {22: torch.full((2, 32, 37), 2.0)}

    def test_fixed_prompt_conditioner_depends_on_reference_geometry(self):
        import torch
        from PIL import Image
        from runtime.faceswap.conditions import ConditionTables
        from runtime.faceswap.runner import MiniMaxH3Runner

        r = self.runner
        r.cached_key = None
        r.conditions = ConditionTables({})
        # Stand in for a joint text/vision encoder. Identical solid RGB images
        # with transposed sizes have byte-identical pixel buffers.
        r.model = SimpleNamespace(
            pre_weight=SimpleNamespace(
                context_embedder=SimpleNamespace(apply=lambda x: x)
            ),
            pre_infer=SimpleNamespace(_refine_text=lambda weights, x: x * 2),
        )
        r.input_info.prompt = "fixed"
        with patch.object(MiniMaxH3Runner, "run_text_encoder") as encode:
            for width, height, color, hit, value in (
                (96, 64, "blue", False, 1),
                (96, 64, "blue", True, 1),
                (64, 96, "blue", False, 2),
                (64, 96, "red", False, 3),
                (64, 96, "red", True, 3),
            ):
                ref = SimpleNamespace(
                    kind="image", image=Image.new("RGB", (width, height), color)
                )
                encode.return_value = {
                    "prompt_embeds": torch.tensor([value], dtype=torch.bfloat16)
                }
                out = r.run_text_encoder(r.input_info, references=[ref])
                self.assertEqual(r.conditioner_hit, hit)
                self.assertEqual(out["faceswap_refined"].item(), value * 2)
                out["prompt_embeds"].zero_()
            self.assertEqual(encode.call_count, 3)

    def test_online_does_not_read_or_populate_conditions(self):
        from runtime.faceswap.runner import MiniMaxH3Runner

        r = self.runner
        r.execution = {"no_cache": True}
        r.cached_key = None
        with (
            patch.object(MiniMaxH3Runner, "run_text_encoder") as text,
            patch.object(MiniMaxH3Runner, "_encode_references") as refs,
            patch.object(MiniMaxH3Runner, "_encode_guides") as guides,
        ):
            for _ in range(2):
                r.run_text_encoder(r.input_info, references=[object()])
                r._encode_references([object()])
                r._encode_guides([object()])
            for encode in (text, refs, guides):
                self.assertEqual(encode.call_count, 2)
        self.assertIsNone(r.cached_key)
        self.assertIsNone(r.reference_latent)
        self.assertIsNone(r.guide_latent)
        self.assertFalse(r.silence_hit or r.conditioner_hit or r.reference_vae_hit)

    def test_identical_compressed_guide_and_invalidation(self):
        self.runner.execution.update(reuse_conditions=True, cache_guide=True)
        self._check_compressed_guide()

    def test_parallel_compressed_guide_and_invalidation(self):
        self.runner.execution.update(vae_parallel_size=2, cache_guide=True)
        self._check_compressed_guide()

    def _check_compressed_guide(self):
        from tempfile import TemporaryDirectory

        import numpy as np
        import torch
        from lightx2v.models.networks.minimax_h3.packing_ref2av import (
            MiniMaxH3PreparedGuide,
        )
        from runtime.faceswap.runner import MiniMaxH3Runner

        r = self.runner
        r.request_width, r.request_height = 96, 64
        r.silence[39] = torch.full((2, 32, 65), 3.0)

        def make():
            n = r.silence[r.request_num_frames].shape[-1]
            return [
                MiniMaxH3PreparedGuide(
                    frames=np.zeros(
                        (r.request_num_frames, r.request_height, r.request_width, 3),
                        dtype=np.uint8,
                    ),
                    waveform=torch.zeros(2, n * 800),
                    num_audio_latents=n,
                )
            ]

        def encode(hit):
            guide = r._prepare_guides()[0]
            video, audio = r._encode_guides([guide])
            self.assertEqual(r.guide_decode_hit, hit)
            self.assertEqual(r.guide_vae_hit, hit)
            self.assertEqual(guide.num_latent_frames, 1)
            self.assertEqual(
                guide.num_audio_latents, r.silence[r.request_num_frames].shape[-1]
            )
            self.assertEqual(video[0].max().item(), 1)
            self.assertTrue(torch.equal(audio[0], r.silence[r.request_num_frames]))
            if hit:
                video[0].zero_()
                audio[0].zero_()

        with (
            TemporaryDirectory() as d,
            patch.object(
                MiniMaxH3Runner, "_prepare_guides", side_effect=make
            ) as decode,
        ):
            for file, content, hit in (
                ("a", b"abc", False),
                ("b", b"abc", True),
                ("a", b"abc", True),
                ("a", b"xyz", False),
            ):
                path = Path(d) / file
                path.write_bytes(content)
                r.input_info.guide_video_path = str(path)
                encode(hit)
            r.request_width = 128
            encode(False)
            r.request_num_frames = 39
            encode(False)
            encode(True)
            self.assertEqual(decode.call_count, 4)
            r.input_info.guide_frame_idx = 1
            r._prepare_guides()
            self.assertFalse(r.guide_decode_hit)
            self.assertEqual(decode.call_count, 5)

    def test_guide_video_never_reused(self):
        import numpy as np
        import torch
        from lightx2v.models.networks.minimax_h3.packing_ref2av import (
            MiniMaxH3PreparedGuide,
        )

        def encode(offset=0):
            guide = MiniMaxH3PreparedGuide(
                frame_index=offset,
                frames=np.zeros((22, 64, 96, 3), dtype=np.uint8),
                waveform=torch.zeros(2, 37 * 800),
                num_audio_latents=37,
            )
            _, audio = self.runner._encode_guides([guide])
            self.assertEqual(guide.num_audio_latents, 37)
            self.assertIsNone(guide.waveform)
            return audio[0]

        encode().zero_()
        self.assertTrue(torch.all(encode() == 2))
        self.assertTrue(self.runner.silence_hit)
        self.runner.audio_vae.encode.assert_not_called()
        self.assertEqual(self.runner.video_vae.encode_condition.call_count, 2)
        self.assertTrue(torch.all(encode(1) == 1))
        self.runner.input_info.guide_audio = "source"
        self.assertTrue(torch.all(encode() == 1))
        self.runner.input_info.guide_audio = "silence"
        self.runner.reference = True
        self.assertTrue(torch.all(encode() == 1))
        self.runner.reference = False
        self.runner.silence.clear()
        self.assertTrue(torch.all(encode() == 1))
        self.assertFalse(self.runner.silence_hit)
        self.assertEqual(self.runner.audio_vae.encode.call_count, 4)

    def test_cached_guide_is_pristine_and_pixel_keyed(self):
        import numpy as np
        import torch
        from lightx2v.models.networks.minimax_h3.packing_ref2av import (
            MiniMaxH3PreparedGuide,
        )

        self.runner.execution["cache_guide"] = True

        def run(value):
            frames = np.full((22, 64, 96, 3), value, dtype=np.uint8)
            g = MiniMaxH3PreparedGuide(
                frame_index=0,
                frames=frames,
                waveform=torch.zeros(2, 37 * 800),
                num_audio_latents=37,
            )
            video, audio = self.runner._encode_guides([g])
            self.assertIsNone(g.frames)
            self.assertIsNone(g.waveform)
            self.assertEqual(
                (g.num_latent_frames, g.latent_height, g.latent_width), (1, 4, 6)
            )
            self.assertEqual(g.num_audio_latents, 37)
            self.assertTrue(torch.all(audio[0] == 2))
            return video[0]

        run(0).zero_()
        self.assertFalse(self.runner.guide_vae_hit)
        self.assertTrue(torch.all(run(0) == 1))
        self.assertTrue(self.runner.guide_vae_hit)
        run(1)
        self.assertFalse(self.runner.guide_vae_hit)
        self.assertEqual(self.runner.video_vae.encode_condition.call_count, 2)

    def test_reference_cache_matches_pixels_and_restores_layout(self):
        import torch
        from lightx2v.models.networks.minimax_h3.packing_ref2av import (
            MiniMaxH3PreparedReference,
        )
        from PIL import Image

        def encode(color):
            ref = MiniMaxH3PreparedReference(
                "image", image=Image.new("RGB", (96, 64), color)
            )
            video, audio = self.runner._encode_references([ref])
            self.assertEqual(
                (ref.num_latent_frames, ref.latent_height, ref.latent_width), (1, 4, 6)
            )
            self.assertEqual(audio, [])
            return video[0]

        encode("red").zero_()
        self.assertTrue(torch.all(encode("red") == 1))
        self.assertTrue(self.runner.reference_vae_hit)
        self.runner.video_vae.encode_condition.assert_called_once()
        encode("blue")
        self.assertFalse(self.runner.reference_vae_hit)
        self.runner.reference = True
        encode("blue")
        self.assertFalse(self.runner.reference_vae_hit)
        self.assertEqual(self.runner.video_vae.encode_condition.call_count, 3)
