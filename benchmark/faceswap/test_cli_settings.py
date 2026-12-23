# SPDX-License-Identifier: Apache-2.0
"""Exercise the public service option set without model weights or a GPU."""

import argparse
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.cli import _write_deployment, parse_serve_args, serve_parser


class TestServiceSettings(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.base = [
            "--model-path",
            "model",
            "--qwen-path",
            "qwen",
            "--data-root",
            "data",
            "--lora",
            "lora",
            "--output-root",
            str(self.root),
        ]

    def parse(self, *flags):
        self.snapshot = {}
        return parse_serve_args(self.base + list(flags), snapshot=self.snapshot)

    def test_explicit_defaults(self):
        defaults = self.parse()
        provided = set(self.snapshot["options"])
        opts = []
        for action in serve_parser()._actions:
            key = action.dest
            if key in provided or key == "help":
                continue
            provided.add(key)
            name = "--" + key.replace("_", "-")
            value = getattr(defaults, key)
            if key == "no_cache":
                opts.append("--cache")
            elif isinstance(action, argparse.BooleanOptionalAction):
                if value is None:
                    value = defaults.execution.get(key, key == "optimize")
                opts.append(name if value else "--no-" + name[2:])
            elif key == "resident_blocks":
                opts.extend([name, "16"])
            elif value is None:
                opts.append("--no-" + name[2:])
            else:
                opts.extend([name, str(value)])
        result = self.parse(*opts)
        self.assertEqual(result.execution, defaults.execution)
        self.assertEqual(set(self.snapshot["options"]), provided)
        self.assertEqual(len(provided), 90)
        self.assertEqual(result.adaln, defaults.adaln)

    def test_single_gpu_kernels(self):
        script = (
            Path(__file__).resolve().parents[2]
            / "docs_always/add_new_mode/add_faceswap/cli/serve.sh"
        )
        for fused, rows in (("1", "0"), ("0", "16384")):
            env = {
                "PATH": os.environ["PATH"],
                "HOME": str(self.root),
                "GPU": "0",
                "SM89_ATTENTION": "1",
                "FFN_EPILOGUE": fused,
                "FFN_TILE_ROWS": rows,
            }
            output = subprocess.check_output(
                ["bash", str(script), "--print", "P1"], text=True, env=env
            )
            cmd = shlex.split(output.splitlines()[-1])
            args = self.parse(*cmd[cmd.index("--runtime") :])
            self.assertTrue(args.exact_only and args.adaln and args.reuse_conditions)
            self.assertTrue(args.execution["sm89_attention"])
            self.assertTrue(args.execution["exact_swiglu"])
            self.assertEqual(args.execution.get("ffn_tile_rows", 0), int(rows))
            self.assertEqual(args.execution.get("ffn_epilogue", False), fused == "1")
        for key in ("ffn_epilogue", "ffn_tile_rows", "sm89_attention"):
            self.assertNotIn(key, self.parse().execution)

    def test_dit_opt_preset_and_explicit_overrides(self):
        script = (
            Path(__file__).resolve().parents[2]
            / "docs_always/add_new_mode/add_faceswap/cli/serve.sh"
        )

        def preview(mode="P1", **overrides):
            env = {
                "PATH": os.environ["PATH"],
                "HOME": str(self.root),
                "GPU": "0" if mode == "P1" else "0,1",
            }
            env.update(overrides)
            return subprocess.run(
                ["bash", str(script), "--print", mode],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

        def parse(**overrides):
            completed = preview(**overrides)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            cmd = shlex.split(completed.stdout.splitlines()[-1])
            return self.parse(*cmd[cmd.index("--runtime") :]).execution

        original = parse()
        self.assertNotIn("qkv_bmm", original)
        self.assertTrue(parse(QKV_BMM="1")["inplace_qk"])
        self.assertTrue(parse(DIT_OPT="extended", QKV_BMM="1")["qkv_bmm"])
        self.assertEqual(original, parse(DIT_OPT="0", QKV_BMM="1"))
        self.assertEqual(original, parse(DIT_OPT="0"))
        self.assertEqual(
            original,
            parse(
                DIT_OPT="0",
                TARGET_OUTPUT="1",
                SM89_ATTENTION="1",
                SM89_WIDE_KV="64",
                FFN_EPILOGUE="1",
                FFN_EPILOGUE_MIN_ROWS="32768",
                FFN_EPILOGUE_TILE_ROWS="16384",
                SM89_STATIC="1",
                FFN_EPILOGUE_TUNED="1",
            ),
        )
        self.assertTrue(parse(SM89_ATTENTION="1")["sm89_attention"])
        for name in ("sm89_attention", "sm89_wide_kv", "ffn_epilogue", "target_output"):
            self.assertNotIn(name, original)
        optimized = parse(DIT_OPT="1")
        self.assertEqual(optimized["sm89_wide_kv"], "auto")
        self.assertEqual(parse(DIT_OPT="1", SM89_WIDE_KV="32")["sm89_wide_kv"], 32)
        self.assertEqual(optimized["ffn_epilogue_min_rows"], 32768)
        self.assertNotIn("ffn_epilogue_tuned", optimized)
        self.assertNotIn("sm89_static", optimized)
        tuned = parse(DIT_OPT="tuned", CACHE_ENTRIES="3")
        self.assertTrue(tuned["sm89_static"])
        self.assertEqual(tuned["sm89_wide_kv"], "tuned")
        self.assertTrue(tuned["ffn_epilogue_tuned"])
        self.assertEqual(tuned["pipeline_cache_entries"], 3)
        self.assertTrue(tuned["reuse_conditions"])
        extended = parse(DIT_OPT="extended")
        self.assertEqual(extended["sm89_variant"], "no_lse")
        for key in ("ffn_epilogue_mid", "inplace_qk", "dynamic_prefix"):
            self.assertTrue(extended[key])
        experiment = parse(
            DIT_OPT="extended",
            SM89_VARIANT="head_major",
            RELAXED_NORM="1",
            FUSED_RESIDUAL_GEMM="1",
            STATIC_ATTENTION="1",
            RETAIN_DESCRIBER="1",
            EARLY_DESCRIPTION="1",
            CONTENT_CACHE="1",
            RESULT_CACHE_ENTRIES="2",
            STARTUP_CACHE="all",
        )
        for key in (
            "relaxed_norm",
            "fused_residual_gemm",
            "static_attention",
            "retain_describer",
            "early_description",
            "content_cache",
        ):
            self.assertTrue(experiment[key])
        self.assertEqual(experiment["startup_cache"], "all")
        self.assertEqual(experiment["result_cache_entries"], 2)
        self.assertEqual(experiment["sm89_variant"], "head_major")
        self.assertEqual(
            tuned,
            parse(
                DIT_OPT="extended",
                CACHE_ENTRIES="3",
                SM89_VARIANT="base",
                FFN_EPILOGUE_MID="0",
                INPLACE_QK="0",
                DYNAMIC_PREFIX="0",
            ),
        )
        self.assertEqual(
            original,
            parse(
                DIT_OPT="0",
                SM89_VARIANT="head_major",
                INPLACE_QK="1",
                RELAXED_NORM="1",
                STATIC_ATTENTION="1",
                DYNAMIC_PREFIX="1",
                FFN_EPILOGUE_MID="1",
                FUSED_RESIDUAL_GEMM="1",
            ),
        )
        for settings in (
            {"STARTUP_CACHE": "yes"},
            {"RESULT_CACHE_ENTRIES": "34"},
            {"RELAXED_NORM": "2"},
            {"DIT_OPT": "extended", "SM89_VARIANT": "invalid"},
        ):
            self.assertNotEqual(preview(**settings).returncode, 0)
        self.assertEqual(
            optimized,
            parse(
                DIT_OPT="tuned",
                SM89_STATIC="0",
                SM89_WIDE_KV="auto",
                FFN_EPILOGUE_TUNED="0",
            ),
        )
        self.assertEqual(
            original,
            parse(
                DIT_OPT="tuned", SM89_ATTENTION="0", FFN_EPILOGUE="0", TARGET_OUTPUT="0"
            ),
        )
        for name in ("sm89_attention", "ffn_epilogue", "target_output", "exact_only"):
            self.assertTrue(optimized[name])
        override = parse(
            DIT_OPT="1",
            SM89_WIDE_KV="64",
            TARGET_OUTPUT="0",
            FFN_EPILOGUE_TILE_ROWS="16384",
        )
        self.assertEqual(override["sm89_wide_kv"], 64)
        self.assertEqual(override["ffn_epilogue_tile_rows"], 16384)
        self.assertNotIn("target_output", override)
        self.assertEqual(
            original,
            parse(DIT_OPT="1", TARGET_OUTPUT="0", SM89_ATTENTION="0", FFN_EPILOGUE="0"),
        )
        self.assertNotEqual(preview("P2", DIT_OPT="1").returncode, 0)
        for flags in (
            {"DIT_OPT": "2"},
            {"CACHE_ENTRIES": "0"},
            {"CACHE_ENTRIES": "33"},
            {"CACHE_ENTRIES": "-1"},
            {"SM89_STATIC": "1"},
            {"FFN_EPILOGUE_TUNED": "1"},
            {"DIT_OPT": "tuned", "SM89_STATIC": "no"},
            {"DIT_OPT": "tuned", "FFN_EPILOGUE_TUNED": "no"},
            {"SM89_WIDE_KV": "64"},
            {"DIT_OPT": "1", "FFN_EPILOGUE_TILE_ROWS": "23599"},
            {"DIT_OPT": "1", "FFN_TILE_ROWS": "16384"},
            {"DIT_OPT": "1", "FFN_EPILOGUE_MIN_ROWS": "98305"},
        ):
            self.assertNotEqual(preview(**flags).returncode, 0)

    def test_extended_worker_conflicts(self):
        for flags in (
            ("--sm89-variant", "no_lse"),
            ("--relaxed-norm",),
            ("--fused-residual-gemm",),
            ("--ffn-epilogue-mid",),
            ("--inplace-qk", "--no-reuse-invariants"),
            ("--qkv-bmm", "--no-inplace-qk"),
            ("--qkv-bmm", "--inplace-qk", "--contiguous-blocks"),
            ("--dit-sp-tuned",),
            ("--dit-sp-tuned", "--dit-tp=2", "--dit-sp=2"),
            ("--dit-sp-tuned", "--dit-sp=2", "--dit-sp-algorithm=ring"),
            ("--dit-sp-tuned", "--dit-sp=4", "--dit-sp-transport=torch"),
            ("--static-attention",),
            ("--dynamic-prefix",),
            ("--startup-cache", "lora"),
            ("--no-adaln", "--startup-cache", "adaln"),
            ("--early-description", "--no-parallel-prepare"),
            ("--no-preload", "--retain-describer"),
            ("--no-cache-guide", "--content-cache"),
            ("--trace-latents", "--result-cache-entries", "1"),
            ("--no-cache", "--result-cache-entries", "1"),
            ("--result-cache-entries", "-1"),
            ("--dit-sp", "2", "--retain-describer"),
        ):
            with (
                self.subTest(flags=flags),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.parse(*flags)

    def test_single_gpu_kernel_conflicts(self):
        for flags in (
            ("--sm89-static",),
            ("--ffn-epilogue-tuned",),
            ("--sm89-wide-kv=tuned",),
            ("--sm89-wide-kv=32",),
            ("--sm89-wide-kv=128", "--sm89-attention"),
            ("--ffn-epilogue-tile-rows=16384",),
            ("--ffn-epilogue-min-rows=32768",),
            ("--ffn-epilogue-min-rows=16383", "--ffn-epilogue"),
            ("--ffn-epilogue-min-rows=98305", "--ffn-epilogue"),
            ("--ffn-epilogue-tile-rows=16385", "--ffn-epilogue"),
            ("--ffn-epilogue-tile-rows=131072", "--ffn-epilogue"),
            ("--target-output", "--no-target-only-last-block"),
            ("--target-output", "--target-only-last-block", "--no-cache"),
            ("--target-output", "--target-only-last-block", "--fp8-projections"),
            ("--target-output", "--target-only-last-block", "--dit-sp=2"),
            ("--ffn-tile-rows=-1",),
            ("--ffn-tile-rows=16385",),
            ("--ffn-tile-rows=65792",),
            ("--ffn-tile-rows=2048",),
            ("--ffn-tile-rows=16384", "--dit-tp=2"),
            ("--ffn-tile-rows=32000", "--ffn-epilogue"),
            ("--ffn-tile-rows=32000", "--no-cache", "--adaptive-ffn"),
            ("--ffn-tile-rows=32000", "--reference"),
            ("--ffn-epilogue", "--no-cache"),
            ("--ffn-epilogue", "--no-exact-swiglu"),
            ("--ffn-epilogue", "--fp8-projections"),
            ("--sm89-attention", "--no-reuse-invariants"),
            ("--sm89-attention", "--sage-attention"),
            ("--sm89-attention", "--reference"),
            ("--sm89-attention", "--dit-sp=2"),
        ):
            with (
                self.subTest(flags=flags),
                self.assertRaises(SystemExit),
                redirect_stderr(io.StringIO()),
            ):
                self.parse(*flags)

    def test_explicit_off_and_original_bare_values(self):
        self.assertEqual(self.parse("--fp8-projections").fp8_projections, "all")
        self.assertEqual(self.parse("--sage-attention").sage_attention, "mixed")
        self.assertEqual(self.parse("--no-cache", "--bf16-gemm").bf16_gemm, "builtin")
        args = self.parse(
            "--no-reference",
            "--cache",
            "--no-operator-fusion",
            "--no-gpu-ffn",
            "--no-gpu-adaln",
            "--no-adaptive-ffn",
            "--no-fp8-projections",
            "--no-sage-attention",
            "--no-bf16-gemm",
            "--no-precompute-head",
            "--no-precompute-frames",
            "--no-precompute-video",
            "--denoise-profile=faster",
            "--no-faster-steps",
            "--dit-sp",
            "4",
            "--dit-sp-algorithm",
            "usp",
        )
        self.assertIsNone(args.faster_steps)
        self.assertFalse(args.no_cache)
        self.assertFalse(args.execution["event_offload"])
        self.assertEqual(args.execution["dit_sp_algorithm"], "usp")

    def test_exact_pipeline(self):
        from runtime.faceswap.denoising import Denoising

        for size in (2, 4, 8):
            args = self.parse(
                "--dit-sp", str(size), "--vae-parallel-size", str(size), "--exact-only"
            )
            self.assertEqual(args.execution["vae_parallel_size"], size)
            self.assertEqual(Denoising.resolve(args.execution).denoise_profile, "exact")
            for profile in ("fast", "faster"):
                with self.assertRaisesRegex(
                    ValueError, "requires denoise_profile=exact"
                ):
                    Denoising.resolve(args.execution, profile)
        self.assertNotIn("vae_parallel_size", self.parse("--dit-sp=2").execution)
        self.assertEqual(
            self.parse("--dit-sp=8", "--vae-parallel-size=2").execution[
                "vae_parallel_size"
            ],
            2,
        )

    def test_adaptive_vae_and_partial_groups(self):
        for cards in (1, 2, 4, 8):
            cfg = self.parse(f"--dit-sp={cards}", "--vae-parallel-size=auto").execution
            self.assertEqual(cfg.get("vae_parallel_size", 1), cards)
            self.assertEqual(bool(cfg.get("adaptive_vae")), cards == 8)
        for n in (3, 5, 6, 7):
            cfg = self.parse("--dit-sp=8", f"--vae-parallel-size={n}").execution
            self.assertEqual(cfg["vae_parallel_size"], n)
            self.assertNotIn("adaptive_vae", cfg)

    def test_flow_options_and_validation(self):
        config = self.parse(
            "--dit-sp=4",
            "--vae-parallel-size=4",
            "--vae-decode-size=3",
            "--parallel-prepare",
            "--gpu-guide",
            "--cache-guide",
            "--early-guide",
            "--prefetch-vl",
            "--vl-prefetch-layers=6",
            "--vae-windows=2",
            "--stream-media",
            "--pipeline-cache-entries=3",
            "--exact-only",
        ).execution
        for key in (
            "split_vae",
            "stream_media",
            "prefetch_vl",
            "early_guide",
            "exact_only",
        ):
            self.assertTrue(config[key])
        self.assertEqual(config["vae_decode_size"], 3)
        self.assertEqual(config["vl_prefetch_layers"], 6)
        self.assertEqual(config["pipeline_cache_entries"], 3)
        self.assertEqual(config["vae_windows"], 2)
        warmed = self.parse(
            "--pipeline-cache-entries=2",
            "--preload",
            "--reuse-invariants",
            "--reuse-conditions",
            "--precompute-head",
            "head.png",
            "1024",
            "576",
            "42",
            "--precompute-frames=90",
        ).execution
        self.assertEqual(warmed["pipeline_cache_entries"], 2)
        self.assertEqual(warmed["precompute_frames"], 90)
        for opts in (
            ("--vl-prefetch-layers=51",),
            ("--pipeline-cache-entries=0",),
            ("--pipeline-cache-entries=2", "--no-cache"),
            ("--pipeline-cache-entries=2", "--reference"),
            ("--stream-media",),
            ("--dit-sp=2", "--vae-parallel-size=2", "--vae-decode-size=4"),
            (
                "--dit-sp=4",
                "--vae-parallel-size=2",
                "--early-guide",
                "--parallel-prepare",
                "--no-gpu-guide",
            ),
            (
                "--dit-sp=4",
                "--vae-parallel-size=2",
                "--prefetch-vl",
                "--no-parallel-prepare",
            ),
        ):
            with (
                self.subTest(opts=opts),
                self.assertRaises(SystemExit),
                redirect_stderr(io.StringIO()),
            ):
                self.parse(*opts)

    def test_pipeline_presets(self):
        script = (
            Path(__file__).resolve().parents[2]
            / "docs_always/add_new_mode/add_faceswap/cli/serve.sh"
        )
        for size in (1, 2, 4, 8):
            with self.subTest(size=size):
                env = dict(
                    os.environ,
                    GPU=",".join(map(str, range(size))),
                    VL_PIN="0",
                    VAE_GPUS="",
                )
                output = subprocess.check_output(
                    ["bash", str(script), "--print", f"P{size}"], text=True, env=env
                )
                cmd = shlex.split(output.splitlines()[-1])
                args = self.parse(*cmd[cmd.index("--runtime") :])
                self.assertTrue(args.exact_only)
                self.assertEqual(args.denoise_profile, "exact")
                self.assertEqual(args.dit_tp, 1)
                self.assertEqual(args.dit_sp, size)
                self.assertEqual(args.vae_parallel_size, "auto" if size == 8 else size)
                self.assertEqual(args.dit_sp_transport, "p2p" if size == 8 else "torch")
                self.assertNotIn("dit_sp_tuned", args.execution)
                self.assertTrue(args.stage_conditioner)
                self.assertFalse(args.pin_conditioner)
                self.assertFalse(args.sage_attention or args.fp8_projections)
                if size > 1:
                    output = subprocess.check_output(
                        ["bash", str(script), "--print", f"P{size}"],
                        text=True,
                        env=dict(env, SP_TUNED="1"),
                    )
                    cmd = shlex.split(output.splitlines()[-1])
                    tuned = self.parse(*cmd[cmd.index("--runtime") :])
                    self.assertTrue(
                        tuned.exact_only and tuned.execution["dit_sp_tuned"]
                    )
                    self.assertEqual(
                        tuned.dit_sp_transport, "torch" if size == 2 else "p2p"
                    )
                    env["VL_PIN"] = "1"
                    output = subprocess.check_output(
                        ["bash", str(script), "--print", f"P{size}"], text=True, env=env
                    )
                    cmd = shlex.split(output.splitlines()[-1])
                    args = self.parse(*cmd[cmd.index("--runtime") :])
                    self.assertFalse(args.stage_conditioner)
                    self.assertTrue(args.pin_conditioner)
                    env.update(
                        FACESWAP_PIPELINE="1",
                        FACESWAP_RUNTIME="direct",
                        EARLY_GUIDE="1",
                        PREFETCH_VL="1",
                        VL_PREFETCH_LAYERS="5",
                        SPLIT_VAE="1",
                        VAE_DECODE_GPUS="2",
                        VAE_WINDOWS="2",
                        STREAM_MEDIA="1",
                        CACHE_ENTRIES="3",
                    )
                    output = subprocess.check_output(
                        ["bash", str(script), "--print", f"P{size}"], text=True, env=env
                    )
                    self.assertIn("export FACESWAP_PIPELINE=1", output)
                    cmd = shlex.split(output.splitlines()[-1])
                    args = self.parse(*cmd[cmd.index("--runtime") :])
                    self.assertEqual(args.runtime, "direct")
                    self.assertTrue(args.early_guide and args.prefetch_vl)
                    self.assertTrue(args.split_vae and args.stream_media)
                    self.assertEqual(args.vl_prefetch_layers, 5)
                    self.assertEqual(args.vae_decode_size, 2)
                    self.assertEqual(args.vae_windows, 2)
                    self.assertEqual(args.pipeline_cache_entries, 3)
                    self.assertTrue(args.exact_only)
        for width in ("auto", "3", "5"):
            with self.subTest(width=width):
                env = dict(
                    os.environ, GPU="0,1,2,3,4,5,6,7", VL_PIN="0", VAE_GPUS=width
                )
                output = subprocess.check_output(
                    ["bash", str(script), "--print", "P8"], text=True, env=env
                )
                cmd = shlex.split(output.splitlines()[-1])
                args = self.parse(*cmd[cmd.index("--runtime") :])
                self.assertEqual(str(args.vae_parallel_size), width)
                self.assertEqual(
                    bool(args.execution.get("adaptive_vae")), width == "auto"
                )
                self.assertTrue(args.exact_only)

    def test_conflicts(self):
        for flags in (
            ("--vae-parallel-size=2",),
            ("--dit-sp=8", "--vae-parallel-size=0"),
            ("--dit-sp=8", "--vae-parallel-size=9"),
            ("--dit-sp=2", "--vae-parallel-size=4"),
            ("--exact-only", "--denoise-profile=fast"),
            ("--exact-only", "--fp8-projections=ffn"),
            ("--exact-only", "--sage-attention"),
            ("--cache", "--no-cache"),
            ("--resident-blocks", "16", "--resident-blocks=0"),
            ("--no-fused-norm", "--fused-norm"),
            ("--fp8-projections=ffn", "--no-fp8-projections"),
            ("--no-cache", "--gpu-ffn", "--gpu-adaln"),
            ("--denoise-profile=fast", "--no-cache"),
            ("--dit-tp=2", "--reference"),
        ):
            with (
                self.subTest(flags=flags),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.parse(*flags)

    def test_snapshot_omits_signed_locations(self):
        signed = "https://example.test/head.png?sig=private-value"
        args = self.parse("--precompute-head", signed, "1024", "576", "42")
        record = (self.root / _write_deployment(args, self.snapshot)).read_text()
        self.assertNotIn("private-value", record)
        self.assertEqual(args.precompute_head[0], signed)
        self.assertEqual(
            json.loads(record)["resolved"]["precompute_head"][0], "[redacted]"
        )

    def test_private_snapshot_for_lazy_and_preloaded(self):
        with patch.dict(
            os.environ,
            {
                "SGLANG_S3_ACCESS_KEY_ID": "test-never-save",
                "SGLANG_S3_SECRET_ACCESS_KEY": "test-never-save",
                "FACESWAP_ALLOWED_ORIGINS": "https://example.test/?sig=test-never-save",
                "NVIDIA_VISIBLE_DEVICES": "2,3",
            },
        ):
            paths = []
            for flag in ("--no-preload", "--preload"):
                args = self.parse(flag)
                path = self.root / _write_deployment(args, self.snapshot)
                paths.append(path)
                text = path.read_text()
                self.assertNotIn("test-never-save", text)
                self.assertEqual(path.stat().st_mode & 0o077, 0)
                record = json.loads(text)
                self.assertTrue(record["environment"]["cloud_storage_configured"])
                self.assertEqual(record["options"]["preload"], flag)
                self.assertIsNone(record["requested"]["optimize"])
                self.assertEqual(record["resolved"]["optimize"], args.preload)
                self.assertEqual(
                    record["resolved"]["resident_blocks"], 16 if args.preload else 0
                )
                self.assertEqual(record["environment"]["NVIDIA_VISIBLE_DEVICES"], "2,3")
                self.assertEqual(record["execution"], args.execution)
            self.assertNotEqual(*paths)
            self.assertTrue(all(p.exists() for p in paths))
