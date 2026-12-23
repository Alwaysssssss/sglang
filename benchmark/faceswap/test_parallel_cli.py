# SPDX-License-Identifier: Apache-2.0
"""FaceSwap parallel deployment checks without launching a container or CUDA."""

import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.cli import (
    _configure_allocator,
    add_preload_args,
    build_pipeline,
    validate_preload_args,
)
from runtime.faceswap.image_worker import (
    ENGINE_DEVICES,
    ENGINE_PYTHON,
    ImageEngine,
    model_env,
)
from runtime.faceswap.loading import conditioner_pin_stats
from runtime.faceswap.native import server_args
from runtime.faceswap.pipeline import FaceSwapEngine

ALLOCATOR = "PYTORCH_CUDA_ALLOC_CONF"
PINNED = "pinned_use_cuda_host_register:True,pinned_num_register_threads:8"


class TestParallelCLI(unittest.TestCase):
    def parse(self, *flags, preload=True):
        parser = argparse.ArgumentParser()
        parser.add_argument("--reference", action="store_true")
        add_preload_args(parser, default=preload)
        args = parser.parse_args(flags)
        validate_preload_args(parser, args)
        return args

    def test_single_device_defaults(self):
        defaults = self.parse()
        self.assertEqual((defaults.dit_tp, defaults.dit_sp), (1, 1))
        self.assertEqual(defaults.dit_sp_transport, "torch")
        self.assertEqual(defaults.dit_sp_algorithm, "ulysses")
        single = defaults.execution
        self.assertEqual(self.parse("--dit-sp=1", "--dit-tp=1").execution, single)
        self.assertNotIn("dit_tp", single)
        self.assertNotIn("dit_sp", single)
        self.assertNotIn("dit_sp_transport", single)
        self.assertNotIn("dit_sp_algorithm", single)
        self.assertTrue(single["event_offload"])
        self.assertEqual(single["resident_blocks"], 16)

    def test_parallel_preload_defaults_and_overrides(self):
        for default, flags, expected in (
            (False, [], False),
            (False, ["--preload"], True),
            (True, [], True),
            (True, ["--no-preload"], False),
        ):
            with self.subTest(default=default, flags=flags):
                args = self.parse("--dit-sp=2", *flags, preload=default)
                self.assertEqual(args.preload, expected)
                self.assertEqual((args.dit_tp, args.dit_sp), (1, 2))
                self.assertEqual(args.execution["denoise_profile"], "exact")
                self.assertEqual(args.execution["cache_guide"], expected)
                self.assertFalse(args.execution["event_offload"])
                self.assertEqual(args.execution["resident_blocks"], 0)
                self.assertFalse(args.execution["reuse_invariants"])
                self.assertNotIn("no_cache", args.execution)

    def test_parallel_profiles(self):
        for tp, sp in (
            (1, 2),
            (2, 1),
            (1, 4),
            (4, 1),
            (2, 2),
            (1, 8),
            (8, 1),
            (2, 4),
            (4, 2),
        ):
            for profile in ("exact", "fast", "faster"):
                with self.subTest(tp=tp, sp=sp, profile=profile):
                    args = self.parse(
                        f"--dit-tp={tp}",
                        "--dit-sp",
                        str(sp),
                        "--denoise-profile",
                        profile,
                    )
                    execution = args.execution
                    self.assertNotIn("dit_sp_transport", execution)
                    self.assertEqual(execution["dit_tp"], tp)
                    self.assertEqual(execution["dit_sp"], sp)
                    self.assertEqual(execution["denoise_profile"], profile)
                    self.assertTrue(args.adaln)
                    self.assertTrue(execution["cache_guide"])
                    self.assertFalse(execution["resident_blocks"])
                    self.assertFalse(execution["event_offload"])
                    self.assertFalse(execution["reuse_invariants"])
                    self.assertFalse(
                        any(v for k, v in execution.items() if k.startswith("exact_"))
                    )

    def test_sp_transport(self):
        for sp in (2, 4, 8):
            with self.subTest(sp=sp):
                flags = [f"--dit-sp={sp}", "--denoise-profile=fast"]
                default = self.parse(*flags).execution
                torch = self.parse(*flags, "--dit-sp-transport=torch").execution
                p2p = self.parse(*flags, "--dit-sp-transport", "p2p").execution
                self.assertEqual(torch, default)
                self.assertEqual(p2p, dict(default, dit_sp_transport="p2p"))

    def test_sp_algorithms(self):
        for sp in (2, 4, 8):
            flags = [f"--dit-sp={sp}", "--denoise-profile=faster", "--faster-steps=9"]
            default = self.parse(*flags).execution
            self.assertEqual(
                self.parse(*flags, "--dit-sp-algorithm=ulysses").execution, default
            )
            algorithms = ["hidden", "kv", "ring"]
            if sp == 4:
                algorithms.append("usp")
            for algorithm in algorithms:
                for transport in ("torch", "p2p"):
                    with self.subTest(sp=sp, algorithm=algorithm, transport=transport):
                        args = self.parse(
                            *flags,
                            f"--dit-sp-algorithm={algorithm}",
                            f"--dit-sp-transport={transport}",
                        )
                        self.assertEqual(args.execution["dit_sp_algorithm"], algorithm)
                        self.assertEqual(args.execution["faster_steps"], 9)
                        self.assertEqual(
                            args.execution.get("dit_sp_transport", "torch"), transport
                        )
        for flags in (
            ("--dit-sp-algorithm=hidden",),
            ("--dit-sp-algorithm=kv", "--dit-tp=2"),
            ("--dit-sp-algorithm=ring", "--dit-sp=1"),
            ("--dit-sp-algorithm=usp", "--dit-sp=2"),
            ("--dit-sp-algorithm=usp", "--dit-sp=8"),
            ("--dit-sp-algorithm=usp", "--dit-sp=4", "--dit-tp=2"),
            ("--dit-sp-algorithm=unknown", "--dit-sp=2"),
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse(*flags)

    def test_invalid_sp_transport(self):
        for tp, sp, transport in (
            (1, 1, "p2p"),
            (2, 1, "p2p"),
            (2, 2, "p2p"),
            (2, 4, "p2p"),
            (1, 2, "unknown"),
        ):
            with (
                self.subTest(tp=tp, sp=sp, transport=transport),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.parse(
                    f"--dit-tp={tp}",
                    f"--dit-sp={sp}",
                    f"--dit-sp-transport={transport}",
                )

    def test_no_cache_and_independent_optimizations(self):
        flags = [
            "--pin-before-merge",
            "--stage-conditioner",
            "--parallel-prepare",
            "--gpu-guide",
            "--overlap-encoders",
            "--fused-vae-encoder",
            "--fused-vae-decoder",
            "--parallel-post",
        ]
        for preload in (True, False):
            args = self.parse(
                "--dit-tp=2",
                "--denoise-profile=exact",
                "--no-cache",
                *flags,
                preload=preload,
            )
            self.assertFalse(args.adaln)
            self.assertTrue(args.execution["no_cache"])
            self.assertFalse(args.execution["cache_guide"])
            for flag in flags:
                self.assertTrue(args.execution[flag[2:].replace("-", "_")])

    def test_conditioner_pinning(self):
        for conflict in ("--stage-conditioner", "--reference"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse("--pin-conditioner", conflict)
        for flags, expected in (
            ([], False),
            (["--no-pin-conditioner", "--stage-conditioner"], False),
            (["--pin-conditioner", "--no-stage-conditioner"], True),
            (["--pin-conditioner", "--dit-sp=8", "--no-cache"], True),
        ):
            with self.subTest(flags=flags):
                args = self.parse(*flags, preload=False)
                self.assertEqual(args.execution.get("pin_conditioner", False), expected)
                args.data_root = args.output_root = args.faceswap_root = Path.cwd()
                args.model_path = args.qwen_path = args.lora = Path.cwd()
                original = SimpleNamespace(
                    CONFIG_TEMPLATE={"text_encoder_cpu_offload": True},
                    check_lora=lambda path: None,
                )
                with patch.dict(sys.modules, infer_headswap=original):
                    engine = FaceSwapEngine(args)
                self.assertEqual(engine.config["text_encoder_host_pinned"], expected)
                self.assertTrue(engine.config["text_encoder_cpu_offload"])
                self.assertNotIn("text_encoder_host_pinned", original.CONFIG_TEMPLATE)

    def test_conditioner_pinning_reports_partial_fallback(self):
        def weight(size, pinned):
            return SimpleNamespace(
                device=SimpleNamespace(type="cpu"),
                nbytes=size,
                is_pinned=lambda: pinned,
            )

        constant = SimpleNamespace(device=SimpleNamespace(type="cuda"))
        layers = [
            SimpleNamespace(state_dict=lambda: {"w": weight(24, True), "c": constant}),
            SimpleNamespace(state_dict=lambda: {"w": weight(16, False)}),
        ]
        encoder = SimpleNamespace(
            text_encoder=SimpleNamespace(layers=layers, embed_tokens=weight(64, False))
        )
        self.assertEqual(
            conditioner_pin_stats(encoder),
            {"conditioner_layer_bytes": 40, "conditioner_pinned_bytes": 24},
        )

    def test_incompatible_flags(self):
        for flag in (
            "--dit-sp=0",
            "--dit-sp=-1",
            "--dit-sp=3",
            "--dit-sp=8",
            "--reference",
            "--no-optimize",
            "--sage-attention",
            "--fp8-projections",
            "--bf16-gemm",
            "--verify-bf16-gemm",
            "--operator-fusion",
            "--fused-norm",
            "--target-only-last-block",
            "--gpu-ffn",
            "--gpu-adaln",
            "--adaptive-ffn",
            "--event-offload",
            "--split-prefetch",
            "--contiguous-blocks",
            "--resident-blocks=1",
            "--exact-swiglu",
            "--exact-qk-rope",
            "--reuse-invariants",
            "--reuse-conditions",
        ):
            with (
                self.subTest(flag=flag),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.parse("--dit-tp=2", "--denoise-profile=exact", flag)

    def test_parallel_product_above_eight(self):
        for tp, sp in ((2, 8), (4, 4), (8, 2), (4, 8), (8, 4), (8, 8)):
            with (
                self.subTest(tp=tp, sp=sp),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.parse(f"--dit-tp={tp}", f"--dit-sp={sp}")

    def test_visibility_checked_before_weight_loading(self):
        def count():
            self.assertEqual(os.environ[ALLOCATOR], "expandable_segments:False")
            return 1

        torch = SimpleNamespace(cuda=SimpleNamespace(device_count=count))
        for preload, sp in ((False, 1), (True, 2), (False, 4)):
            with (
                self.subTest(preload=preload),
                patch.dict(sys.modules, torch=torch),
                patch.dict(os.environ, clear=True),
                self.assertRaisesRegex(RuntimeError, f"requires {2 * sp} visible CUDA"),
            ):
                build_pipeline(
                    self.parse("--dit-tp=2", f"--dit-sp={sp}", preload=preload)
                )

    def test_allocator_preserves_other_options(self):
        execution = self.parse("--dit-sp=4").execution
        unsafe = f"expandable_segments:True,{PINNED}"
        safe = f"expandable_segments:False,{PINNED}"
        with patch.dict(os.environ, {ALLOCATOR: unsafe}), patch.dict(sys.modules):
            sys.modules.pop("torch", None)
            self.assertEqual(_configure_allocator(execution), 4)
            self.assertEqual(os.environ[ALLOCATOR], safe)
            sys.modules["torch"] = SimpleNamespace()
            self.assertEqual(_configure_allocator(execution), 4)
            self.assertEqual(os.environ[ALLOCATOR], safe)
            # Exchange handles live runtimes and needs the original setting.
            os.environ[ALLOCATOR] = unsafe
            _configure_allocator(execution)
            self.assertEqual(os.environ[ALLOCATOR], unsafe)
        with patch.dict(os.environ, clear=True):
            _configure_allocator({})
            self.assertEqual(os.environ[ALLOCATOR], "expandable_segments:True")
            os.environ[ALLOCATOR] = PINNED
            _configure_allocator({})
            self.assertEqual(os.environ[ALLOCATOR], PINNED)

    def test_model_worker_environment(self):
        env = {
            "CUDA_VISIBLE_DEVICES": "0",
            "NVIDIA_VISIBLE_DEVICES": "2,4,5,7",
            ENGINE_DEVICES: "0,1,2,3",
            ENGINE_PYTHON: "/opt/conda/bin/python",
            ALLOCATOR: f"expandable_segments:False,{PINNED}",
            "RANK": "0",
            "WORLD_SIZE": "1",
        }
        with patch.dict(os.environ, env):
            child = model_env()
            self.assertEqual(child["CUDA_VISIBLE_DEVICES"], "0,1,2,3")
            self.assertEqual(child["NVIDIA_VISIBLE_DEVICES"], "2,4,5,7")
            self.assertEqual(child[ALLOCATOR], env[ALLOCATOR])
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")
            for key in (ENGINE_DEVICES, ENGINE_PYTHON, "RANK", "WORLD_SIZE"):
                self.assertNotIn(key, child)

    def test_native_sp_transport(self):
        args = self.parse(
            "--dit-sp=4", "--dit-sp-transport=p2p", "--dit-sp-algorithm=ring"
        )
        args.data_root = args.output_root = args.faceswap_root = Path.cwd()
        args.model_path = args.qwen_path = args.lora = Path.cwd()
        modules = {
            "sglang.multimodal_gen.configs.pipeline_configs.faceswap": SimpleNamespace(
                FaceSwapPipelineConfig=SimpleNamespace
            ),
            "sglang.multimodal_gen.runtime.server_args": SimpleNamespace(
                ServerArgs=SimpleNamespace(from_kwargs=SimpleNamespace)
            ),
        }
        with patch.dict(sys.modules, modules):
            native = server_args(args)
        self.assertEqual(native.num_gpus, 1)
        self.assertEqual(native.pipeline_config.execution, args.execution)

    def test_controller_forwards_both_preload_modes(self):
        # The controller has only one visible GPU. The child checks the full
        # mask after starting a fresh interpreter, including for cold batches.
        env = {
            ENGINE_PYTHON: "/opt/conda/bin/python",
            ENGINE_DEVICES: "0,1",
            "CUDA_VISIBLE_DEVICES": "0",
        }
        for flag, preload in (("--preload", True), ("--no-preload", False)):
            args = self.parse("--dit-sp=2", "--dit-sp-transport=p2p", flag)
            args.data_root = args.output_root = args.faceswap_root = Path.cwd()
            args.model_path = args.qwen_path = args.lora = Path.cwd()
            with (
                patch.dict(os.environ, env),
                patch.dict(sys.modules, torch=SimpleNamespace()),
                patch.object(ImageEngine, "_start") as start,
            ):
                engine = build_pipeline(args)
                start.assert_called_once()
                self.assertEqual(engine.deployment["preload"], preload)
                deployment = json.loads(json.dumps(engine.deployment))
                self.assertEqual(deployment["execution"], args.execution)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")

    def test_launcher_device_masks(self):
        # Replace docker with an argv printer. A non-contiguous host mask must
        # never become the CUDA ordinal list inside the container.
        launcher = Path(__file__).with_name("run.sh")
        with tempfile.TemporaryDirectory() as tmp:
            docker = Path(tmp) / "docker"
            docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            docker.chmod(0o755)
            (Path(tmp) / "bin").mkdir()
            (Path(tmp) / "bin/python3").symlink_to(sys.executable)
            env = dict.fromkeys(
                (
                    "HOME",
                    "OUT_ROOT",
                    "FACESWAP_ROOT",
                    "MODEL_PATH",
                    "QWEN_PATH",
                    "DATA_DIR",
                ),
                tmp,
            )
            env.update(PATH=tmp + os.pathsep + os.defpath, LORA=str(docker))

            def launch(mask, *flags, **extra):
                return subprocess.check_output(
                    ["bash", str(launcher), *flags],
                    env=dict(env, GPU=mask, **extra),
                    text=True,
                ).splitlines()

            single = launch("2", "serve")
            self.assertIn("CUDA_VISIBLE_DEVICES=0", single)
            self.assertIn(f"{ALLOCATOR}=expandable_segments:True", single)
            self.assertNotIn(f"{ENGINE_PYTHON}=/opt/conda/bin/python", single)
            defaults = launch("2,4", "serve", "--dit-tp=1", "--dit-sp=1")
            self.assertIn("CUDA_VISIBLE_DEVICES=0", defaults)
            self.assertNotIn(f"{ENGINE_DEVICES}=0,1", defaults)
            self.assertIn(f"{ALLOCATOR}=expandable_segments:True", defaults)
            insufficient = launch("2", "batch", "--dit-tp=2")
            self.assertIn("CUDA_VISIBLE_DEVICES=0", insufficient)
            self.assertIn(f"{ALLOCATOR}=expandable_segments:False", insufficient)
            mask = "0,1,2,3,4,5,6,7"
            eight = launch(mask, "serve", "--dit-sp=8")
            self.assertIn("CUDA_VISIBLE_DEVICES=0", eight)
            self.assertIn(f"{ENGINE_DEVICES}={mask}", eight)
            self.assertIn(f"{ALLOCATOR}=expandable_segments:False", eight)
            direct = launch(mask, "batch", "--dit-tp", "8")
            self.assertIn(f"CUDA_VISIBLE_DEVICES={mask}", direct)
            self.assertIn(f"{ALLOCATOR}=expandable_segments:False", direct)
            for args in (("batch",), ("bench-sp-fast",), ("serve", "--runtime=direct")):
                direct = launch("3,6", *args, "--dit-sp=2", SGLANG_CONTROLLER_ROOT=tmp)
                self.assertIn("NVIDIA_VISIBLE_DEVICES=3,6", direct)
                self.assertIn("CUDA_VISIBLE_DEVICES=0,1", direct)
                self.assertNotIn(f"{ENGINE_DEVICES}=0,1", direct)
                self.assertIn(f"{ALLOCATOR}=expandable_segments:False", direct)
                self.assertNotIn(f"{ENGINE_PYTHON}=/opt/conda/bin/python", direct)
            for args in (("batch", "--via-pipeline"), ("serve",)):
                for controller in ("", tmp):
                    native = launch(
                        "2,4,5,7",
                        *args,
                        "--dit-tp",
                        "2",
                        "--dit-sp",
                        "2",
                        "--pin-before-merge",
                        SGLANG_CONTROLLER_ROOT=controller,
                    )
                    self.assertIn("NVIDIA_VISIBLE_DEVICES=2,4,5,7", native)
                    self.assertIn("CUDA_VISIBLE_DEVICES=0", native)
                    self.assertIn(f"{ENGINE_DEVICES}=0,1,2,3", native)
                    self.assertEqual(
                        native.count(f"{ENGINE_PYTHON}=/opt/conda/bin/python"), 1
                    )
                    self.assertIn(
                        f"{ALLOCATOR}=expandable_segments:False,{PINNED}", native
                    )
                    entrypoint = native[native.index("--entrypoint") + 1]
                    expected = (
                        "/sglang/controller/bin/python3"
                        if controller
                        else "/opt/conda/bin/python"
                    )
                    self.assertEqual(entrypoint, expected)
