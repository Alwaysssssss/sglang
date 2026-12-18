# SPDX-License-Identifier: Apache-2.0
"""Exercise the public service option set without model weights or a GPU."""

import argparse
import io
import json
import os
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
        self.assertEqual(len(provided), 56)
        self.assertEqual(result.adaln, defaults.adaln)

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

    def test_conflicts(self):
        for flags in (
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
