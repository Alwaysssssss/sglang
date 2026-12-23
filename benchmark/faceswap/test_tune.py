# SPDX-License-Identifier: Apache-2.0
"""Validate paired benchmarking without loading the model or requiring a GPU."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
if __package__:
    from . import tune
else:
    import tune


class TestPaired(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = SimpleNamespace(
            case="case1_022f", samples=1, reference_root=self.root
        )
        self.engine = Mock(output_root=self.root, data_root=self.root)
        self.metrics = dict.fromkeys(tune.bench._METRICS, 1.0)
        self.metrics.update(
            num_frames=22,
            description_hit=True,
            conditioner_hit=True,
            reference_vae_hit=True,
        )
        self.argv = [
            "tune.py",
            "--paired",
            "--no-event-offload",
            "--data-root",
            "data",
            "--output-root",
            "out",
            "--model-path",
            "model",
            "--lora",
            "lora",
            "--qwen-path",
            "qwen",
            "--reference-root",
            "reference",
        ]

    def run_pair(self, *, mismatch=False, trace=True):
        def run(request, job_id, progress):
            folder = self.root / job_id
            folder.mkdir()
            (folder / "result.mp4").write_bytes(b"result")
            item = {"shape": [1], "dtype": "torch.float32", "sha256": "0" * 64}
            steps = [{"step": i + 1, "video": item, "audio": item} for i in range(29)]
            if mismatch and self.engine.run.call_count == 2:
                steps[12]["audio"] = {**item, "sha256": "1" * 64}
            (folder / "latents.json").write_text(json.dumps({"steps": steps}))
            return self.metrics

        self.engine.run.side_effect = run
        data = {"video": "src.mp4", "head_image": "head.png", "num_frames": 22}
        with (
            patch.object(tune.bench, "inspect_case", return_value=data),
            patch.object(tune.bench.parity, "compare", return_value={"passed": True}),
            patch.object(tune, "configure_execution", return_value={}),
            patch.dict(sys.modules, {"torch": Mock()}),
            redirect_stdout(io.StringIO()),
        ):
            rc = tune.paired(self.engine, self.args, {"trace_latents": trace})
        report = json.loads(next(self.root.glob("paired-*.json")).read_text())
        self.assertEqual(report["passed"], rc == 0)
        return report

    def test_paired_trace(self):
        report = self.run_pair()
        self.assertTrue(report["passed"])
        self.assertEqual(report["traces"][0]["steps"], 29)
        self.assertNotEqual(report["previous"][0]["id"], report["optimized"][0]["id"])

    def test_latent_mismatch_despite_output_parity(self):
        report = self.run_pair(mismatch=True)
        self.assertFalse(report["passed"])
        self.assertEqual(report["traces"][0]["first_different_step"], 13)

    def test_missed_reference(self):
        self.metrics["conditioner_hit"] = False
        del self.metrics["description_hit"]
        self.metrics["reference_vae_hit"] = False
        report = self.run_pair(trace=False)
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["previous"][0]["missing_hits"]), 3)
        self.assertFalse(report["optimized"])

    def test_cli_validates_before_loading(self):
        head = ["--precompute-head", "head.png", "1024", "576", "42"]
        with (
            patch.object(tune, "build_pipeline", return_value=self.engine) as build,
            patch.object(tune.bench, "inspect_case"),
            patch.object(tune, "paired", return_value=0) as paired,
            redirect_stderr(io.StringIO()),
        ):
            for extra in ([], [*head[:-1], "41"]):
                with (
                    patch.object(sys, "argv", self.argv + extra),
                    self.assertRaises(SystemExit),
                ):
                    tune.main()
            build.assert_not_called()
            with patch.object(sys, "argv", self.argv + head):
                self.assertEqual(tune.main(), 0)
            self.assertFalse(paired.call_args.args[2]["event_offload"])

    def test_profile_requires_matching_sweep(self):
        base = [a for a in self.argv if a not in ("--paired", "--no-event-offload")]
        with (
            patch.object(tune, "build_pipeline") as build,
            redirect_stderr(io.StringIO()),
        ):
            for extra in (["--paired"], ["--counts", "0", "8"]):
                with (
                    patch.object(
                        sys,
                        "argv",
                        base + ["--profile-step", "--resident-blocks", "16", *extra],
                    ),
                    self.assertRaises(SystemExit),
                ):
                    tune.main()
            build.assert_not_called()

    def test_adaptive_step_requires_no_video_or_reference(self):
        argv = [
            self.argv[0],
            *self.argv[3:-2],
            "--denoise-profile",
            "exact",
            "--fused-norm",
            "--target-only-last-block",
            "--no-cache",
        ]
        with (
            patch.object(tune, "build_pipeline", return_value=self.engine) as build,
            patch.object(tune.bench, "inspect_case", return_value={}),
            patch.object(tune, "ffn_step") as step,
            redirect_stderr(io.StringIO()),
        ):
            for extra in ([], ["--adaptive-only"], ["--ffn-step"], ["--adaptive-ffn"]):
                with (
                    patch.object(sys, "argv", argv + extra),
                    self.assertRaises(SystemExit),
                ):
                    tune.main()
            build.assert_not_called()
            self.engine.run.side_effect = lambda *_: self.engine.runner.run_segment()
            args = [*argv, "--ffn-step", "--adaptive-ffn", "--adaptive-only"]
            with patch.object(sys, "argv", args):
                self.assertEqual(tune.main(), 0)
            step.assert_called_once()
            self.assertTrue(step.call_args.kwargs["adaptive_only"])
            self.engine.close.assert_called_once()

            with patch.object(
                sys, "argv", [*argv, "--kernel-step", "--ffn-tile-rows", "16384"]
            ):
                self.assertEqual(tune.main(), 0)
            options = build.call_args.args[0].execution
            self.assertTrue(options["no_cache"])
            self.assertEqual(options["ffn_tile_rows"], 16384)

    def test_cached_kernel_step(self):
        argv = [
            self.argv[0],
            *self.argv[3:-2],
            "--cache",
            "--exact-only",
            "--reuse-invariants",
            "--sm89-attention",
            "--ffn-epilogue",
        ]
        with (
            patch.object(tune, "build_pipeline", return_value=self.engine) as build,
            patch.object(tune.bench, "inspect_case", return_value={}),
            patch.object(tune, "ffn_step") as step,
            redirect_stderr(io.StringIO()),
        ):
            for extra in (
                ["--reference-root", "reference"],
                ["--kernel-step", "--profile-step"],
                ["--kernel-step", "--paired"],
                ["--kernel-step", "--kernel-baseline", "sm89"],
                ["--kernel-baseline", "sm89", "--sm89-wide-kv", "32"],
                ["--kernel-step", "--kernel-baseline", "sm89", "--no-ffn-epilogue"],
                ["--kernel-step", "--kernel-baseline", "dit-opt", "--sm89-static"],
            ):
                with (
                    patch.object(sys, "argv", argv + extra),
                    self.assertRaises(SystemExit),
                ):
                    tune.main()
            build.assert_not_called()
            self.engine.run.side_effect = lambda *_: self.engine.runner.run_segment()
            with patch.object(sys, "argv", [*argv, "--kernel-step", "--samples", "4"]):
                self.assertEqual(tune.main(), 0)
            options = build.call_args.args[0].execution
            for name in (
                "sm89_attention",
                "ffn_epilogue",
                "exact_swiglu",
                "reuse_invariants",
            ):
                self.assertTrue(options[name])
            self.assertEqual(step.call_args.args[2], 4)
            self.assertEqual(step.call_args.kwargs["baseline"], "p1")
            self.engine.close.assert_called_once()
            compare = [
                "--kernel-step",
                "--kernel-baseline",
                "sm89",
                "--sm89-wide-kv",
                "32",
                "--ffn-epilogue-min-rows",
                "32768",
                "--target-only-last-block",
                "--target-output",
            ]
            with patch.object(sys, "argv", argv + compare):
                self.assertEqual(tune.main(), 0)
            self.assertEqual(step.call_args.kwargs["baseline"], "sm89")
            options = build.call_args.args[0].execution
            self.assertEqual(options["sm89_wide_kv"], 32)
            self.assertTrue(options["target_output"])
            self.assertEqual(options["ffn_epilogue_min_rows"], 32768)
            compare[2] = "dit-opt"
            compare[4] = "tuned"
            with patch.object(
                sys, "argv", argv + compare + ["--sm89-static", "--ffn-epilogue-tuned"]
            ):
                self.assertEqual(tune.main(), 0)
            self.assertEqual(step.call_args.kwargs["baseline"], "dit-opt")
            options = build.call_args.args[0].execution
            self.assertEqual(options["sm89_wide_kv"], "tuned")
            self.assertTrue(options["sm89_static"] and options["ffn_epilogue_tuned"])

    def test_kernel_hits_ignore_inactive_requests(self):
        hits = tune._kernel_hits(
            {"sm89_calls": 0, "sm89_fallbacks": 50},
            {
                "ffn_tiling": {"tiled_calls": 0},
                "ffn_epilogue": {"fallback": "self_check"},
            },
        )
        self.assertFalse(any(hits.values()))
        self.assertEqual(
            tune._kernel_hits({"sm89_calls": 50}, {"ffn_epilogue": {"calls": 49}}),
            {"sm89": True, "tiled": False, "epilogue": True},
        )
        self.assertTrue(
            tune._kernel_hits({}, {"ffn_tiling": {"tiled_calls": 49}})["tiled"]
        )

    def test_kernel_step_fixes_residency_and_releases_on_error(self):
        runner = self.engine.runner
        with (
            patch.object(
                tune, "prepare_residency", return_value={"resident_blocks": 16}
            ) as prepare,
            patch.object(
                tune, "_measure_kernels", side_effect=ValueError("failed")
            ) as measure,
            self.assertRaisesRegex(ValueError, "failed"),
        ):
            tune.ffn_step(runner, self.root, 4)
        prepare.assert_called_once_with(runner)
        measure.assert_called_once_with(
            runner, self.root, 4, {"resident_blocks": 16}, False, "p1"
        )
        runner.model.transformer_infer.release_resident_blocks.assert_called_once()

    def test_parallel_step_layouts(self):
        select = tune.parallel_step.layouts
        self.assertEqual(select([], 2), [(2, 1), (1, 2)])
        self.assertEqual(set(select([], 4)), {(2, 1), (1, 2), (4, 1), (1, 4), (2, 2)})
        self.assertEqual(
            set(select([], 8)) - set(select([], 4)), {(2, 4), (4, 2), (8, 1), (1, 8)}
        )
        self.assertEqual(select(["1x4", "1x2"], 4), [(1, 4), (1, 2)])
        with self.assertRaises(ValueError):
            select(["2x2"], 2)
        with self.assertRaises(ValueError):
            select([], 1)

    def test_parallel_step_cli(self):
        argv = [self.argv[0], *self.argv[3:-2], "--parallel-step"]
        with (
            patch.object(tune.parallel_step, "run", return_value=0) as run,
            redirect_stderr(io.StringIO()),
        ):
            for extra in (
                ["3x1"],
                ["--samples", "0"],
                ["--dit-sp", "2"],
                ["--no-preload"],
                ["--paired"],
                ["--exact-rope"],
            ):
                with (
                    patch.object(sys, "argv", argv + extra),
                    self.assertRaises(SystemExit),
                ):
                    tune.main()
            run.assert_not_called()
            cases = ["--case", "case1_022f", "--case", "case2_090f"]
            with patch.object(sys, "argv", argv + cases + ["--no-cache"]):
                self.assertEqual(tune.main(), 0)
            args = run.call_args.args[0]
            self.assertEqual(args.case, ["case1_022f", "case2_090f"])
            self.assertFalse(args.execution["event_offload"])
            self.assertTrue(args.execution["no_cache"])
            self.assertFalse(args.adaln)
