"""CPU contracts for selection, cleanup, resume, report clocks and raw outputs."""

import contextlib
import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
import evaluate
import runner
import suite_config
import suite_docker
import suite_report
import suite_worker
from common import sha256


def saved_case(root, cid="image_instance_box_truck", runtime=2, native=False):
    case = copy.deepcopy(suite_config.load_cases(EVAL / "cases_v1.json")[cid])
    run = root / "runs" / cid
    run.mkdir(parents=True)
    artifact = run / "mask.json"
    artifact.write_text("[]")
    manifest = {
        "schema_version": 1,
        "status": "completed",
        "case_id": cid,
        "case_sha256": "a" * 64,
        "input": {"sha256": "b" * 64},
        "checkpoint": {"sha256": "c" * 64},
        "artifacts": {"rle": "mask.json"},
        "artifact_sha256": sha256(artifact),
    }
    summary = {
        "status": "completed",
        "case_id": cid,
        "task": case["task"],
        "sample": case["sample"],
        "media": case["media"],
        "repeats": 3,
        "warmup_requests": 1,
        "runtime_seconds": {"median": runtime},
        "cuda_memory": {"peak_allocated_bytes": 2**30},
        "objects_per_frame": {"min": 1, "max": 1},
    }
    summary[
        "direct_completion_seconds" if native else "client_completion_observed_seconds"
    ] = {"median": 99}
    for name, data in (
        ("manifest.json", manifest),
        ("summary.json", summary),
        ("case.json", case),
    ):
        suite_config.write(run / name, data)
    suite_config.write(
        root / "progress.json",
        {
            "status": "completed",
            "completed": {cid: str(run.relative_to(root))},
            "failed": {},
        },
    )
    return run, case


class StandardSuiteTests(unittest.TestCase):
    def test_selection_has_no_implicit_run_and_supports_combinations(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg = suite_config.load_profile(EVAL / "profiles/docker_35.json", temporary)
            self.assertEqual(len(suite_config.select_cases(cfg)), 35)
            chosen = suite_config.select_cases(
                cfg,
                tasks=["instance_point", "instance_box_posneg"],
                samples=["bedroom"],
            )
            self.assertEqual(len(chosen), 2)
            self.assertTrue(all(row["sample"] == "bedroom" for row in chosen.values()))
            with patch("evaluate.inspect_image") as image, contextlib.redirect_stdout(
                io.StringIO()
            ):
                self.assertEqual(evaluate.main([]), 0)
                image.assert_not_called()
            cfg["gpu_candidates"] = [0]
            with self.assertRaises(ValueError):
                suite_config.validate(cfg)

    def test_config_typo_and_empty_selection_fail_early(self):
        with self.assertRaises(ValueError):
            suite_config.merge(suite_config.DEFAULTS, {"protcol": {}})
        with tempfile.TemporaryDirectory() as temporary:
            cfg = suite_config.load_profile(EVAL / "profiles/docker_35.json", temporary)
            with self.assertRaises(ValueError):
                suite_config.select_cases(cfg, tasks=["unknown"])
            with self.assertRaises(ValueError):
                suite_config.select_cases(
                    cfg, case_ids=["image_instance_point_truck"], samples=["truck"]
                )

    def test_report_and_comparison_use_runtime_not_http_or_direct_wall(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ref, cand = root / "reference", root / "candidate"
            saved_case(ref, runtime=10, native=True)
            run, _ = saved_case(cand, runtime=6)
            result = suite_report.compare_reports(ref, cand, root / "comparison")
            row = result["results"]["image_instance_box_truck"]
            self.assertAlmostEqual(row["runtime_change_percent"], -40)
            report = suite_report.report(cand)
            self.assertEqual(
                report["results"]["image_instance_box_truck"][
                    "http_completion_seconds"
                ]["median"],
                99,
            )
            manifest = suite_config.read(run / "manifest.json")
            manifest["checkpoint"]["sha256"] = "d" * 64
            suite_config.write(run / "manifest.json", manifest)
            result = suite_report.compare_reports(ref, cand, root / "comparison")
            self.assertFalse(
                result["results"]["image_instance_box_truck"]["comparable"]
            )
            self.assertIsNone(
                result["results"]["image_instance_box_truck"]["runtime_change_percent"]
            )

    def test_legacy_absolute_paths_can_be_relocated_in_cpu_container(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, _ = saved_case(root)
            relative = run.relative_to(root)
            suite_config.write(
                root / "progress.json",
                {
                    "completed": {
                        "image_instance_box_truck": str(Path("/old/run") / relative)
                    },
                    "failed": {},
                },
            )
            entries, _ = suite_report.load_runs(root, [("/old/run", str(root))])
            self.assertEqual(len(entries), 1)

    def test_docker_cleanup_refuses_other_owners(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile = copy.deepcopy(suite_config.DEFAULTS)
            backend = suite_docker.DockerService(profile, temporary, "ours", "image", 6)
            for message in (
                "error: no such object: test",
                "Error: No such container: test",
            ):
                with patch(
                    "suite_docker.command",
                    return_value=subprocess.CompletedProcess([], 1, "", message),
                ):
                    self.assertIsNone(backend.inspect())
            with patch(
                "suite_docker.command",
                return_value=subprocess.CompletedProcess(
                    [], 1, "", "Cannot connect to the Docker daemon"
                ),
            ):
                with self.assertRaises(RuntimeError):
                    backend.inspect()
            with patch.object(
                backend,
                "inspect",
                return_value={"Config": {"Labels": None}, "State": {"Running": True}},
            ), patch("suite_docker.command") as command:
                with self.assertRaises(RuntimeError):
                    backend.close()
                command.assert_not_called()

    @unittest.skipUnless(
        sys.platform == "linux", "GPU lease/host run locks target Linux servers"
    )
    def test_service_is_closed_before_rendering_and_also_on_startup_error(self):
        for fail in (False, True):
            with self.subTest(
                startup_error=fail
            ), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                run, case = saved_case(root)
                if fail:
                    suite_config.write(
                        root / "progress.json", {"completed": {}, "failed": {}}
                    )
                profile = copy.deepcopy(suite_config.DEFAULTS)
                profile["repo_root"] = str(root)
                suite = {
                    "suite_id": "ours",
                    "image_id": "image",
                    "label": "test",
                    "case_ids": [case["id"]],
                    "cases": {case["id"]: case},
                    "source": {},
                    "attempts": [],
                }
                events = []

                class Lease:
                    def __init__(self, *args):
                        pass

                    def __enter__(self):
                        return 6

                    def __exit__(self, *exc):
                        pass

                class Service:
                    def __init__(self, *args):
                        self.started = False

                    def start(self):
                        self.started = True
                        events.append("start")
                        return {"name": "test"}

                    def wait_ready(self):
                        if fail:
                            raise RuntimeError("startup failed")
                        return {}

                    def measure(self):
                        events.append("measure")
                        return 0

                    def close(self):
                        events.append("close" if self.started else "orphan")

                def render(*args):
                    events.append("render")
                    return 0

                with patch("evaluate.GpuLease", Lease), patch(
                    "evaluate.DockerService", Service
                ), patch("evaluate.render_cpu", render), contextlib.redirect_stdout(
                    io.StringIO()
                ):
                    code = evaluate.run_suite(root, profile, suite)
                self.assertIn("close", events)
                self.assertEqual(code, 1 if fail else 0)
                if not fail:
                    self.assertLess(events.index("close"), events.index("render"))
                else:
                    self.assertNotIn("render", events)
                    self.assertEqual(
                        suite_config.read(root / "suite.json")["status"], "failed"
                    )

    def test_resume_rejects_corrupted_artifact_before_http(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, case = saved_case(root)
            (run / "mask.json").write_text("changed")
            suite_config.write(root / "profile.json", suite_config.DEFAULTS)
            suite_config.write(
                root / "suite.json",
                {"case_ids": [case["id"]], "cases": {case["id"]: case}},
            )
            with patch("runner.main") as main:
                with self.assertRaises(ValueError):
                    suite_worker.measure(root)
                main.assert_not_called()

    def test_structure_validation_preserves_empty_outputs_and_runtime_guard(self):
        import httpx
        from PIL import Image

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (12, 8)).save(root / "input.png")
            checkpoint = root / "sam3.pt"
            checkpoint.write_bytes(b"checkpoint")
            case = {
                "id": "image_concept_text_fixture",
                "task": "concept_text",
                "sample": "fixture",
                "tier": "performance",
                "media": "image",
                "asset": "input.png",
                "target": "object",
                "expected_input": {"width": 12, "height": 8},
                "expect_nonempty_initial_masks": True,
                "request": {
                    "mode": "concept",
                    "outputs": ["rle"],
                    "prompt": {"text": "object"},
                },
                "prompt_audit": {
                    "objects": [{"id": 1, "positive_point": [2, 2]}],
                    "background_point": [0, 0],
                },
            }
            suite_config.write(root / "cases.json", {"cases": [case]})
            suite_config.write(
                root / "execution.json",
                {"source": {"commit": "test"}, "expected_runtime": {"compile": False}},
            )
            real_client = httpx.Client

            def respond(request):
                if request.method == "GET":
                    return httpx.Response(200, json="OK")
                return httpx.Response(
                    200,
                    json={
                        "size": [8, 12],
                        "objects": [],
                        "artifacts": {},
                        "benchmark_metrics": {
                            "runtime_seconds": 0.1,
                            "runtime_config": {
                                "checkpoint": str(checkpoint),
                                "compile": False,
                            },
                        },
                    },
                )

            def client(**kwargs):
                return real_client(transport=httpx.MockTransport(respond), **kwargs)

            argv = [
                "--manifest",
                str(root / "cases.json"),
                "--case",
                case["id"],
                "--repo-root",
                str(root),
                "--assets-root",
                str(root),
                "--checkpoint",
                str(checkpoint),
                "--output-root",
                str(root / "runs"),
                "--execution-record",
                str(root / "execution.json"),
                "--validation",
                "structure",
                "--repeat",
                "1",
                "--warmup",
                "0",
                "--require-metrics",
            ]
            with patch("httpx.Client", client), contextlib.redirect_stdout(
                io.StringIO()
            ):
                run = runner.main(argv=argv)
                summary = suite_config.read(run / "summary.json")
                self.assertEqual(summary["objects_per_frame"], {"min": 0, "max": 0})
                self.assertEqual(summary["prompt_anchor_checks"], "not_requested")
                suite_config.write(
                    root / "execution.json",
                    {"source": {}, "expected_runtime": {"compile": True}},
                )
                with self.assertRaises(ValueError):
                    runner.main(argv=argv)


if __name__ == "__main__":
    unittest.main()
