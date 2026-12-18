# SPDX-License-Identifier: Apache-2.0
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

if __package__:
    from . import bench
else:
    import bench


class TestBench(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.data, self.out = root / "data", root / "output"
        self.folder = self.data / "case1_022f" / "input"
        self.folder.mkdir(parents=True)
        (self.folder / "source.mp4").touch()
        (self.folder / "identity.png").touch()
        self.metrics = dict.fromkeys(bench._METRICS, 1.0)
        self.metrics["num_frames"] = 22
        self.argv = ["--data-root", str(self.data), "--output-root", str(self.out)]

    def _run(self, *extra, pipeline=None, count="22"):
        with (
            patch.object(bench.subprocess, "check_output", return_value=count),
            redirect_stdout(io.StringIO()),
        ):
            return bench.main([*self.argv, *extra], pipeline=pipeline)

    def _pipeline_run(self, req, job_id, report):
        self.assertEqual(req["head_image"], "case1_022f/input/identity.png")
        self.assertEqual(req["video"], "case1_022f/input/source.mp4")
        self.assertEqual(req["seed"], 42)
        self.assertEqual(req["num_frames"], "auto")
        return self._write_result(job_id)

    def _write_result(self, job_id):
        (self.out / job_id).mkdir()
        (self.out / job_id / "result.mp4").write_bytes(b"candidate")
        return self.metrics

    def test_offline_repeats_and_strict_missing_reference(self):
        pipeline = Mock(request=lambda data: data, run=self._pipeline_run)
        self.metrics.update(total_s=18.75, load_models_s=5.50)
        self.assertEqual(
            self._run("--repeat", "2", "--benchmark-only", pipeline=pipeline), 0
        )
        with next(self.out.glob("bench-*/summary.csv")).open() as stream:
            first, second = csv.DictReader(stream)
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(second["repeat"], "2")
        self.assertEqual(float(first["total_excluding_load_s"]), 13.25)
        summary = json.loads(next(self.out.glob("bench-*/summary.json")).read_text())
        self.assertEqual(summary["total_excluding_load_s"], 26.5)
        self.assertEqual(self._run(pipeline=pipeline), 1)
        self.assertEqual(len(list(self.out.glob("bench-*/summary.json"))), 2)

    def test_quality_opt_in_keeps_strict_result_and_fails_on_bad_video(self):
        pipeline = Mock(request=lambda data: data, run=self._pipeline_run)
        self.metrics["denoise"] = {"profile": "fast"}
        report = {"passed": True, "strict_passed": False, "summary": {"y_ssim": 0.996}}
        with patch.object(bench.quality, "compare", return_value=report) as compare:
            self.assertEqual(self._run("--check-quality", pipeline=pipeline), 0)
            self.assertEqual(compare.call_args.kwargs["profile"], "fast")
            with next(self.out.glob("bench-*/summary.csv")).open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["strict_passed"], "False")
            self.assertEqual(row["quality_passed"], "True")
            self.assertEqual(row["y_ssim"], "0.996")
            report.update(passed=False, errors=["y_ssim"])
            self.assertEqual(self._run("--check-quality", pipeline=pipeline), 1)

    def test_fresh_cli_wall_time(self):
        reference = self.data.parent / "reference"
        run = reference / "_runs" / "case1_022f"
        run.mkdir(parents=True)
        (run / "wall_time.json").write_text(json.dumps({"total_s": 20}))
        pipeline = Mock(request=lambda data: data, run=self._pipeline_run)
        with patch.object(bench.time, "monotonic", side_effect=[1, 6]):
            self.assertEqual(
                self._run(
                    "--benchmark-only",
                    "--reference-root",
                    str(reference),
                    pipeline=pipeline,
                ),
                0,
            )
        with next(self.out.glob("bench-*/summary.csv")).open() as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(float(row["cli_wall_s"]), 20)
        self.assertEqual(float(row["cli_to_client_ratio"]), 4)

    def test_preflight(self):
        self.assertEqual(self._run("--check-inputs"), 0)
        self.assertEqual(self._run("--check-inputs", count="39"), 1)
        (self.folder / "second.png").touch()
        self.assertEqual(self._run("--check-inputs"), 1)

    def test_unaligned_input_without_length_suffix(self):
        self.folder.parent.rename(self.data / "case1")
        self.assertEqual(self._run("--case", "case1", "--check-inputs", count="36"), 0)
        self.assertEqual(self._run("--case", "case1", "--check-inputs", count="400"), 1)
        self.assertEqual(
            self._run(
                "--case",
                "case1",
                "--check-inputs",
                "--frame-strategy",
                "chunk_pad_reflect",
                count="400",
            ),
            0,
        )
        for name in (".", "..", "../case1", "/case1"):
            with self.assertRaises(ValueError):
                bench.inspect_case(self.data, name)

    def test_chunk_strategy_reaches_batch_and_http(self):
        self.folder.parent.rename(self.data / "case1")
        options = (
            "--case",
            "case1",
            "--benchmark-only",
            "--frame-strategy",
            "chunk_pad_reflect",
        )
        self.metrics["num_frames"] = 400
        pipeline = Mock()
        pipeline.request.side_effect = lambda data: data
        pipeline.run.side_effect = lambda req, job_id, report: self._write_result(
            job_id
        )
        self.assertEqual(self._run(*options, pipeline=pipeline, count="400"), 0)
        self.assertEqual(
            pipeline.request.call_args.args[0]["frame_strategy"], "chunk_pad_reflect"
        )
        responses = [{"code": 0, "id": "remote"}, {"status": "completed"}]
        self._write_result("remote")
        (self.out / "remote/metrics.json").write_text(json.dumps(self.metrics))
        with patch.object(bench, "_request", side_effect=responses) as http:
            self.assertEqual(self._run(*options, count="400"), 0)
        self.assertEqual(
            http.call_args_list[0].args[1]["frame_strategy"], "chunk_pad_reflect"
        )

    def test_http_status_and_parity(self):
        def response(**payload):
            stream = io.BytesIO(json.dumps(payload).encode())
            stream.status = 200
            return stream

        ref = self.data.parent / "reference"
        for name in bench.parity.ARTIFACTS:
            path = ref / "case1_022f" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test")
        job_id = "a" * 32
        (self.out / job_id).mkdir(parents=True)
        (self.out / job_id / "result.mp4").write_bytes(b"test")
        (self.out / job_id / "metrics.json").write_text(json.dumps(self.metrics))
        responses = [
            response(code=2, message="A task is running."),
            response(code=0, id=job_id, message="Task submitted"),
            response(status="queued"),
            response(status="running"),
            response(status="in_progress"),
            response(status="completed"),
        ]
        with (
            patch.object(
                bench.urllib.request, "urlopen", side_effect=responses
            ) as http,
            patch.object(bench.time, "sleep"),
            patch.object(
                bench.parity, "compare", return_value={"passed": False}
            ) as check,
        ):
            self.assertEqual(self._run("--reference-root", str(ref)), 1)
        check.assert_called_once_with(ref / "case1_022f", self.out / job_id)
        post, retry, *polls = (call.args[0] for call in http.call_args_list)
        url = "http://127.0.0.1:30000/v1/videos"
        self.assertEqual(post.get_method(), "POST")
        self.assertEqual(post.full_url, url + "/faceswaps")
        self.assertEqual(
            json.loads(post.data),
            {
                "video_input_path": "case1_022f/input/source.mp4",
                "head_image_path": "case1_022f/input/identity.png",
                "seed": 42,
                "num_frames": "auto",
            },
        )
        self.assertEqual(retry.data, post.data)
        self.assertEqual(len(polls), 4)
        for request in polls:
            self.assertEqual(request.get_method(), "GET")
            self.assertEqual(request.full_url, url + "/" + job_id)

    def test_http_submission_and_job_failure(self):
        responses = [
            {"code": 1, "message": "invalid video", "id": "unused"},
            {"code": 0, "id": "job"},
            {"status": "failed", "reason": "GPU unavailable"},
        ]
        with patch.object(bench, "_request", side_effect=responses) as http:
            self.assertEqual(self._run("--repeat", "2", "--benchmark-only"), 1)
        self.assertEqual(http.call_count, 3)
        with next(self.out.glob("bench-*/summary.csv")).open() as stream:
            first, second = csv.DictReader(stream)
        self.assertIn("invalid video", first["error"])
        self.assertIn("GPU unavailable", second["error"])

    def test_http_requires_shared_metrics(self):
        job_dir = self.out / "job"
        job_dir.mkdir(parents=True)
        (job_dir / "result.mp4").write_bytes(b"test")
        responses = [
            {"code": 0, "id": "job"},
            {"status": "completed", "metrics": self.metrics},
        ]
        with patch.object(bench, "_request", side_effect=responses):
            self.assertEqual(self._run("--benchmark-only"), 1)
        (job_dir / "metrics.json").write_text(json.dumps(self.metrics))
        with patch.object(bench, "_request", side_effect=responses):
            self.assertEqual(self._run("--benchmark-only"), 0)

    def test_busy_respects_job_timeout(self):
        busy = {"code": 2, "message": "Busy"}
        with (
            patch.object(bench, "_request", return_value=busy) as http,
            patch.object(bench.time, "monotonic", side_effect=[0, 0, 1]),
            patch.object(bench.time, "sleep") as sleep,
        ):
            self.assertEqual(self._run("--timeout", "1", "--benchmark-only"), 1)
        http.assert_called_once()
        sleep.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
