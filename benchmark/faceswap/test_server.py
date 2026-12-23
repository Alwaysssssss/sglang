# SPDX-License-Identifier: Apache-2.0
"""HTTP tests using in-memory streams and a deterministic stand-in pipeline."""

import asyncio
import json
import sqlite3
import sys
import tempfile
import threading
import unittest
from contextlib import closing
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# The lean image puts multimodal_gen directly on PYTHONPATH.
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.pipeline import Request
from runtime.faceswap.server import _Handler, _Jobs

_SUBMIT = "/v1/videos/faceswaps"
_FIRST = {"video_input_path": "first.mp4", "head_image_path": "ref.png"}


class _Pipeline:
    def __init__(self, root):
        self.data_root = root / "data"
        self.output_root = root / "output"
        self.data_root.mkdir()
        self.output_root.mkdir()
        self.requests = []
        for name in ("first", "second", "third", "broken", "missing", "late"):
            (self.data_root / f"{name}.mp4").touch()
        (self.data_root / "ref.png").touch()
        self.release = threading.Event()
        self.threads = set()
        self.runs = []
        self.closed = False

    def request(self, data):
        request = Request.parse(data, self.data_root)
        self.requests.append(request)
        return request

    def run(self, request, job_id, report):
        video = request.video.stem
        self.threads.add(threading.get_ident())
        self.runs.append(video)
        report(75)
        report(25)
        if not self.release.wait(5):
            raise TimeoutError()
        if video == "broken":
            raise RuntimeError("internal details")
        if video == "missing":
            return {}
        target = self.output_root / job_id
        target.mkdir()
        (target / "result.mp4").write_bytes(b"test video")
        return {"frames": 22}

    def close(self):
        self.threads.add(threading.get_ident())
        self.closed = True


class ServerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Some CPU test sandboxes disable asyncio's socket-based cross-thread
        # wakeups. A timer also wakes this test's private event loop.
        loop = asyncio.get_running_loop()

        def tick():
            loop.call_later(0.01, tick)

        tick()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.pipeline = _Pipeline(Path(folder.name))
        self.jobs = _Jobs(self.pipeline, history_size=2)
        probe = patch.object(Request, "_bounded_frame_count", return_value=36)
        self.frame_count = probe.start()
        self.addCleanup(probe.stop)
        self.enterContext(patch("runtime.faceswap.service.validate_source"))

    async def asyncTearDown(self):
        self.pipeline.release.set()
        await self.jobs.close()
        self.assertTrue(self.pipeline.closed)
        self.assertEqual(len(self.pipeline.threads), 1)
        self.assertNotIn(threading.get_ident(), self.pipeline.threads)

    def _exchange(self, path, payload):
        method = "GET" if payload is None else "POST"
        body = b"" if payload is None else json.dumps(payload).encode()
        headers = (
            f"{method} {path} HTTP/1.0\r\n"
            f"Content-Length: {len(body)}\r\nContent-Type: application/json\r\n\r\n"
        )
        output = BytesIO()
        request = SimpleNamespace(
            makefile=lambda *args: BytesIO(headers.encode() + body),
            sendall=output.write,
            settimeout=lambda _: None,
        )
        _Handler(request, ("local", 1), SimpleNamespace(jobs=self.jobs))
        reply = SimpleNamespace(makefile=lambda *args: BytesIO(output.getvalue()))
        with HTTPResponse(reply) as response:
            response.begin()
            data = response.read()
            if response.getheader("Content-Type") == "application/json":
                data = json.loads(data)
            return response.status, data

    async def call(self, path, payload=None):
        return await asyncio.to_thread(self._exchange, path, payload)

    async def submit(self, video, **values):
        payload = {**_FIRST, "video_input_path": video + ".mp4", **values}
        status, job = await self.call(_SUBMIT, payload)
        self.assertEqual(status, 200)
        self.assertEqual(job["code"], 0, job)
        self.assertEqual(job["message"], "Task submitted")
        return "/v1/videos/" + job["id"]

    async def wait_for(self, path, **expected):
        for _ in range(100):
            code, job = await self.call(path)
            self.assertEqual(code, 200)
            if expected.items() <= job.items():
                return job
            await asyncio.sleep(0.01)
        self.fail(f"expected {expected}, got {job}")

    async def test_progress_busy_and_content(self):
        first = await self.submit("first")
        await self.wait_for(first, status="in_progress", progress=75)
        self.assertEqual((await self.call("/health"))[0], 200)
        self.assertEqual((await self.call(first + "/content"))[0], 404)
        status, busy = await self.call(_SUBMIT, {**_FIRST, "taskId": "Busy_1"})
        self.assertEqual(status, 200)
        self.assertEqual(
            busy, {"code": 2, "message": "A task is running.", "id": "Busy_1"}
        )
        self.assertEqual((await self.call("/v1/videos/Busy_1"))[0], 404)
        self.pipeline.release.set()
        done = await self.wait_for(first, status="completed", progress=100)
        self.assertEqual(self.pipeline.runs, ["first"])
        self.assertEqual(done["model"], "faceswap")
        self.assertEqual(await self.call(first + "/content"), (200, b"test video"))
        result = self.pipeline.output_root / done["id"] / "result.mp4"
        self.assertEqual(done["file_path"], str(result))
        result.unlink()
        result.symlink_to(__file__)
        self.assertEqual((await self.call(first + "/content"))[0], 404)

    async def test_client_disconnect_during_admission(self):
        admitted = threading.Event()
        release = threading.Event()
        admit = self.jobs.queue.admit

        def pause_after_insert(*args):
            admit(*args)
            admitted.set()
            if not release.wait(5):
                raise TimeoutError()

        with patch.object(self.jobs.queue, "admit", pause_after_insert):
            submission = asyncio.create_task(
                self.jobs.submit({**_FIRST, "taskId": "disconnected"})
            )
            try:
                self.assertTrue(await asyncio.to_thread(admitted.wait, 5))
                for _ in range(2):
                    submission.cancel()
                    await asyncio.sleep(0.05)
                    self.assertFalse(submission.done())
            finally:
                release.set()
            with self.assertRaises(asyncio.CancelledError):
                await submission
        job = await self.jobs.lookup("disconnected")
        self.assertEqual(job["status"], "failed")
        self.assertIsNone(self.jobs.queue._owner)
        self.pipeline.release.set()
        next_job = await self.submit("second")
        await self.wait_for(next_job, status="completed")
        self.assertEqual(self.pipeline.runs, ["second"])

    async def test_queue_and_history(self):
        path = await self.submit("first", taskId="a")
        await self.wait_for(path, status="in_progress", progress=75)
        self.assertEqual(
            (await self.call(_SUBMIT, {**_FIRST, "taskId": "a"}))[1]["code"], 1
        )
        self.assertEqual(
            (await self.call(_SUBMIT, {**_FIRST, "taskId": "b"}))[1]["code"], 2
        )
        code, state = await self.call("/admin/queue?status=running&limit=1")
        self.assertEqual(code, 200)
        self.assertEqual(state["counts"]["running"], 1)
        self.assertEqual(state["counts"]["queued"], 0)
        self.assertEqual((await self.call("/health"))[1]["queue"], state["counts"])
        self.assertEqual(len(state["tasks"]), 1)
        task = state["tasks"][0]
        self.assertEqual(task["task_id"], "a")
        self.assertEqual(task["backend_response"]["progress"], 75)
        self.assertNotIn("request_json", task)
        for limit in ("0", "1001", "oops"):
            self.assertEqual((await self.call(f"/admin/queue?limit={limit}"))[0], 422)
        self.pipeline.release.set()
        await self.wait_for(path, status="completed")
        self.assertEqual(
            (await self.call("/admin/queue?status=running"))[1]["tasks"], []
        )
        state = (await self.call("/admin/queue"))[1]
        self.assertEqual(state["counts"]["completed"], 1)
        self.assertEqual(sum(state["counts"].values()), 1)
        self.assertIsNotNone(state["tasks"][0]["completed_at"])

    async def test_simultaneous_requests(self):
        attempts = await asyncio.gather(*[self.call(_SUBMIT, _FIRST) for _ in range(4)])
        self.assertEqual(sorted(job["code"] for _, job in attempts), [0, 2, 2, 2])
        self.pipeline.release.set()
        winner = next(job for _, job in attempts if job["code"] == 0)
        await self.wait_for("/v1/videos/" + winner["id"], status="completed")
        self.assertEqual(len(self.pipeline.runs), 1)

    async def test_frame_strategy(self):
        self.pipeline.release.set()
        for values in (
            {"num_frames": 100},
            {"num_frames": 400, "frame_strategy": "chunk_pad_reflect"},
            {"num_frames": 90, "frame_strategy": "truncate"},
        ):
            path = await self.submit("first", **values)
            await self.wait_for(path, status="completed")
            request = self.pipeline.requests[-1]
            self.assertEqual(request.num_frames, values["num_frames"])
            self.assertEqual(
                request.frame_strategy, values.get("frame_strategy", "pad_reflect")
            )

    async def test_request_schedule_overrides_do_not_change_defaults(self):
        self.pipeline.release.set()
        defaults = {"denoise_profile": "faster", "faster_steps": 9, "fused_norm": True}
        self.jobs.execution = defaults.copy()
        for fields, profile, steps in (
            ({"denoise_profile": "fast"}, "fast", None),
            ({"denoiseProfile": "exact"}, "exact", None),
            ({"faster_steps": 7}, "faster", 7),
            ({"denoise_profile": "faster", "fasterSteps": 9}, "faster", 9),
            ({}, "faster", 9),
        ):
            path = await self.submit("first", **fields)
            state = await self.wait_for(path, status="completed")
            pair = self.pipeline.requests[-1]
            self.assertEqual(
                (pair.denoise_profile, pair.faster_steps), (profile, steps)
            )
            with closing(sqlite3.connect(self.jobs.queue.path)) as db:
                stored = db.execute(
                    "SELECT request_json FROM tasks WHERE task_id=?", (state["id"],)
                ).fetchone()[0]
            for data in (state, json.loads(stored)):
                self.assertEqual(
                    (data["denoise_profile"], data["faster_steps"]), (profile, steps)
                )
                self.assertNotIn("fused_norm", data)
            self.assertEqual(self.jobs.execution, defaults)

    async def test_invalid_schedule_rejected_before_admission(self):
        for fields in (
            {"denoise_profile": "full"},
            {"denoiseProfile": "other"},
            {"faster_steps": 7},
            {"denoise_profile": "fast", "faster_steps": 9},
            {"denoise_profile": "faster", "faster_steps": 8},
            {"denoiseProfile": "faster", "fasterSteps": "7"},
            {"denoise_profile": "faster", "faster_steps": 7.0},
            {"operator_fusion": True},
            {"target_only_last_block": True},
            {"fused_norm": True},
            {"fp8_projections": "all"},
            {"sage_attention": "fp8"},
        ):
            _, reply = await self.call(_SUBMIT, {**_FIRST, **fields})
            self.assertEqual(reply["code"], 1, fields)
        for option in ("no_cache", "no_optimize", "reference", "exact_only"):
            self.jobs.reference = option == "reference"
            self.jobs.execution = {option: True}
            _, reply = await self.call(_SUBMIT, {**_FIRST, "denoise_profile": "fast"})
            self.assertEqual(reply["code"], 1)
        self.assertFalse(self.pipeline.requests)
        self.assertEqual(sum(self.jobs.queue.counts().values()), 0)

    async def test_long_video_admission(self):
        self.frame_count.return_value = 363
        payload = {**_FIRST, "taskId": "long"}
        for values in ({}, {"num_frames": 363}, {"frame_strategy": "pad_reflect"}):
            _, reply = await self.call(_SUBMIT, {**payload, **values})
            self.assertEqual(reply["code"], 1)
            self.assertIn("362", reply["message"])
            self.assertIn("chunk_pad_reflect", reply["message"])
        self.assertFalse(self.pipeline.runs)
        self.assertIsNone(await self.jobs.lookup("long"))
        self.pipeline.release.set()
        path = await self.submit(
            "first", taskId="long", frame_strategy="chunk_pad_reflect"
        )
        await self.wait_for(path, status="completed")
        self.assertEqual(self.pipeline.requests[-1].frame_strategy, "chunk_pad_reflect")

    async def test_absolute_paths_and_duplicate_id(self):
        root = self.pipeline.data_root
        key = "Job_1-A"
        self.pipeline.release.set()
        path = await self.submit(
            "first",
            taskId=key,
            video_input_path=str(root / "second.mp4"),
            head_image_path=str(root / "ref.png"),
            seed=123,
            num_frames=39,
        )
        self.assertEqual(path, "/v1/videos/" + key)
        await self.wait_for(path, status="completed")
        self.assertEqual(self.pipeline.runs, ["second"])
        request = self.pipeline.requests[0]
        self.assertEqual((request.seed, request.num_frames), (123, 39))
        (self.pipeline.output_root / "prior").mkdir()
        for task_id in (key, "prior"):
            status, reply = await self.call(_SUBMIT, {**_FIRST, "taskId": task_id})
            self.assertEqual(status, 200)
            self.assertEqual(reply["code"], 1)
            self.assertEqual(reply["id"], task_id)
            self.assertEqual(reply["message"], "taskId already exists")
        self.assertEqual(len(self.pipeline.runs), 1)

    async def test_failure_isolation_and_history(self):
        self.pipeline.release.set()
        with self.assertLogs(level="ERROR"):
            first = await self.submit("broken", taskId="failed")
            failed = await self.wait_for(first, status="failed")
        self.assertEqual(failed["error"], {"message": "Video generation failed"})
        _, duplicate = await self.call(_SUBMIT, {**_FIRST, "taskId": "failed"})
        self.assertEqual(duplicate["code"], 1)
        await self.wait_for(await self.submit("second"), status="completed")
        await self.wait_for(await self.submit("third"), status="completed")
        # The bounded memory cache evicts the oldest job. SQLite retains it.
        self.assertIsNone(await self.jobs.store.get("failed"))
        self.assertEqual((await self.call(first))[1], failed)

    async def test_missing_result_is_never_published(self):
        self.pipeline.release.set()
        with self.assertLogs(level="ERROR"):
            path = await self.submit("missing")
            await self.wait_for(path, status="failed")
        self.assertEqual((await self.call(path + "/content"))[0], 404)

    async def test_path_containment_and_admission_recovery(self):
        root = self.pipeline.data_root
        outside = root.parent / "outside.mp4"
        outside.touch()
        (root / "linked.mp4").symlink_to(outside)
        paths = (str(outside), "../outside.mp4", "linked.mp4", str(root / "linked.mp4"))
        for value in paths:
            payload = {**_FIRST, "video_input_path": value, "taskId": "retry"}
            status, reply = await self.call(_SUBMIT, payload)
            self.assertEqual(status, 200)
            self.assertEqual(reply["code"], 1)
            self.assertEqual(reply["id"], "retry")
        self.assertFalse(self.pipeline.runs)
        self.assertEqual((await self.call("/v1/videos/retry"))[0], 404)
        self.pipeline.release.set()
        retried = await self.submit("first", taskId="retry")
        await self.wait_for(retried, status="completed")

    async def test_invalid_requests_and_shutdown(self):
        self.assertEqual((await self.call("/v1/videos", _FIRST))[0], 400)
        for invalid in (
            [],
            {},
            {**_FIRST, "output_path": "/tmp"},
            {**_FIRST, "seed": True},
            {**_FIRST, "num_frames": "22"},
            {**_FIRST, "num_frames": 0},
            {**_FIRST, "frame_strategy": "truncate", "num_frames": 100},
            {**_FIRST, "frame_strategy": "other"},
            {**_FIRST, "taskId": "a" * 129},
            {**_FIRST, "taskId": ""},
            {**_FIRST, "taskId": "../bad"},
        ):
            status, reply = await self.call(_SUBMIT, invalid)
            self.assertEqual(status, 200)
            self.assertEqual(reply["code"], 1)
            self.assertIsNone(reply["id"])
        for path in ("/v1/videos/../content", "/v1/videos/" + "0" * 32):
            self.assertEqual((await self.call(path))[0], 404)
        self.jobs.closing = True
        self.assertEqual((await self.call(_SUBMIT, _FIRST))[1]["code"], 1)
        self.assertFalse(self.pipeline.runs)


if __name__ == "__main__":
    unittest.main()
