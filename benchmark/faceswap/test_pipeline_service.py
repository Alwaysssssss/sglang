# SPDX-License-Identifier: Apache-2.0
"""CPU tests for pipelined admission, serialized model ownership and routing."""

import asyncio
import os
import sys
import tempfile
import threading
import unittest
from contextlib import asynccontextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
import route_jobs
from runtime.faceswap.pipeline import FaceSwapEngine
from runtime.faceswap.queue_store import BusyTaskError, QueueStore
from runtime.faceswap.server import _Handler, _Jobs
from runtime.faceswap.service import FaceSwapRequest
from runtime.faceswap.storage import StorageConfig, Transfers


def request(name, **args):
    return dict(
        taskId=name,
        video_input_path=name + ".mp4",
        head_image_path="head.png",
        num_frames=22,
        **args,
    )


class Engine(FaceSwapEngine):
    def __init__(self, root):
        self.data_root = root
        self.output_root = root / "outputs"
        self.execution = {}
        self.runner = None
        self.reference = False
        for name in ("a.mp4", "b.mp4", "c.mp4", "d.mp4", "head.png"):
            (root / name).touch()
        self.delivery = threading.Event()
        self.post_started = threading.Event()
        self.gpu = threading.Event()
        self.infer_started = threading.Event()
        self.threads = set()
        self.runs = []

    def prepare(self, pair, job_id):
        self.threads.add(threading.get_ident())
        return job_id

    def infer(self, job, report):
        self.threads.add(threading.get_ident())
        self.runs.append(job)
        if job == "b":
            self.infer_started.set()
            if not self.gpu.wait(10):
                raise TimeoutError
        report(95)

    def post(self, job):
        if job == "a":
            self.post_started.set()
            if not self.delivery.wait(10):
                raise TimeoutError
        folder = self.output_root / job
        folder.mkdir()
        (folder / "result.mp4").write_bytes(job.encode())

    def close(self):
        self.threads.add(threading.get_ident())


class PipelineServiceTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "FACESWAP_PIPELINE": "1",
                    "SGLANG_CLOUD_STORAGE_TYPE": "",
                    "FACESWAP_ALLOWED_ORIGINS": "https://test.example",
                },
            )
        )
        self.validate = self.enterContext(
            patch("runtime.faceswap.service.validate_source")
        )
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.engine = Engine(Path(root))
        self.jobs = _Jobs(self.engine)

    async def asyncTearDown(self):
        self.engine.delivery.set()
        self.engine.gpu.set()
        await asyncio.wait_for(self.jobs.close(), 10)
        self.assertEqual(len(self.engine.threads), 1)
        self.assertFalse(self.jobs.controls)

    async def wait(self, event):
        self.assertTrue(await asyncio.to_thread(event.wait, 4))

    async def submit(self, name, **args):
        reply = await self.jobs.submit(request(name, **args))
        self.assertEqual(reply["code"], 0, reply)
        return self.jobs.active

    async def test_three_stages_via_http_with_backpressure(self):
        http = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), _Handler))
        http.jobs = self.jobs
        listener = threading.Thread(target=http.serve_forever, daemon=True)
        listener.start()
        self.addAsyncCleanup(asyncio.to_thread, http.shutdown)
        router = route_jobs.Router([f"http://127.0.0.1:{http.server_port}"])
        ready = threading.Event()

        def validate(pair, check):
            if pair.video.stem == "c":
                ready.set()

        self.validate.side_effect = validate
        tasks = []
        for name, event in zip(
            "abc", (self.engine.post_started, self.engine.infer_started, ready)
        ):
            reply = await asyncio.to_thread(router.submit, request(name))
            self.assertEqual(reply["code"], 0, reply)
            tasks.append(self.jobs.active)
            await self.wait(event)
        state = await self.jobs.health()
        self.assertEqual(
            state["pipeline"],
            dict(accepting=False, input=True, model=True, delivery=True),
        )
        self.assertEqual(state["queue"]["running"], 2)
        self.assertEqual(state["queue"]["dispatching"], 1)
        self.assertEqual((await self.jobs.submit(request("b")))["code"], 1)
        self.assertEqual((await self.jobs.submit(request("d")))["code"], 2)
        self.assertEqual(
            (await asyncio.to_thread(router.submit, request("d")))["code"], 2
        )
        self.assertEqual(self.engine.runs, ["a", "b"])
        self.engine.delivery.set()
        self.engine.gpu.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 5)
        self.assertEqual(self.engine.runs, list("abc"))
        for name in "abc":
            row = await self.jobs.lookup(name)
            self.assertEqual(row["status"], "completed")
            self.assertEqual(Path(row["file_path"]).read_text(), name)
            self.assertEqual(row, self.jobs.queue.get(name))

    async def test_cancel_and_timeout_while_waiting_for_model(self):
        current = await self.submit("b")
        await self.wait(self.engine.infer_started)
        with patch("runtime.faceswap.service._post", return_value=True) as callback:
            for name in ("c", "d"):
                task = await self.submit(
                    name,
                    callbackUrl="https://test.example/events",
                    timeout=1 if name == "c" else -1,
                )
                if name == "d":
                    await self.jobs.cancel(name)
                await asyncio.wait_for(task, 3)
                await asyncio.gather(*self.jobs.callbacks)
                row = await self.jobs.lookup(name)
                self.assertEqual(row["status"], "failed")
                self.assertIn(
                    "timed out" if name == "c" else "cancelled", row["error"]["message"]
                )
                self.assertEqual(row["callback_status"], "delivered")
                self.assertFalse(current.done())
                self.assertTrue((await self.jobs.health())["pipeline"]["accepting"])
            self.assertEqual(callback.call_count, 2)
        self.engine.gpu.set()
        await current
        self.assertEqual(self.engine.runs, ["b"])

    async def test_two_downloads_overlap_and_upload_releases_runner(self):
        downloading = threading.Barrier(2)
        upload = threading.Event()

        def fetch(_, location, dest):
            downloading.wait(timeout=3)
            dest.write_bytes(b"input")

        def deliver(*args):
            upload.set()
            if not self.engine.delivery.wait(5):
                raise TimeoutError
            return "https://test.example/result.mp4"

        cfg = StorageConfig(
            endpoint="https://test.example",
            bucket="data",
            access_key="x",
            secret_key="y",
        )
        with (
            patch.object(Transfers, "download", fetch),
            patch.object(Transfers, "upload", deliver),
            patch("runtime.faceswap.service.global_storage", return_value=cfg),
        ):
            first = await self.submit(
                "c",
                videoUrl="https://test.example/v.mp4",
                headImageUrl="https://test.example/h.png",
            )
            await self.wait(upload)
            second = await self.submit("b")
            await self.wait(self.engine.infer_started)
            self.assertFalse(first.done())
            self.engine.delivery.set()
            self.engine.gpu.set()
            await asyncio.gather(first, second)
            for name in "cb":
                self.assertEqual((await self.jobs.lookup(name))["status"], "completed")
            self.assertFalse(list(self.engine.output_root.glob(".faceswap-input-*")))

    async def test_shutdown_cancellation_joins_transfers_and_heartbeat(self):
        cfg = StorageConfig(
            endpoint="https://test.example",
            bucket="data",
            access_key="x",
            secret_key="y",
        )
        for action, job_id in (("download", "c"), ("upload", "d")):
            started, release = threading.Event(), threading.Event()
            live = []

            def transfer(client, *args):
                path = args[1] if action == "download" else args[0]
                started.set()
                release.wait(4)
                live.append(path.parent.is_dir())
                client.check()

            with (
                patch.object(Transfers, action, transfer),
                patch("runtime.faceswap.service.global_storage", return_value=cfg),
            ):
                opts = (
                    {"videoUrl": "https://test.example/v.mp4"}
                    if action == "download"
                    else {}
                )
                task = await self.submit(job_id, **opts)
                await self.wait(started)
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0.05)
                    self.assertFalse(task.done())
                self.assertIn(job_id, self.jobs.controls)
                release.set()
                await asyncio.wait_for(task, 4)
                self.assertEqual(live, [True])
                row = self.jobs.queue.get(job_id)
                self.assertEqual(row["status"], "failed")
                self.assertIsNone(row["url"])
                self.assertFalse(self.jobs.controls)
                self.assertFalse(
                    list(self.engine.output_root.glob(".faceswap-input-*"))
                )
                self.assertTrue((await self.jobs.health())["pipeline"]["accepting"])

    @asynccontextmanager
    async def pause_commit(self, name, *, after=False, **options):
        committing, release = threading.Event(), threading.Event()
        finish = self.jobs.queue.finish

        def blocked(job, **kwargs):
            settled = finish(job, **kwargs) if after else None
            committing.set()
            if not release.wait(4):
                raise TimeoutError
            return settled if after else finish(job, **kwargs)

        with patch.object(self.jobs.queue, "finish", blocked):
            task = await self.submit(name, **options)
            try:
                await self.wait(committing)
                yield task
            finally:
                release.set()
                await asyncio.wait_for(task, 4)

    async def test_cancel_before_terminal_commit(self):
        peer = QueueStore(self.jobs.queue.path)
        for name in ("c", "d"):
            # A second frontend can cancel after upload and before a heartbeat.
            config = None
            if name == "d":
                config = StorageConfig(
                    endpoint="https://test.example",
                    bucket="data",
                    access_key="x",
                    secret_key="y",
                )
            with (
                patch("runtime.faceswap.service._post", return_value=True) as callback,
                patch("runtime.faceswap.service.global_storage", return_value=config),
                patch.object(
                    Transfers, "upload", return_value="https://test.example/result.mp4"
                ) as upload,
            ):
                async with self.pause_commit(
                    name, callbackUrl="https://test.example/events"
                ):
                    if config:
                        upload.assert_called_once()
                        self.assertTrue(peer.cancel(name))
                    else:
                        self.assertTrue(
                            (await self.jobs.cancel(name))["cancel_requested"]
                        )
                await asyncio.gather(*self.jobs.callbacks)
                job = await self.jobs.lookup(name)
                self.assertEqual(job, peer.get(name))
                self.assertEqual(job["status"], "failed")
                self.assertTrue(job["cancel_requested"])
                self.assertEqual(job["error"]["message"], "Request cancelled.")
                self.assertLess(job["progress"], 100)
                self.assertIsNone(job["url"])
                self.assertIsNone(job["file_path"])
                self.assertFalse({"urls", "file_paths", "object_key"} & job.keys())
                self.assertFalse(
                    (self.engine.output_root / name / "result.mp4").exists()
                )
                event = callback.call_args.args[1]
                self.assertEqual((event["status"], event["output"]), ("failed", ""))
                self.assertFalse(peer.cancel(name))

    async def test_cancel_after_terminal_commit(self):
        async with self.pause_commit("c", after=True):
            job = await self.jobs.cancel("c")
            self.assertEqual(job["status"], "completed")
            self.assertNotIn("cancel_requested", job)
        self.assertEqual(job, await self.jobs.lookup("c"))
        self.assertTrue(Path(job["file_path"]).is_file())

    async def test_timeout_before_terminal_commit(self):
        async with self.pause_commit("c", timeout=1):
            await asyncio.sleep(1.01)
        job = await self.jobs.lookup("c")
        self.assertEqual(job, self.jobs.queue.get("c"))
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["error"]["message"], "Request timed out.")
        self.assertFalse((self.engine.output_root / "c" / "result.mp4").exists())

    async def test_shutdown_during_queue_commit(self):
        async with self.pause_commit("c") as task:
            task.cancel()
        self.assertIsNone(self.jobs.queue._owner)
        self.assertEqual(self.jobs.queue.get("c")["status"], "completed")


class QueueAndRouterTest(unittest.TestCase):
    def test_process_lock_and_recovery_of_all_stages(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "queue.sqlite3"
        req = FaceSwapRequest.model_validate(request("a"))

        def admit(store, name):
            store.admit({"id": name, "status": "queued"}, req, "http://localhost")

        legacy = QueueStore(path)
        admit(legacy, "old")
        legacy.finish({"id": "old", "status": "completed"})
        q = QueueStore(path, pipelined=True)
        admit(q, "a")
        q.running("a", {"id": "a"})
        q.delivering("a")
        admit(q, "b")
        q.running("b", {"id": "b"})
        admit(q, "c")
        peer = QueueStore(path)
        self.assertTrue(peer.cancel("b"))
        self.assertTrue(q.sync("b"))
        q.finish({"id": "a", "status": "completed"})
        with self.assertRaises(BusyTaskError):
            admit(peer, "new")
        # Simulate process death while one cancelled job and one input remain.
        q._owner.close()
        restarted = QueueStore(path)
        self.assertEqual(restarted.counts()["failed"], 2)
        self.assertEqual(restarted.counts()["completed"], 2)
        admit(restarted, "new")
        with self.assertRaises(BusyTaskError):
            admit(restarted, "other")
        restarted.finish({"id": "new", "status": "completed"})

    def test_affinity_only_breaks_ties_between_available_workers(self):
        a, b = "http://host-a", "http://host-b"
        router = route_jobs.Router([a, b])
        payload = request("d")
        with (
            patch.object(
                route_jobs,
                "_load",
                side_effect=[
                    (True, False),
                    (False, False),
                    (False, False),
                    (False, False),
                    (False, False),
                    (True, False),
                ],
            ),
            patch.object(
                route_jobs,
                "_request",
                side_effect=lambda _, __, p: dict(code=0, id=p["taskId"]),
            ),
        ):
            self.assertEqual(
                [router.submit(request(n))["worker"] for n in "abc"], [b, b, a]
            )
        with (
            patch.object(route_jobs, "_load", return_value=(False, False)),
            patch.object(
                route_jobs, "_request", side_effect=[{"code": 2}, requests.Timeout()]
            ) as submit,
        ):
            self.assertEqual(router.submit(payload)["code"], 1)
            self.assertEqual(submit.call_count, 2)
            self.assertEqual(router.submit(payload)["code"], 1)
            self.assertEqual(submit.call_count, 2)
            submit.reset_mock(side_effect=True)
            submit.side_effect = requests.Timeout()
            self.assertEqual(router.submit(request("e"))["code"], 1)
            self.assertEqual(submit.call_count, 1)

    def test_router_reports_only_safe_submission_fields(self):
        router = route_jobs.Router(["http://host"])
        data = request("a", minioConfig={"accessKey": "private-field"})
        with (
            patch.object(route_jobs, "_load", return_value=(False, False)),
            patch.object(
                route_jobs,
                "_request",
                return_value=dict(code=1, message="private-field", payload=data),
            ),
        ):
            result = router.submit(data)
            self.assertNotIn("private-field", str(result))
            self.assertEqual(result["code"], 1)
            self.assertNotIn("private-field", str(vars(router)))
