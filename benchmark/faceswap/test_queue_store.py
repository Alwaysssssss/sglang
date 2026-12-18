# SPDX-License-Identifier: Apache-2.0
"""Check the single execution slot, request export and recovery without a GPU."""

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen"
sys.path.insert(0, str(ROOT))
from runtime.faceswap.queue_store import BusyTaskError, DuplicateTaskError, QueueStore
from runtime.faceswap.service import FaceSwapRequest


class QueueTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "queue.sqlite3"
        self.queue = QueueStore(self.path)
        self.endpoint = "http://127.0.0.1:30000"
        self.request = FaceSwapRequest(
            video_input_path="v.mp4", head_image_path="h.jpg"
        )

    def admit(self, store, name):
        store.admit(
            {"id": name, "status": "queued", "progress": 0}, self.request, self.endpoint
        )

    def test_multiple_workers_share_one_slot(self):
        workers = [self.queue, QueueStore(self.path)]
        start = threading.Barrier(2)

        def submit(i):
            start.wait(timeout=10)
            try:
                self.admit(workers[i], str(i))
            except BusyTaskError:
                return False
            return True

        with ThreadPoolExecutor(2) as pool:
            accepted = list(pool.map(submit, range(2)))
        self.assertEqual(sum(accepted), 1)
        win = accepted.index(True)
        store = workers[win]
        current = str(win)
        # A second process starting up cannot claim or invalidate a live job.
        peer = QueueStore(self.path)
        self.assertEqual(peer.counts()["dispatching"], 1)
        self.assertEqual(peer.counts()["queued"], 0)
        self.assertIsNone(peer.get(str(1 - win)))
        with self.assertRaises(DuplicateTaskError):
            self.admit(peer, current)
        store.running(current, {"id": current, "status": "in_progress", "progress": 1})
        self.assertTrue(peer.cancel(current))
        self.assertTrue(store.sync(current))
        self.assertTrue(peer.get(current)["cancel_requested"])
        self.assertEqual(peer.counts()["cancelling"], 1)
        with self.assertRaises(BusyTaskError):
            self.admit(peer, "new")
        store.finish(
            {"id": current, "status": "failed", "error": {"message": "cancelled"}}
        )
        self.admit(peer, "new")
        peer.finish({"id": "new", "status": "completed", "progress": 100})
        self.assertFalse(store.cancel("new"))
        self.assertEqual(store.list_page(limit=1)["first_id"], "new")
        self.assertEqual(store.list_page(after="new")["first_id"], current)
        self.assertEqual(store.list_page(order="asc", after=current)["first_id"], "new")
        self.assertEqual(len(peer.snapshot(status="failed")["tasks"]), 1)

    def test_interrupted_worker_releases_slot(self):
        script = """
import os, sys
from pathlib import Path
from runtime.faceswap.queue_store import QueueStore
from runtime.faceswap.service import FaceSwapRequest
db = QueueStore(Path(sys.argv[1]))
request = FaceSwapRequest(video_input_path="v.mp4",head_image_path="h.jpg")
job = {"id":"old", "progress":12, "status":"in_progress"}
db.admit(job, request, "http://localhost:30000")
db.running("old", job)
print("ready", flush=True)
sys.stdin.read(1)
os._exit(0)
"""
        env = dict(
            os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.getenv("PYTHONPATH", "")
        )
        with subprocess.Popen(
            [sys.executable, "-B", "-c", script, str(self.path)],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as process:
            try:
                self.assertEqual(process.stdout.readline().strip(), "ready")
                with self.assertRaises(BusyTaskError):
                    self.admit(QueueStore(self.path), "peer")
                self.assertEqual(self.queue.counts()["running"], 1)
            finally:
                process.communicate("x", timeout=15)
            self.assertEqual(process.returncode, 0)
        restored = QueueStore(self.path)
        old = restored.get("old")
        self.assertEqual(old["status"], "failed")
        self.assertEqual(old["progress"], 12)
        self.assertIn("interrupted", old["error"]["message"])
        with self.assertRaises(DuplicateTaskError):
            self.admit(restored, "old")
        self.admit(restored, "another")
        restored.finish({"id": "another", "status": "completed"})
        self.assertEqual(restored.counts()["failed"], 1)

    def test_request_export_and_persistent_history(self):
        with patch.dict(
            os.environ, {"FACESWAP_ALLOWED_ORIGINS": "https://test.example"}
        ):
            self.request = FaceSwapRequest.model_validate(
                {
                    "videoUrl": "https://test.example/clip.mov?signature=private-video",
                    "headImageUrl": "input/face.png",
                    "callbackUrl": "https://test.example/callback?token=private-callback",
                    "num_frames": 22,
                    "preserveAudio": False,
                    "minioConfig": {
                        "endpoint": "https://test.example",
                        "bucket": "media",
                        "rootUser": "private-id",
                        "secretKey": "private-key",
                        "prefix": "/example/",
                    },
                }
            )
        self.admit(self.queue, "demo")
        self.queue.finish({"id": "demo", "status": "completed", "progress": 100})
        self.queue.callback("demo", "delivered")
        restored = QueueStore(self.path)
        self.assertEqual(restored.get("demo")["callback_status"], "delivered")
        self.assertNotIn("request_json", json.dumps(restored.snapshot()))
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        with closing(sqlite3.connect(self.path)) as db:
            raw = db.execute(
                "SELECT request_json FROM tasks WHERE task_id='demo'"
            ).fetchone()[0]
        self.assertNotIn("private-", raw)
        request = json.loads(raw)
        self.assertEqual(request["task_id"], "demo")
        self.assertEqual(request["video_url"], "https://test.example/clip.mov")
        self.assertEqual(request["head_image_url"], "input/face.png")
        self.assertEqual(request["frame_strategy"], "pad_reflect")
        self.assertEqual(request["minio_config"]["access_key"], "***")
        self.assertFalse(request["preserve_audio"])
        reader = [
            sys.executable,
            str(Path(__file__).with_name("get_request.py")),
            "--local",
            "--db",
            str(self.path),
        ]
        self.assertEqual(
            json.loads(subprocess.check_output([*reader, "demo"])), request
        )
        dest = self.path.parent / "request.json"
        subprocess.run([*reader, "demo", "-o", str(dest)], check=True)
        self.assertEqual(dest.stat().st_mode & 0o777, 0o600)
        self.assertNotEqual(
            subprocess.run(
                [*reader, "demo", "-o", str(dest)], capture_output=True, check=False
            ).returncode,
            0,
        )
        self.assertNotEqual(
            subprocess.run(
                [*reader, "missing"], capture_output=True, check=False
            ).returncode,
            0,
        )
