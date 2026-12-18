# SPDX-License-Identifier: Apache-2.0
"""Real local HTTP and S3 protocol transfers with a stand-in GPU worker."""

import asyncio
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.pipeline import Request
from runtime.faceswap.server import _Jobs
from runtime.faceswap.service import FaceSwapRequest
from runtime.faceswap.storage import StorageConfig, locate, result_key


class _Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data=b""):
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.server.reads.append((self.path, bool(self.headers.get("Authorization"))))
        if self.path in self.server.files:
            self.reply(200, self.server.files[self.path])
        else:
            self.reply(404)

    def do_PUT(self):
        if self.server.reject:
            self.reply(403)
            return
        self.server.upload = (
            self.path,
            self.headers["Content-Type"],
            self.headers["Cache-Control"],
            self.rfile.read(int(self.headers["Content-Length"])),
        )
        self.reply(200)

    def do_POST(self):
        self.server.callbacks.append(
            json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        )
        self.reply(503 if self.path == "/retry" else 204)


class _Worker:
    def __init__(self, root):
        self.data_root, self.output_root = root, root / "jobs"
        self.release = threading.Event()
        self.release.set()
        self.started = threading.Event()

    def request(self, data):
        return Request.parse(data, self.data_root, self.output_root)

    def run(self, pair, name, report):
        self.started.set()
        report(65)
        self.release.wait(6)
        report(100)
        folder = self.output_root / name
        folder.mkdir()
        shutil.copyfile(pair.video, folder / pair.result_name)
        info = {"num_frames": 22, "fps": "25/1", "result_wh": [64, 64]}
        (folder / "meta.json").write_text(json.dumps({"headswap": info}))

    def close(self):
        pass


class ServiceTest(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.video = cls.root / "clip.mov"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=s=64x64:r=25:d=0.88",
                "-c:v",
                "libx264",
                str(cls.video),
            ],
            check=True,
        )
        (cls.root / "head.png").write_bytes(b"test head")
        cls.http = ThreadingHTTPServer(("127.0.0.1", 0), _Endpoint)
        cls.addClassCleanup(cls.http.server_close)
        cls.addClassCleanup(cls.http.shutdown)
        threading.Thread(target=cls.http.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.http.server_port}"
        cls.http.files = {
            "/video.mov": cls.video.read_bytes(),
            "/other/clip.mov": cls.video.read_bytes(),
            "/media/head.png": b"test head",
        }

    async def asyncSetUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                {"FACESWAP_ALLOWED_ORIGINS": self.url, "SGLANG_CLOUD_STORAGE_TYPE": ""},
            )
        )
        self.enterContext(patch("runtime.faceswap.service.CALLBACK_RETRY_DELAY", 0.01))
        self.http.reject = False
        self.http.reads, self.http.callbacks, self.http.upload = [], [], None
        self.worker = _Worker(self.root)
        self.jobs = _Jobs(self.worker)
        self.local = {
            "video_input_path": "clip.mov",
            "head_image_path": "head.png",
            "num_frames": 22,
        }
        self.storage = {
            "endpoint": self.url,
            "bucketName": "media",
            "rootUser": "test",
            "rootPass": "example-secret",
            "prefix": "/flowcut/",
            "provider": "cos",
        }
        self.remote = {
            "minioConfig": self.storage,
            "videoUrl": "s3://other/clip.mov",
            "headImageUrl": self.url + "/media/head.png",
            "callbackUrl": self.url + "/callback",
            "outputObjectKey": "/flowcut/edits/clip.mp4",
            "output_bucket": "results",
        }

    async def asyncTearDown(self):
        self.worker.release.set()
        await self.jobs.close()
        self.assertFalse(list(self.worker.output_root.glob(".faceswap-input-*")))

    async def run_job(self, payload):
        response = await self.jobs.submit(payload)
        self.assertEqual(response["code"], 0, response)
        await asyncio.wait_for(self.jobs.active, 20)
        await asyncio.gather(*self.jobs.callbacks)
        job = await self.jobs.lookup(response["id"])
        self.assertNotIn("example-secret", json.dumps([job, self.http.callbacks]))
        persisted = self.jobs.queue.get(response["id"])
        self.assertEqual(persisted, job)
        return job

    async def test_aliases_cos_and_minio_keys(self):
        config = StorageConfig.model_validate(self.storage)
        self.assertEqual(locate("inputs/a.mov", config), ("media", "inputs/a.mov"))
        for key in ["edits/id.mp4", "/flowcut/edits/id", " edits/id.avi "]:
            self.assertEqual(
                result_key(config, key, "job", ".mov"), "flowcut/edits/id.mov"
            )
        self.assertRegex(
            result_key(config, "", "job", ".mov"),
            r"^flowcut/\d{4}/\d\d/\d\d/\d{6}_job\.mov$",
        )
        settings = {
            "endpoint": "bucket.cos.ap-test.myqcloud.com",
            "useSSL": True,
            "bucket_name": "bucket",
            "access_key": "example",
            "secret_key": "example",
            "prefix": "edit",
        }
        inferred = StorageConfig.model_validate(settings)
        self.assertTrue(inferred.cos)
        explicit = StorageConfig.model_validate(dict(settings, provider="minio"))
        self.assertEqual(result_key(explicit, "a", "job", ".webm"), "a.webm")
        self.assertEqual(
            FaceSwapRequest.model_validate({**self.local, "task_id": "x"}).task_id, "x"
        )

    async def test_reject_before_reserving_and_redact(self):
        for invalid in (
            {"minioConfig": "example-secret"},
            {"minioConfig": dict(self.storage, secret="example-secret")},
            {"callbackUrl": "file:///tmp/a"},
            {"callbackUrl": "https://media.example:example-secret/path"},
            {"videoUrl": "https://unlisted.invalid/input.mov"},
            {"headImageUrl": "s3://bucket/head.png"},
            {"output_storage": "s3"},
            {"outputObjectKey": "/a/../result.mov"},
            {"timeout": 0},
            {"preserveAudio": 1},
            {"staged_dir": ".faceswap-input-user"},
        ):
            reply = await self.jobs.submit({**self.local, **invalid})
            self.assertEqual(reply["code"], 1, reply)
            self.assertNotIn("example-secret", str(reply))
            self.assertFalse(self.jobs.admission.locked())
        self.assertFalse(self.worker.started.is_set())

    async def test_http_local_mix_callback_failure_and_limit(self):
        payload = {
            **self.local,
            "video_url": self.url + "/video.mov",
            "callback_url": self.url + "/retry",
        }
        job = await self.run_job(payload)
        self.assertEqual(job["status"], "completed")
        self.assertEqual((job["size"], job["seconds"]), ("64x64", "0.88"))
        self.assertEqual(job["callback_status"], "failed")
        self.assertEqual(len(self.http.callbacks), 3)
        self.assertEqual(self.http.reads, [("/video.mov", False)])
        self.assertEqual(Path(job["file_path"]).read_bytes(), self.video.read_bytes())
        with patch.dict(os.environ, {"FACESWAP_MAX_INPUT_BYTES": "10"}):
            job = await self.run_job({**payload, "callback_url": None})
        self.assertEqual(job["status"], "failed")
        self.assertIsNone(job["file_path"])

    @unittest.skipUnless(importlib.util.find_spec("boto3"), "requires service image")
    async def test_s3_put_and_callback(self):
        job = await self.run_job(self.remote)
        self.assertEqual(job["status"], "completed", job)
        self.assertEqual(
            self.http.reads, [("/other/clip.mov", True), ("/media/head.png", True)]
        )
        key = "flowcut/edits/clip.mov"
        self.assertEqual(
            self.http.upload,
            (
                "/results/" + key,
                "application/octet-stream",
                "private, no-store",
                self.video.read_bytes(),
            ),
        )
        self.assertEqual(job["url"], self.url + "/results/" + key)
        self.assertIsNone(job["file_path"])
        self.assertFalse((self.worker.output_root / job["id"] / "result.mov").exists())
        event = self.http.callbacks[-1]
        self.assertEqual((event["status"], event["progress"]), ("succeeded", 100))
        self.assertEqual(json.loads(event["output"])["gen_video_url"], key)

    @unittest.skipUnless(importlib.util.find_spec("boto3"), "requires service image")
    async def test_upload_failure_and_global_config(self):
        self.http.reject = True
        job = await self.run_job(self.remote)
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["error"]["message"], "Video upload failed")
        self.assertIsNone(job["url"])
        self.assertNotIn("object_key", job)
        self.assertEqual(self.http.callbacks[-1]["status"], "failed")
        self.assertEqual(self.http.callbacks[-1]["output"], "")
        self.http.reject = False
        with patch.dict(
            os.environ,
            {
                "SGLANG_CLOUD_STORAGE_TYPE": "s3",
                "SGLANG_S3_ENDPOINT_URL": self.url,
                "SGLANG_S3_BUCKET_NAME": "media",
                "SGLANG_S3_ACCESS_KEY_ID": "test",
                "SGLANG_S3_SECRET_ACCESS_KEY": "example-secret",
            },
        ):
            job = await self.run_job(dict(self.local, outputObjectKey="out"))
        self.assertEqual(job["url"], self.url + "/media/out.mov")

    async def test_cancellation_timeout_progress_and_recovery(self):
        with patch("runtime.faceswap.service.CALLBACK_INTERVAL", 0.025):
            for explicit in (True, False):
                self.http.callbacks.clear()
                self.worker.release.clear()
                self.worker.started.clear()
                reply = await self.jobs.submit(
                    dict(self.local, timeout=1, callbackUrl=self.url + "/status")
                )
                name = reply["id"]
                self.assertTrue(await asyncio.to_thread(self.worker.started.wait, 3))
                await asyncio.sleep(0.17 if explicit else 1.15)
                if explicit:
                    self.assertTrue((await self.jobs.cancel(name))["cancel_requested"])
                self.assertEqual((await self.jobs.submit(self.local))["code"], 2)
                self.worker.release.set()
                await self.jobs.active
                await asyncio.gather(*self.jobs.callbacks)
                job = await self.jobs.lookup(name)
                self.assertEqual(job["status"], "failed")
                self.assertIn(
                    "cancelled" if explicit else "timed out", job["error"]["message"]
                )
                *running, failure = self.http.callbacks
                self.assertEqual(failure["status"], "failed")
                self.assertTrue(running)
                self.assertTrue(all(e["status"] == "running" for e in running))
                values = [e["progress"] for e in running]
                self.assertEqual(values, sorted(set(values)))
                self.assertEqual(values[-1], 65)
                self.assertEqual(failure["progress"], 65)
                self.assertEqual(await self.jobs.cancel(name), job)
        self.assertEqual((await self.run_job(self.local))["status"], "completed")
