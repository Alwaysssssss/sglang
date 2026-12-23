# SPDX-License-Identifier: Apache-2.0
"""Single-GPU FaceSwap API for the image without FastAPI or SGLang dependencies."""

import asyncio
import json
import logging
import os
import re
import shutil
import signal
import stat
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from ..entrypoints.openai.stores import VideoJobStore
from .media import VIDEO_TYPES, result_fields
from .pipeline import FaceSwapEngine
from .service import Jobs

logger = logging.getLogger(__name__)
_TASK_ID = r"[A-Za-z0-9_-]{1,128}"
_SUBMIT = "/v1/videos/faceswaps"


class _Jobs(Jobs):
    def __init__(self, pipeline, history_size=256, *, port=30000):
        super().__init__(
            pipeline.data_root,
            pipeline.output_root,
            VideoJobStore(),
            history_size=history_size,
            port=port,
            execution=getattr(pipeline, "execution", None),
            reference=getattr(pipeline, "reference", False),
        )
        self.loop = asyncio.get_running_loop()
        self.pipeline = pipeline
        self.gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="faceswap")

    def parse(self, data):
        return self.pipeline.request(data)

    def open_result(self, job_id, name):
        # Reject symlinks at both levels even if another process modifies the
        # shared output directory between job completion and download.
        directory = os.open(
            self.pipeline.output_root / job_id,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        )
        try:
            fd = os.open(
                name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=directory,
            )
        finally:
            os.close(directory)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
            os.close(fd)
            raise OSError("invalid result")
        return os.fdopen(fd, "rb")

    async def generate(self, job_id, pair, control):
        def report(progress):
            control.check()
            asyncio.run_coroutine_threadsafe(
                self.store.record_scheduler_progress(job_id, int(progress)), self.loop
            )

        if self.pipelined and isinstance(self.pipeline, FaceSwapEngine):
            # Keep all CUDA work and mutable model caches on the one owner
            # thread. Only a completed, request-local job goes to the CPU.
            job = await control.join_work(
                self.loop.run_in_executor(
                    self.gpu, self.pipeline.run_to_post, pair, job_id, report
                )
            )
            await self._handoff(control, "delivery")
            await control.join_work(asyncio.to_thread(self.pipeline.post, job))
        else:
            await control.join_work(
                self.loop.run_in_executor(
                    self.gpu, self.pipeline.run, pair, job_id, report
                )
            )
        control.check()
        self.open_result(job_id, pair.result_name).close()
        result = self.output_root / job_id / pair.result_name
        if result.with_name("meta.json").is_file():
            return await control.join_work(asyncio.to_thread(result_fields, result))
        return {}

    async def close(self):
        self.closing = True
        # Drain in the same order as dispatch. Cleanup needs the CUDA thread.
        async with self.admission, self.slots["model"], self.slots["delivery"]:
            try:
                await self.loop.run_in_executor(self.gpu, self.pipeline.close)
            finally:
                self.gpu.shutdown()
        await asyncio.gather(*self.callbacks, return_exceptions=True)


class _Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_request(self, code="-", size="-"):
        logger.debug("%r %s", self.requestline, code)

    def _call(self, coroutine):
        future = asyncio.run_coroutine_threadsafe(coroutine, self.server.jobs.loop)
        return future.result()

    def _json(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path == "/v1/videos":
            return self._json(400, {"detail": f"Submit FaceSwap jobs at {_SUBMIT}"})
        if self.path != _SUBMIT:
            return self._json(404, {"detail": "Unknown route"})
        if self.headers.get_content_type() != "application/json":
            return self._json(415, {"detail": "Expected application/json"})
        try:
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or "Transfer-Encoding" in self.headers:
                raise ValueError("Expected one Content-Length")
            size = int(lengths[0])
            if not 0 < size <= 16384:
                return self._json(413, {"detail": "Expected 1 to 16384 bytes"})
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError("Incomplete body")
            response = self._call(self.server.jobs.submit(json.loads(body)))
        except (ValueError, TypeError, RecursionError) as exc:
            response = {"code": 1, "message": str(exc), "id": None}
        self._json(200, response)

    def do_DELETE(self):
        match = re.fullmatch(rf"/v1/videos/({_TASK_ID})", self.path)
        job = self._call(self.server.jobs.cancel(match[1])) if match else None
        if not job:
            return self._json(404, {"detail": "Video not found"})
        return self._json(200, job)

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, self._call(self.server.jobs.health()))
        if self.path.partition("?")[0] == "/admin/queue":
            params = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
            status = params.get("status", [None])[-1]
            try:
                limit = int(params.get("limit", ["100"])[-1])
                if not 1 <= limit <= 1000:
                    raise ValueError
            except ValueError:
                return self._json(422, {"detail": "limit must be in [1, 1000]"})
            return self._json(
                200, self._call(self.server.jobs.admin_queue(status, limit))
            )
        match = re.fullmatch(
            rf"/v1/videos/({_TASK_ID})(/content|/progress)?", self.path
        )
        if not match:
            return self._json(404, {"detail": "Unknown route"})
        job_id, content = match.groups()
        jobs = self.server.jobs
        job = self._call(jobs.lookup(job_id))
        if not job:
            return self._json(404, {"detail": "Video not found"})
        if content != "/content":
            return self._json(200, job)
        if job["status"] != "completed":
            return self._json(404, {"detail": "Video output is not available"})
        try:
            if not job["file_path"]:
                return self._json(400, {"detail": "Use the cloud URL"})
            path = Path(job["file_path"])
            result = jobs.open_result(job_id, path.name)
        except OSError:
            return self._json(404, {"detail": "Video not found"})
        with result:
            self.send_response(200)
            self.send_header("Content-Type", VIDEO_TYPES[path.suffix])
            self.send_header("Cache-Control", "private, no-store")
            self.send_header(
                "Content-Disposition", f'attachment; filename="{path.name}"'
            )
            self.send_header("Content-Length", str(os.fstat(result.fileno()).st_size))
            self.end_headers()
            shutil.copyfileobj(result, self.wfile)


async def _serve(pipeline, host, port):
    stop = asyncio.Event()
    with ThreadingHTTPServer((host, port), _Handler) as http:
        jobs = http.jobs = _Jobs(pipeline, port=http.server_port)
        for sig in (signal.SIGINT, signal.SIGTERM):
            jobs.loop.add_signal_handler(sig, stop.set)
        listener = jobs.loop.run_in_executor(None, http.serve_forever)
        logger.info("FaceSwap listening on %s:%d", host, http.server_port)
        try:
            await asyncio.wait(
                [asyncio.create_task(stop.wait()), listener],
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            jobs.closing = True
            await asyncio.to_thread(http.shutdown)
            await jobs.close()
            await listener


def serve(pipeline, host, port):
    asyncio.run(_serve(pipeline, host, port))
