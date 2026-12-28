# SPDX-License-Identifier: Apache-2.0
"""V3 API on the SGLang scheduler. Only one job may own the erase ranks."""

import asyncio
import json
import logging
import tempfile
import time
import uuid
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException, Request
from sglang.multimodal_gen.runtime.entrypoints.openai.stores import VIDEO_STORE
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
    build_sampling_params,
    process_generation_batch,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.video_cancel import publish_cancel
from sglang.multimodal_gen.runtime.entrypoints.openai.video_progress import (
    VIDEO_PROGRESS,
)
from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
from sglang.multimodal_gen.runtime.erase.media import Archive, Storage, callback_url
from sglang.multimodal_gen.runtime.erase.protocol import GenerateRequest
from sglang.multimodal_gen.runtime.scheduler_client import async_scheduler_client

router = APIRouter(tags=["erase"])
logger = logging.getLogger(__name__)


async def require_erase_submission(request: Request):
    if request.method == "POST":
        raise HTTPException(400, "Submit erase requests at /generate")


async def callback(url, status, progress, reason="", output=""):
    if not url:
        return
    data = {"status": status, "progress": progress, "reason": reason, "output": output}
    async with httpx.AsyncClient(timeout=10) as client:
        attempt = 0
        while True:
            try:
                response = await client.post(url, json=data)
                if response.is_success:
                    return
            except httpx.HTTPError:
                logger.warning("Erase callback delivery failed")
            if status != "succeeded":
                return
            attempt += 1
            await asyncio.sleep(min(2 * attempt, 10))


async def progress(job_id, url):
    while True:
        state = await VIDEO_STORE.get(job_id)
        await callback(url, "running", state["progress"])
        await asyncio.sleep(10)


class EraseJobs:
    def __init__(self, server_args):
        self.args = server_args
        self.cfg = server_args.pipeline_config
        self.active = None
        self.task_id = None
        self.job_id = None
        self.interrupted = False
        self.stopped = False
        self.controlling = False

    def batch(self, job_id, **kwargs):
        sampling = build_sampling_params(
            job_id,
            prompt="",
            output_path=self.args.output_path,
            num_inference_steps=self.cfg.steps,
            save_output=True,
            return_file_paths_only=True,
            **kwargs,
        )
        return prepare_request(self.args, sampling)

    async def submit(self, req):
        if self.job_id or self.stopped or self.controlling:
            return {"code": 2, "msg": f"Task {self.task_id} is already running."}
        self.interrupted = False
        self.task_id = req.taskId
        self.job_id = uuid.uuid4().hex
        url = "" if self.cfg.archive_root else callback_url(req)
        try:
            media = await asyncio.to_thread(
                Archive if self.cfg.archive_root else Storage, self.cfg, req
            )
            self.active = asyncio.create_task(self.run(media, url))
            return {"code": 0, "msg": ""}
        except asyncio.CancelledError:
            self.job_id = None
            raise
        except Exception as exc:
            logger.exception("Could not prepare erase input storage")
            self.job_id = None
            await callback(url, "failed", 100, str(exc))
            return {"code": 1, "msg": str(exc)}

    async def infer(self, inputs, url, start):
        job_id = self.job_id
        if self.interrupted:
            raise RuntimeError("Erase interrupted")
        deadline = start + inputs["timeout"] if inputs["timeout"] else None
        batch = self.batch(job_id, erase_inputs=inputs)
        batch.extra["erase_deadline"] = deadline
        batch.cancellable = True
        batch.report_progress = bool(url)
        VIDEO_PROGRESS.register(job_id, 1)
        await VIDEO_STORE.upsert(job_id, {"status": "queued", "progress": 0})
        notifier = asyncio.create_task(progress(job_id, url)) if url else None
        try:
            paths, _ = await process_generation_batch(async_scheduler_client, batch)
            (result,) = map(Path, paths)
            if self.interrupted:
                raise RuntimeError("Erase interrupted")
            return result
        finally:
            if notifier:
                notifier.cancel()
                await asyncio.gather(notifier, return_exceptions=True)
            VIDEO_PROGRESS.unregister(job_id)
            await VIDEO_STORE.pop(job_id)

    async def run(self, media, url):
        start = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="erase-") as scratch:
                inputs = await asyncio.to_thread(media.prepare, Path(scratch))
                result = await self.infer(inputs, url, start)
                if result.parent != Path(scratch) or not result.stat().st_size:
                    raise RuntimeError("Invalid erase result")
                if isinstance(media, Archive):
                    await asyncio.to_thread(media.save, self.args, start, result)
                else:
                    key = await asyncio.to_thread(media.deliver, result)
                    await callback(
                        url, "succeeded", 100, output=json.dumps({"gen_video_url": key})
                    )
        except Exception as exc:
            logger.exception("Erase job failed")
            if isinstance(media, Archive):
                await asyncio.to_thread(media.save, self.args, start, error=str(exc))
            else:
                await callback(url, "failed", 100, str(exc))
        finally:
            self.active = self.job_id = None

    async def shutdown(self):
        if self.active:
            self.active.cancel()
            await asyncio.gather(self.active, return_exceptions=True)

    async def control(self, action):
        if self.controlling or (self.job_id and not self.active):
            return 2
        self.controlling = True
        try:
            if self.job_id:
                if action == "start":
                    return 2
                publish_cancel(self.job_id)
                self.interrupted = True
            batch = self.batch(uuid.uuid4().hex, erase_control=action)
            await process_generation_batch(async_scheduler_client, batch)
            self.stopped = action == "kill"
            return 1
        except Exception:
            logger.exception("Erase control failed")
            return 0
        finally:
            self.controlling = False


@router.post("/generate")
async def generate(request: Request, body: GenerateRequest):
    return await request.app.state.erase_jobs.submit(body)


@router.get("/kill")
@router.get("/start")
@router.get("/restart")
async def control(request: Request):
    return await request.app.state.erase_jobs.control(request.url.path.lstrip("/"))


@router.get("/healthz")
async def healthz():
    return "OK"
