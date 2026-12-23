# SPDX-License-Identifier: Apache-2.0
"""Admission and delivery common to the SGLang and direct HTTP frontends."""

import asyncio
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .delivery import MediaError, validate_source
from .denoising import DenoiseProfile, Denoising
from .frames import DEFAULT_FRAME_STRATEGY, FrameStrategy, validate_frames
from .pipeline import IMAGE, VIDEO, Request
from .queue_store import BusyTaskError, QueueStore
from .storage import (
    StorageConfig,
    Transfers,
    allowed_origin,
    global_storage,
    locate,
    object_key,
    result_key,
)

logger = logging.getLogger(__name__)
CALLBACK_INTERVAL = 5
CALLBACK_RETRY_DELAY = 1


class FaceSwapRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, populate_by_name=True, hide_input_in_errors=True
    )
    task_id: str | None = Field(None, alias="taskId", pattern=r"^[A-Za-z0-9_-]{1,128}$")
    video_input_path: str | None = None
    head_image_path: str | None = None
    video_url: str | None = Field(None, alias="videoUrl")
    head_image_url: str | None = Field(None, alias="headImageUrl")
    num_frames: int | Literal["auto"] = "auto"
    frame_strategy: FrameStrategy = DEFAULT_FRAME_STRATEGY
    denoise_profile: DenoiseProfile | None = Field(None, alias="denoiseProfile")
    faster_steps: int | None = Field(None, alias="fasterSteps")
    seed: int = Field(42, ge=0, lt=2**32)
    timeout: int = -1
    callback_url: str | None = Field(None, alias="callbackUrl")
    preserve_audio: bool = Field(True, alias="preserveAudio")
    output_format: Literal["mp4", "source"] | None = Field(None, alias="outputFormat")
    minio_config: StorageConfig | None = Field(None, alias="minioConfig")
    output_storage: Literal["s3", "local"] = "local"
    output_object_key: str | None = Field(None, alias="outputObjectKey")
    output_bucket: str | None = Field(
        None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,254}$"
    )

    @model_validator(mode="after")
    def validate_options(self):
        validate_frames(self.num_frames, self.frame_strategy)
        if not (self.video_url or self.video_input_path) or not (
            self.head_image_url or self.head_image_path
        ):
            raise ValueError("Provide both video and head image")
        if self.timeout != -1 and not 1 <= self.timeout <= 2**31 - 1:
            raise ValueError("timeout must be -1 or a positive number of seconds")
        if self.callback_url:
            allowed_origin(self.callback_url)
        if self.minio_config:
            allowed_origin(self.minio_config.endpoint)
        if self.output_object_key and self.output_object_key.strip():
            object_key(self.output_object_key)
        return self

    def resolve(self, root, cloud):
        inputs = {
            "seed": self.seed,
            "num_frames": self.num_frames,
            "frame_strategy": self.frame_strategy,
            "denoise_profile": self.denoise_profile,
            "faster_steps": self.faster_steps,
            "preserve_audio": self.preserve_audio,
            "source_format": self.output_format == "source"
            or (
                self.output_format is None
                and bool(cloud or self.video_url or self.head_image_url)
            ),
        }
        remote = {}
        for name, local, url, suffixes, default in (
            ("video", self.video_input_path, self.video_url, VIDEO, ".mp4"),
            ("head_image", self.head_image_path, self.head_image_url, IMAGE, ".png"),
        ):
            if url:
                location = locate(url, self.minio_config)
                suffix = Path(unquote(urlsplit(url).path)).suffix.lower() or default
                if suffix not in suffixes:
                    raise ValueError(f"Invalid {name} extension")
                remote[name] = location
                inputs[name] = name + suffix
            else:
                try:
                    path = (root / local).resolve(strict=True)
                    if not path.is_file() or path.suffix.lower() not in suffixes:
                        raise ValueError
                    inputs[name] = str(path.relative_to(root))
                except (OSError, RuntimeError, ValueError):
                    raise ValueError(f"Invalid {name} inside data_root") from None
        return inputs, remote


def callback_body(job, elapsed):
    output = ""
    status = "running"
    if job["status"] == "completed":
        status = "succeeded"
        output = json.dumps(
            {
                "gen_video_url": job.get("object_key")
                or job.get("url")
                or job["file_path"],
                "duration": round(elapsed, 3),
            }
        )
    elif job["status"] == "failed":
        status = "failed"
    return {
        "status": status,
        "progress": job["progress"],
        "reason": (job.get("error") or {}).get("message", ""),
        "output": output,
    }


def _post(url, body, timeout):
    try:
        with requests.Session() as session:
            session.trust_env = False
            with session.post(
                url, json=body, stream=True, allow_redirects=False, timeout=timeout
            ) as response:
                return 200 <= response.status_code < 300
    except requests.RequestException:
        return False


class Control:
    """Cooperative cancellation. Keep the GPU slot until its owner has returned."""

    def __init__(self, job_id, timeout):
        self.job_id = job_id
        self.stage = "input"
        self.started = time.monotonic()
        self.deadline = self.started + timeout if timeout > 0 else None
        self.reason = None
        self.interrupt = None
        self.done = asyncio.Event()

    def cancel(self, reason):
        if not self.reason and not self.done.is_set():
            self.reason = reason
            if self.interrupt:
                self.interrupt()

    def check(self):
        if self.reason or (self.deadline and time.monotonic() >= self.deadline):
            raise InterruptedError(self.reason or "Request timed out.")

    async def join_work(self, work):
        """Turn a server shutdown into cooperative cancellation of blocking work.

        Cancelling asyncio.to_thread cannot stop its thread. Keep temporary
        files, transfer clients and stage locks alive until the worker returns.
        Callers check cancellation after applying any committed DB transition.
        """
        task = asyncio.ensure_future(work)
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                # Repeated shutdown signals must not detach a live thread.
                self.cancel("Request cancelled.")
        return task.result()


async def _notify(jobs, control, url):
    """Serialize progress and terminal events without occupying the next GPU slot."""
    last = 0
    while not control.done.is_set():
        try:
            await asyncio.wait_for(control.done.wait(), CALLBACK_INTERVAL)
        except TimeoutError:
            job = await jobs.lookup(control.job_id)
            if job and job["status"] == "in_progress" and job["progress"] > last:
                last = job["progress"]
                await asyncio.to_thread(_post, url, callback_body(job, 0), 5)
    job = await jobs.lookup(control.job_id)
    if not job:
        return
    body = callback_body(job, control.elapsed)
    for attempt in range(3):
        if await asyncio.to_thread(_post, url, body, 10):
            await jobs.record_callback(control.job_id, "delivered")
            return
        if attempt < 2:
            await asyncio.sleep(CALLBACK_RETRY_DELAY)
    await jobs.record_callback(control.job_id, "failed")
    logger.warning("FaceSwap terminal callback failed for %s", control.job_id)


class Jobs:
    def __init__(
        self,
        root,
        output,
        store,
        *,
        history_size=256,
        model="faceswap",
        port=30000,
        execution=None,
        reference=False,
    ):
        self.data_root = Path(root).resolve(strict=True)
        self.output_root = Path(output).resolve()
        self.output_root.mkdir(exist_ok=True, parents=True)
        self.store = store
        self.model = model
        self.execution = execution or {}
        self.reference = reference
        Denoising.resolve(self.execution, reference=reference)
        self.backend_url = f"http://127.0.0.1:{port}"
        self.pipelined = os.environ.get("FACESWAP_PIPELINE") == "1"
        self.queue = QueueStore(
            self.output_root / "queue.sqlite3", pipelined=self.pipelined
        )
        self.history = deque(maxlen=history_size)
        self.slots = {stage: asyncio.Lock() for stage in ("input", "model", "delivery")}
        self.admission = self.slots["input"]
        self.controls = {}
        self.active = None
        self.closing = False
        self.callbacks = set()

    def parse(self, data):
        return Request.parse(data, self.data_root, self.output_root)

    def _pair(self, data):
        pair = self.parse(data)
        pair.check_frame_limit()
        return pair

    def start(self, job_id, coroutine):
        return asyncio.create_task(coroutine)

    async def generate(self, job_id, pair, control):
        raise NotImplementedError

    async def submit(self, payload):
        try:
            req = FaceSwapRequest.model_validate(payload)
        except ValidationError as exc:
            # Never reflect input values, credential-bearing URLs or unknown keys.
            error = exc.errors(
                include_input=False, include_context=False, include_url=False
            )[0]
            if error["type"] == "value_error":
                message = error["msg"]
            elif error["type"] == "extra_forbidden":
                message = "Unsupported FaceSwap field"
            else:
                field = error["loc"][0] if error["loc"] else "FaceSwap request"
                message = f"Invalid {field}"
            return {"code": 1, "message": message, "id": None}
        # Resolve before admission so the queue records the effective settings
        # for local and remote requests, including server defaults.
        try:
            req.denoise_profile, req.faster_steps = Denoising.resolve(
                self.execution,
                req.denoise_profile,
                req.faster_steps,
                reference=self.reference,
            )
        except ValueError as exc:
            return {"code": 1, "message": str(exc), "id": req.task_id}
        job_id = req.task_id or uuid.uuid4().hex
        if self.closing:
            return {"code": 1, "message": "Server draining", "id": job_id}
        if job_id in self.controls:
            return {"code": 1, "message": "taskId already exists", "id": job_id}
        if self.admission.locked():
            return {"code": 2, "message": "A task is running.", "id": job_id}
        await self.admission.acquire()
        submitted = False
        try:
            if (
                os.path.lexists(self.output_root / job_id)
                or await asyncio.to_thread(self.queue.get, job_id) is not None
            ):
                return {"code": 1, "message": "taskId already exists", "id": job_id}
            control = Control(job_id, req.timeout)
            config = req.minio_config or global_storage()
            if not config and (
                req.output_storage == "s3" or req.output_object_key or req.output_bucket
            ):
                raise ValueError(
                    "Cloud output requires minioConfig or server S3 configuration"
                )
            inputs, remote = await asyncio.to_thread(
                req.resolve, self.data_root, config
            )
            pair = None if remote else await asyncio.to_thread(self._pair, inputs)
            job = {
                "id": job_id,
                "object": "video",
                "model": self.model,
                "denoise_profile": req.denoise_profile,
                "faster_steps": req.faster_steps,
                "status": "queued",
                "progress": 0,
                "created_at": int(time.time()),
                "seconds": "",
                "error": None,
                "url": None,
                "file_path": None,
            }
            if req.callback_url:
                job["callback_status"] = "pending"
            reservation = asyncio.create_task(
                asyncio.to_thread(self.queue.admit, job, req, self.backend_url)
            )
            try:
                await asyncio.shield(reservation)
                await self.store.upsert(job_id, job)
                self.controls[job_id] = control
                # Keep the task referenced until it releases its own slot.
                control.task = self.active = self.start(
                    job_id, self._dispatch(control, req, config, inputs, remote, pair)
                )
            except BaseException:
                # Cancelling the client cannot stop a database write in a thread.
                # Only release the slot if this submission actually acquired it.
                await control.join_work(reservation)
                self.controls.pop(job_id, None)
                await control.join_work(
                    asyncio.to_thread(
                        self.queue.finish,
                        {
                            **job,
                            "status": "failed",
                            "error": {"message": "Submission failed"},
                            "completed_at": int(time.time()),
                        },
                    )
                )
                await self.store.pop(job_id)
                raise
            submitted = True
            return {"code": 0, "message": "Task submitted", "id": job_id}
        except BusyTaskError:
            return {"code": 2, "message": "A task is running.", "id": job_id}
        except (ValueError, TypeError) as exc:
            return {"code": 1, "message": str(exc), "id": job_id}
        except Exception as exc:  # noqa: BLE001 - redact SDK and filesystem errors
            logger.error(
                "FaceSwap submission %s failed (%s)", job_id, type(exc).__name__
            )
            return {"code": 1, "message": "Submission failed", "id": job_id}
        finally:
            if not submitted:
                self.admission.release()

    async def lookup(self, job_id):
        if job_id in self.controls or job_id in self.history:
            job = await self.store.get(job_id)
            if job:
                return job.copy()
        return await asyncio.to_thread(self.queue.get, job_id)

    async def list_page(self, **options):
        page = await asyncio.to_thread(self.queue.list_page, **options)
        for i, job in enumerate(page["data"]):
            if job["id"] in self.controls:
                page["data"][i] = await self.lookup(job["id"])
        return page

    async def admin_queue(self, status=None, limit=100):
        snapshot = await asyncio.to_thread(self.queue.snapshot, status, limit)
        for row in snapshot["tasks"]:
            if row["task_id"] in self.controls:
                row["backend_response"] = await self.lookup(row["task_id"])
        return snapshot

    async def health(self):
        health = {
            "status": "ok",
            "backends": {"faceswap": True},
            "queue": await asyncio.to_thread(self.queue.counts),
        }
        if self.pipelined:
            health["pipeline"] = {
                "accepting": not self.closing and not self.admission.locked(),
                **{name: lock.locked() for name, lock in self.slots.items()},
            }
        return health

    async def record_callback(self, job_id, status):
        await asyncio.to_thread(self.queue.callback, job_id, status)
        await self.store.update_fields(job_id, {"callback_status": status})

    async def cancel(self, job_id):
        if not await asyncio.to_thread(self.queue.cancel, job_id):
            # A terminal commit can precede the in-memory update by one turn.
            return await asyncio.to_thread(self.queue.get, job_id)
        if control := self.controls.get(job_id):
            control.cancel("Request cancelled.")
            await self.store.update_fields(job_id, {"cancel_requested": True})
        return await self.lookup(job_id)

    async def _sync(self, control):
        # Querying /progress does not require a write for every denoising step.
        previous = None
        while not control.done.is_set():
            try:
                await asyncio.wait_for(control.done.wait(), 1)
                return
            except TimeoutError:
                pass
            job = await self.lookup(control.job_id)
            try:
                cancelling = await asyncio.to_thread(
                    self.queue.sync, control.job_id, job if job != previous else None
                )
            except sqlite3.Error:
                logger.warning("Could not refresh FaceSwap task %s", control.job_id)
                continue
            previous = job
            if cancelling:
                control.cancel("Request cancelled.")
                await self.store.update_fields(
                    control.job_id, {"cancel_requested": True}
                )
                return

    def _stage(self, transfers, directory, inputs, remote):
        staged = {**inputs, "staged_dir": directory.name}

        def fetch(name):
            if name in remote:
                transfers.download(remote[name], directory / inputs[name])
            else:
                src = self.data_root / inputs[name]
                if src.resolve(strict=True) != src:
                    raise ValueError("Local input changed")
                staged[name] = name + src.suffix.lower()
                shutil.copyfile(src, directory / staged[name])

        if self.pipelined and len(remote) == 2:
            # Construct the lazy object-store client before sharing it.
            if any(bucket for bucket, _ in remote.values()):
                transfers.sdk()
            with ThreadPoolExecutor(max_workers=1) as pool:
                head = pool.submit(fetch, "head_image")
                fetch("video")
                head.result()
        else:
            fetch("video")
            fetch("head_image")
        return self._pair(staged)

    async def _handoff(self, control, stage):
        """Hold the old slot until the next one and its DB reservation are ready."""
        if control.stage == stage or (stage == "delivery" and not self.pipelined):
            return
        slot = self.slots[stage]
        if self.pipelined:
            while True:
                control.check()
                try:
                    # A queued cancellation must not wait for a long video.
                    await asyncio.wait_for(slot.acquire(), timeout=0.25)
                    break
                except TimeoutError:
                    pass
        try:
            control.check()
            job_id = control.job_id
            if stage == "model":
                started = await control.join_work(
                    asyncio.to_thread(
                        self.queue.running, job_id, await self.lookup(job_id)
                    )
                )
            else:
                started = await control.join_work(
                    asyncio.to_thread(self.queue.delivering, job_id)
                )
            if not started:
                control.cancel("Request cancelled.")
                control.check()
        except BaseException:
            if self.pipelined:
                slot.release()
            raise
        if self.pipelined:
            self.slots[control.stage].release()
            control.stage = stage
        control.check()

    async def _dispatch(self, control, req, config, inputs, remote, pair):
        job_id = control.job_id
        timer = None
        result = None
        failure = "Input preparation failed"
        if control.deadline:
            timer = asyncio.get_running_loop().call_later(
                max(0, control.deadline - time.monotonic()),
                control.cancel,
                "Request timed out.",
            )
        if req.callback_url:
            task = asyncio.create_task(_notify(self, control, req.callback_url))
            self.callbacks.add(task)
            task.add_done_callback(self.callbacks.discard)
        sync = asyncio.create_task(self._sync(control))
        try:
            await self.store.record_scheduler_progress(job_id, 1)
            with ExitStack() as stack:
                transfers = Transfers(config, control.check)
                stack.callback(transfers.close)
                control.check()
                if remote:
                    directory = stack.enter_context(
                        tempfile.TemporaryDirectory(
                            prefix=".faceswap-input-", dir=self.output_root
                        )
                    )
                    pair = await control.join_work(
                        asyncio.to_thread(
                            self._stage, transfers, Path(directory), inputs, remote
                        )
                    )
                control.check()
                await control.join_work(
                    asyncio.to_thread(validate_source, pair, control.check)
                )
                control.check()
                failure = "Video generation failed"
                result = self.output_root / job_id / pair.result_name
                await self._handoff(control, "model")
                fields = await self.generate(job_id, pair, control)
                await self._handoff(control, "delivery")
                control.check()
                path = str(result)
                url = None
                if config:
                    failure = "Video upload failed"
                    key = result_key(
                        config, req.output_object_key, job_id, result.suffix
                    )
                    bucket = req.output_bucket or config.bucket_name
                    url = await control.join_work(
                        asyncio.to_thread(transfers.upload, result, bucket, key)
                    )
                    control.check()
                    fields.update(object_key=key, output_bucket=bucket)
                    path = None
                    try:
                        result.unlink()
                    except OSError:
                        logger.warning("Could not clean up uploaded result %s", job_id)
            update = {
                **fields,
                "status": "completed",
                "progress": 100,
                "completed_at": int(time.time()),
                "url": url,
                "urls": [url],
                "file_path": path,
                "file_paths": [path],
                "num_outputs": 1,
            }
        except (Exception, SystemExit, asyncio.CancelledError) as exc:  # noqa: BLE001 - every admitted job needs a terminal state
            if isinstance(exc, MediaError):
                failure = str(exc)
            if (
                isinstance(exc, InterruptedError)
                and control.deadline
                and time.monotonic() >= control.deadline
            ):
                failure = "Request timed out."
            if control.reason or isinstance(exc, asyncio.CancelledError):
                failure = control.reason or "Request cancelled."
            logger.error(
                "FaceSwap job %s failed (%s, %s)", job_id, failure, type(exc).__name__
            )
            if failure == "Video upload failed":
                # Keep the only copy available for upload recovery.
                result = None
            update = {"status": "failed", "error": {"message": failure}}
        finally:
            if timer:
                timer.cancel()
            # Cancellation during persistence must not orphan a process lock.
            await control.join_work(self._finish(control, update, sync, result))

    async def _finish(self, control, update, sync, result):
        job_id = control.job_id
        try:
            update.setdefault("completed_at", int(time.time()))
            job = await self.lookup(job_id)
            try:
                settled = await asyncio.to_thread(
                    self.queue.finish,
                    {**job, **update},
                    previous=job,
                    deadline=control.deadline,
                )
            except sqlite3.Error:
                logger.exception("Could not save FaceSwap task %s", job_id)
                settled = {
                    "status": "failed",
                    "error": {"message": "Task persistence failed"},
                }
            if (
                settled["status"] == "failed"
                and result
                and not result.parent.is_symlink()
            ):
                try:
                    result.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not discard result for %s", job_id)
            await self.store.update_fields(job_id, settled)
            if self.history.maxlen:
                expired = (
                    self.history[0]
                    if len(self.history) == self.history.maxlen
                    else None
                )
                self.history.append(job_id)
                if expired:
                    await self.store.pop(expired)
        finally:
            control.elapsed = time.monotonic() - control.started
            control.done.set()
            try:
                await sync
            finally:
                self.controls.pop(job_id, None)
                self.slots[control.stage].release()
