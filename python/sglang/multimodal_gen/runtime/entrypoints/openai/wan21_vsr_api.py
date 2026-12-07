# SPDX-License-Identifier: Apache-2.0
"""Wan2.1 schema and lifecycle on the shared video job API."""

import asyncio
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit
from types import SimpleNamespace
from contextlib import suppress

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sglang.multimodal_gen.configs.sample.sampling_params import generate_request_id
from sglang.multimodal_gen.configs.sample.wan21_vsr import Wan21VSRSamplingParams
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    VideoRepairMinioConfig,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.storage import (
    RequestCloudStorage,
    cloud_storage,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.stores import VIDEO_STORE
from sglang.multimodal_gen.runtime.entrypoints.openai.video_api import (
    _clear_video_cancel_marker,
    _create_registered_video_task,
    _dispatch_job_async,
    _normalize_video_repair_payload,
    _video_cancel_path,
    _post_video_callback,
    _build_video_callback_payload,
)
from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
from sglang.multimodal_gen.runtime.request_timeout import (
    check_request_timeout,
    request_timeout_deadline,
)
from sglang.multimodal_gen.runtime.videoedit.progress import (
    read_videoedit_progress,
    write_videoedit_progress,
)
from sglang.multimodal_gen.runtime.wan21_vsr.output_format import (
    VIDEO_SUFFIXES,
    metadata_path,
    output_suffix,
)


_ADMISSION = asyncio.Semaphore(1)
_BUSINESS = (
    "target_size",
    "scale",
    "max_frames",
    "seed",
    "color_fix",
    "color_fix_max_gain",
    "crf",
    "x264_preset",
    "video_bitrate",
    "preserve_audio",
    "output_format",
)


class Wan21VideoRestorationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,128}$")
    video_input_path: str | None = None
    video_url: str | None = None
    callback_url: str | None = None
    minio_config: VideoRepairMinioConfig | None = None
    output_object_key: str | None = None
    output_bucket: str | None = None
    timeout: int = -1
    target_size: str | None = None
    scale: float | None = None
    max_frames: int | None = None
    seed: int = 42
    color_fix: str = "mean_std"
    color_fix_max_gain: float = 1.5
    crf: float = 12
    x264_preset: str = "slow"
    video_bitrate: str | None = None
    preserve_audio: bool = True
    output_format: str = "source"

    @model_validator(mode="before")
    @classmethod
    def aliases(cls, value):
        value = _normalize_video_repair_payload(value)
        if "target_resolution" in value:
            if (
                "target_size" in value
                and value["target_resolution"] != value["target_size"]
            ):
                raise ValueError("Conflicting target_resolution and target_size")
            value["target_size"] = value.pop("target_resolution")
        return value

    @model_validator(mode="after")
    def validate_request(self):
        if self.timeout == 0 or self.timeout < -1:
            raise ValueError("timeout must be positive or -1")
        if bool(self.video_input_path) == bool(self.video_url):
            raise ValueError("Provide exactly one of video_input_path or videoUrl")
        if (
            self.video_url
            and not self.minio_config
            and not self.video_url.startswith(("http://", "https://"))
        ):
            raise ValueError("videoUrl must use http(s), or supply minioConfig")
        if self.callback_url and not self.callback_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError("callbackUrl must use http or https")
        if (self.output_object_key or self.output_bucket) and not self.minio_config:
            raise ValueError("Output storage options require minioConfig")
        Wan21VSRSamplingParams(
            video_input_path=self.video_input_path or "download",
            **{k: getattr(self, k) for k in _BUSINESS},
        ).validate_vsr()
        return self


async def _download(url, target, check):
    async with httpx.AsyncClient(follow_redirects=True, timeout=60) as client:
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            with target.open("wb") as f:
                async for chunk in response.aiter_bytes():
                    check()
                    f.write(chunk)


async def _await_download(coro, check):
    task = asyncio.create_task(coro)
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.2)
            check()
        return await task
    except BaseException:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        raise


class _ProgressStorage:
    def __init__(self, storage, check, progress_path, job_id, metadata_path):
        self.storage, self.check, self.progress_path = storage, check, progress_path
        self.job_id, self.metadata_path = job_id, metadata_path

    async def upload_and_cleanup(self, *args, **kwargs):
        self.check()
        # Attach the output summary before shared dispatch publishes completion.
        metadata = json.loads(self.metadata_path.read_text())
        h, w = metadata["output_size"]
        await VIDEO_STORE.update_fields(
            self.job_id,
            {
                "restoration": metadata,
                "size": f"{w}x{h}",
                "seconds": str(metadata["frames_written"] / metadata["fps"]),
            },
        )
        progress = read_videoedit_progress(self.progress_path)
        progress.update(stage="upload", progress=99)
        write_videoedit_progress(self.progress_path, progress)
        result = await self.storage.upload_and_cleanup(*args, **kwargs)
        self.check()
        return result


async def _run(
    job_id, req, server_args, output_path, cancel_path, deadline, progress_path
):
    temp_dir = None

    def check():
        check_request_timeout(
            SimpleNamespace(
                request_cancel_path=cancel_path, request_timeout_deadline=deadline
            )
        )

    try:
        check()
        storage = RequestCloudStorage(req.minio_config) if req.minio_config else None
        input_path = req.video_input_path
        if req.video_url:
            await VIDEO_STORE.update_fields(
                job_id, {"status": "running", "progress": 0}
            )
            temp_dir = tempfile.mkdtemp(prefix="wan21_vsr_")
            suffix = Path(unquote(urlsplit(req.video_url).path)).suffix.lower()
            target = Path(temp_dir, "input").with_suffix(
                suffix if suffix in VIDEO_SUFFIXES else ".download"
            )
            if storage:
                input_path = await storage.download_source(
                    req.video_url, str(target), default_ext=".mp4"
                )
            else:
                await _await_download(_download(req.video_url, target, check), check)
                input_path = str(target)
        check()
        if not input_path or not Path(input_path).is_file():
            raise ValueError("Input video does not exist")

        def digest_file():
            h = hashlib.sha256()
            with open(input_path, "rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    check()
                    h.update(block)
            return h.hexdigest()

        suffix = await asyncio.to_thread(output_suffix, input_path, req.output_format)
        output_path = output_path.with_suffix(suffix)
        digest = await asyncio.to_thread(digest_file)
        params = Wan21VSRSamplingParams.from_user_kwargs(
            server_args,
            request_id=job_id,
            video_input_path=str(Path(input_path).resolve()),
            output_path=str(output_path.parent),
            output_file_name=output_path.name,
            request_cancel_path=cancel_path,
            request_timeout_deadline=deadline,
            progress_path=progress_path,
            **{k: getattr(req, k) for k in _BUSINESS},
        )
        batch = prepare_request(server_args=server_args, sampling_params=params)
        await VIDEO_STORE.update_fields(
            job_id, {"status": "running", "progress": 1, "input_sha256": digest}
        )
        upload_storage = _ProgressStorage(
            storage or cloud_storage,
            check,
            progress_path,
            job_id,
            metadata_path(output_path),
        )
        await _dispatch_job_async(
            job_id,
            batch,
            request_storage=upload_storage,
            output_object_key=req.output_object_key,
            output_bucket=req.output_bucket,
        )
    except Exception as error:
        await VIDEO_STORE.update_fields(
            job_id,
            {
                "status": "failed",
                "error": {"message": str(error)},
                "reason": str(error),
            },
        )
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
        _ADMISSION.release()
        if req.callback_url:
            job = await VIDEO_STORE.get(job_id)
            payload = _build_video_callback_payload(job_id, job)
            asyncio.create_task(_post_video_callback(job_id, req.callback_url, payload))


async def create_wan21_restoration(request, server_args):
    try:
        req = Wan21VideoRestorationRequest.model_validate(await request.json())
    except (ValueError, TypeError) as error:
        return {"code": 1, "message": str(error)}
    if _ADMISSION.locked():
        return {"code": 2, "message": "A task is running."}
    await _ADMISSION.acquire()
    handed_off = False
    try:
        job_id = req.task_id or generate_request_id()
        if await VIDEO_STORE.get(job_id):
            return {"code": 1, "message": "taskId already exists", "id": job_id}
        root = Path(server_args.output_path or "outputs").resolve() / "wan21-vsr"
        root.mkdir(parents=True, exist_ok=True)
        output = root / job_id
        if any(output.with_suffix(ext).exists() for ext in VIDEO_SUFFIXES):
            return {
                "code": 1,
                "message": "Output for this taskId already exists",
                "id": job_id,
            }
        cancel = _video_cancel_path(job_id)
        _clear_video_cancel_marker(cancel)
        progress = str(root / f"{job_id}.progress.json")
        Path(progress).unlink(missing_ok=True)
        cfg = server_args.pipeline_config
        await VIDEO_STORE.upsert(
            job_id,
            dict(
                id=job_id,
                object="video",
                model="wan21-vsr-14b",
                status="queued",
                progress=0,
                created_at=int(time.time()),
                size="",
                seconds="",
                request_cancel_path=cancel,
                progress_path=progress,
                file_path=None,
                restoration=dict(
                    decode_mode=cfg.vae_stream_tiling,
                    tile=cfg.vae_tile,
                    overlap=cfg.vae_tile_overlap,
                ),
            ),
        )
        await _create_registered_video_task(
            job_id,
            _run,
            job_id,
            req,
            server_args,
            output,
            cancel,
            request_timeout_deadline(req.timeout),
            progress,
        )
        handed_off = True
        return {"code": 0, "message": "Task submitted", "id": job_id}
    except Exception as error:
        return {"code": 1, "message": str(error)}
    finally:
        if not handed_off:
            _ADMISSION.release()
