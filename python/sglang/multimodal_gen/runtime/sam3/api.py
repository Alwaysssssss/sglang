"""SAM image and video mask endpoints."""

import asyncio
import base64
import json
import logging
import os
import shutil
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from tempfile import mkdtemp
from urllib.parse import quote
from uuid import uuid4

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import ValidationError

from .inputs import ImageRequest, LegacyImage, LegacyVideo, StorageConfig, VideoRequest

logger = logging.getLogger(__name__)


async def dispatch(job):
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    from sglang.multimodal_gen.runtime.scheduler_client import async_scheduler_client

    params = SamplingParams(request_id=uuid4().hex, prompt="", save_output=False)
    req = Req(sampling_params=params, extra={"segmentation": job}, suppress_logs=True)
    response = await async_scheduler_client.forward(req)
    if response.error:
        raise RuntimeError(response.error)
    return response.output


def parse(raw, legacy, extended):
    cls = extended if "mode" in raw else legacy
    try:
        return cls.model_validate(raw).model_dump(exclude_none=True)
    except ValidationError as error:
        # The input may contain media or request-scoped storage credentials.
        raise HTTPException(
            422, detail=error.errors(include_input=False, include_context=False)
        ) from error


def legacy_image_prompt(body):
    if body["kind"] != "imageMask":
        raise ValueError(f"Unsupported kind: {body['kind']}")
    if body["maskType"] == "bbox":
        obj = {"id": 1, "box": body["bboxs"]}
    else:
        pos, neg = body["pos_points"], body["neg_points"]
        obj = {
            "id": 1,
            "points": pos + neg,
            "point_labels": [1] * len(pos) + [0] * len(neg),
        }
    return {"mode": "instance", "objects": [obj]}


def legacy_video_prompt(body):
    return {
        "mode": "instance",
        "scenes": body["scenes"],
        "objects": [
            {
                "id": 0,
                "frame": item["frame"],
                "mask": {"size": item["size"], "counts": item["counts"]},
            }
            for item in body["input"]
        ],
    }


def storage_client(body):
    import boto3
    from botocore.config import Config

    config = body.get("minioConfig")
    if config is None:
        folder = Path(os.getenv("SGLANG_SAM3_STORAGE_CONFIG_DIR", "config"))
        name = "cos" if body.get("storage") == "cos" else "mos"
        config = json.loads((folder / f"{name}.json").read_text())["mos"]
    settings = StorageConfig(**config)
    endpoint = settings.endpoint.strip().rstrip("/")
    if not endpoint:
        raise ValueError("S3 endpoint must not be empty")
    if not endpoint.startswith(("http://", "https://")):
        endpoint = ("https://" if settings.secure else "http://") + endpoint
    timeout = body.get("downloadTimeout", 60)
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=settings.region or "us-east-1",
        aws_access_key_id=settings.access_key,
        aws_secret_access_key=settings.secret_key,
        config=Config(connect_timeout=timeout, read_timeout=timeout),
    )
    return client, settings.bucket_name


async def callback(client, url, state, legacy):
    if not url:
        return
    status = state["status"]
    if legacy:
        status = {"cancelling": "running", "cancelled": "failed"}.get(status, status)
    output = ""
    if status in ("succeeded", "failed", "cancelled"):
        output = json.dumps(state.get("artifacts", {"masks": "", "bboxs": ""}))
    payload = {
        "status": status,
        "progress": state["progress"],
        "reason": state.get("reason", ""),
        "output": output,
    }
    try:
        response = await client.post(url, json=payload)
        response.raise_for_status()
    except httpx.HTTPError as error:
        logger.warning(
            "SAM3 callback delivery failed for task %s (%s)",
            state["taskId"],
            type(error).__name__,
        )


async def execute(body, media, out, submit, legacy):
    inputs = out / "inputs"
    inputs.mkdir()
    remote = body.get(f"{media}Url")
    store = None
    if (
        remote
        or "minioConfig" in body
        or any(o.get("maskUrl") for o in body.get("objects", []))
    ):
        store, bucket = storage_client(body)
    try:
        if remote:
            # videoUrl/imageUrl denotes a bucket key, even if a local file has that name.
            key = remote
            path = inputs / ("media" + PurePosixPath(key).suffix)
            # Keep the original key, including its prefix. The transfer timeout is
            # applied by the SDK to the network operations, including retries.
            await asyncio.to_thread(store.download_file, bucket, key, str(path))
        elif "imageBase64" in body:
            path = inputs / "image"
            await asyncio.to_thread(
                path.write_bytes, base64.b64decode(body["imageBase64"])
            )
        else:
            path = Path(body[f"{media}Path"]).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
        if legacy:
            params = (
                legacy_image_prompt(body)
                if media == "image"
                else legacy_video_prompt(body)
            )
        else:
            params = {
                k: body[k]
                for k in (
                    "mode",
                    "objects",
                    "prompt",
                    "threshold",
                    "multimask",
                    "scenes",
                    "outputs",
                )
                if k in body
            }
        for index, obj in enumerate(params.get("objects", [])):
            if key := obj.pop("maskUrl", None):
                local = inputs / f"mask_{index}.png"
                await asyncio.to_thread(store.download_file, bucket, key, str(local))
                obj["mask_path"] = str(local)
        if (out / "cancel").exists():
            raise InterruptedError("Task cancelled")
        result = await submit(
            {
                "media": media,
                "legacy": legacy,
                "body": params,
                "source": str(path),
                "out": str(out),
            }
        )
        if (out / "cancel").exists():
            raise InterruptedError("Task cancelled")
        if store:
            targets = {}
            for name, filename in result.get("artifacts", {}).items():
                artifact = Path(filename)
                if legacy and media == "video":
                    stem = str(PurePosixPath(remote).with_suffix(""))
                    key = stem + {"masks": "_mask.json", "bboxs": "_bbox.csv"}[name]
                else:
                    key = f"sam3/{out.name}/{artifact.name}"
                targets[name] = key
                if (out / "cancel").exists():
                    raise InterruptedError("Task cancelled")
                destination = key.strip().lstrip("/")
                if not destination or ".." in destination.split("/"):
                    raise ValueError("Invalid destination object key")
                content_type = {".png": "image/png", ".mp4": "video/mp4"}.get(
                    artifact.suffix.lower(), "application/octet-stream"
                )
                await asyncio.to_thread(
                    store.upload_file,
                    str(artifact),
                    bucket,
                    destination,
                    ExtraArgs={"ContentType": content_type},
                )
            if "artifacts" in result:
                result["artifacts"] = targets
            for artifact in out.iterdir():
                if artifact.is_file() and artifact.name not in ("cancel", "progress"):
                    artifact.unlink()
        return result
    finally:
        if store is not None:
            store.close()
        shutil.rmtree(inputs, ignore_errors=True)


def create_router(submit=dispatch, root=None):
    tasks = set()

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await asyncio.gather(*tasks, return_exceptions=True)

    router = APIRouter(lifespan=lifespan)
    root = Path(root or os.getenv("SGLANG_SAM3_OUTPUT_DIR", "outputs/sam3")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    jobs = {}
    active = None

    @router.get("/healthz")
    async def health():
        return "OK"

    @router.post("/imageMask")
    async def image_mask(raw: dict):
        legacy = "mode" not in raw
        body = parse(raw, LegacyImage, ImageRequest)
        out = Path(mkdtemp(dir=root))
        try:
            result = await execute(body, "image", out, submit, legacy)
            if not any(out.iterdir()):
                out.rmdir()
            return result
        except Exception as error:
            shutil.rmtree(out, ignore_errors=True)
            if legacy:
                return {"code": 1, "msg": str(error), "size": [0, 0], "counts": ""}
            raise HTTPException(400, str(error)) from error

    async def report_progress(client, url, job, legacy):
        last = -1
        while True:
            try:
                progress = int((job["out"] / "progress").read_text())
            except FileNotFoundError:
                progress = 0
            job["state"]["progress"] = progress
            if last != progress:
                await callback(client, url, job["state"], legacy)
                last = progress
            await asyncio.sleep(1)

    async def run_video(body, job, legacy):
        nonlocal active
        out, state = job["out"], job["state"]
        url = body.get("callbackUrl")
        if not url and legacy:
            template = os.getenv(
                "SGLANG_SAM3_CALLBACK_TEMPLATE",
                "http://flowcut.mediacloud.imgo.tv/tasks/{taskId}/callback",
            )
            url = template.replace("{taskId}", quote(body["taskId"], safe=""))
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                reporter = asyncio.create_task(
                    report_progress(client, url, job, legacy)
                )
                try:
                    if legacy and body["kind"] != "videoMask":
                        result = {"artifacts": {"masks": "", "bboxs": ""}}
                    else:
                        result = await execute(body, "video", out, submit, legacy)
                    if (out / "cancel").exists():
                        raise InterruptedError("Task cancelled")
                    state.update(status="succeeded", progress=100, **result)
                except Exception as error:
                    logger.exception("SAM3 video task %s failed", state["taskId"])
                    cancelled = (out / "cancel").exists()
                    state.update(
                        status="cancelled" if cancelled else "failed",
                        progress=100,
                        reason="Task cancelled" if cancelled else str(error),
                    )
                finally:
                    reporter.cancel()
                    await asyncio.gather(reporter, return_exceptions=True)
                if legacy and state["status"] == "succeeded":
                    await callback(
                        client,
                        url,
                        {**state, "status": "running", "progress": 99},
                        legacy,
                    )
                await callback(client, url, state, legacy)
        finally:
            active = None
            if state["status"] != "succeeded":
                shutil.rmtree(out, ignore_errors=True)
            else:
                (out / "progress").unlink(missing_ok=True)
                if not any(out.iterdir()):
                    out.rmdir()

    @router.post("/videoMask")
    async def video_mask(raw: dict):
        nonlocal active
        legacy = "mode" not in raw
        body = parse(raw, LegacyVideo, VideoRequest)
        task_id = body["taskId"]
        if active is not None:
            return {"code": 2, "msg": "A task is running."}
        if not legacy and task_id in jobs:
            raise HTTPException(409, "Duplicate taskId")
        out = Path(mkdtemp(dir=root))
        job = {
            "out": out,
            "state": {"taskId": task_id, "status": "running", "progress": 0},
        }
        jobs[task_id] = job
        active = task_id
        task = asyncio.create_task(run_video(body, job, legacy))
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return {"code": 0, "msg": ""}

    def lookup(task_id):
        if task_id not in jobs:
            raise HTTPException(404, "Unknown taskId")
        return jobs[task_id]

    @router.get("/videoMask/{taskId}")
    async def status(taskId: str):
        return lookup(taskId)["state"]

    @router.delete("/videoMask/{taskId}")
    async def cancel(taskId: str):
        job = lookup(taskId)
        if job["state"]["status"] == "running":
            (job["out"] / "cancel").touch()
            job["state"]["status"] = "cancelling"
        return job["state"]

    return router
