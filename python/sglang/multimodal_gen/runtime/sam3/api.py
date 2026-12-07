"""SAM image and video mask endpoints."""

import asyncio
import base64
import json
import logging
import os
import shutil
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from uuid import uuid4

import httpx
from fastapi import APIRouter, HTTPException, Response
from pydantic import ValidationError

from .inputs import ImageRequest, LegacyImage, LegacyVideo, StorageConfig, VideoRequest
from .task_store import DuplicateTask, Sam3TaskStore, VideoBusy, public_state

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


def legacy_box(bboxs):
    # SAM2 clients sometimes wrap the single XYXY box in a list.
    if len(bboxs) == 1 and isinstance(bboxs[0], (list, tuple)):
        bboxs = bboxs[0]
    if len(bboxs) != 4 or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        for value in bboxs
    ):
        raise ValueError("Invalid XYXY box")
    return list(bboxs)


def legacy_image_prompt(body):
    if body["kind"] != "imageMask":
        raise ValueError(f"Unsupported kind: {body['kind']}")
    if body["maskType"] == "bbox":
        obj = {"id": 1, "box": legacy_box(body["bboxs"])}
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
    except Exception as error:
        # A malformed request-scoped URL can also raise an encoding error.
        logger.warning(
            "SAM3 callback delivery failed for task %s (%s)",
            state["taskId"],
            type(error).__name__,
        )
        return type(error).__name__


async def execute(body, media, out, submit, legacy):
    inputs = out / "inputs"
    out.mkdir(mode=0o700)
    (out / "worker.lock").touch()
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
                "worker_lock": True,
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


def execution_error(error):
    # Upstream exceptions may include the whole request, credential values or URLs.
    if isinstance(error, FileNotFoundError):
        return "Input file not found"
    if isinstance(error, ValidationError):
        return "Invalid storage configuration"
    # Worker failures arrive wrapped in a scheduler message. Report common
    # actionable validation reasons without copying any untrusted exception text.
    for reason in (
        "Invalid encoded image",
        "Coordinates outside the original frame",
        "Invalid XYXY box",
        "Seed RLE dimensions differ from video dimensions",
        "No keyframe in the selected scenes",
        "Expected non-overlapping [start,end) scene intervals inside the video",
    ):
        if str(error).endswith(reason):
            return reason
    if isinstance(error, ValueError):
        return "Invalid SAM3 input or storage configuration"
    return f"SAM3 execution failed ({type(error).__name__})"


def create_router(submit=dispatch, root=None, db_path=None):
    tasks = set()
    root = Path(root or os.getenv("SGLANG_SAM3_OUTPUT_DIR", "outputs/sam3")).resolve()
    store = Sam3TaskStore(
        db_path or os.getenv("SGLANG_SAM3_DB_PATH") or root / ".state/tasks.sqlite3"
    )

    @asynccontextmanager
    async def router_lifespan(app):
        nonlocal client
        root.mkdir(parents=True, exist_ok=True)
        with store.owner(root):
            async with httpx.AsyncClient(timeout=10) as client:
                try:
                    yield
                finally:
                    while tasks:
                        await asyncio.gather(*tasks, return_exceptions=True)

    client = None
    router = APIRouter(lifespan=router_lifespan)

    def background(coro):
        task = asyncio.create_task(coro)
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return task

    @router.get("/healthz")
    async def health():
        return "OK"

    async def run_image(body, out, legacy):
        await asyncio.to_thread(store.admit, out, "image", body, legacy)
        try:
            result = await execute(body, "image", out, submit, legacy)
        except Exception as error:
            reason = execution_error(error)
            shutil.rmtree(out, ignore_errors=True)
            failure = {"code": 1, "size": [0, 0], "object_count": 0} if legacy else None
            await asyncio.to_thread(store.finish, out.name, failure, reason)
            if legacy:
                return {"code": 1, "msg": reason, "size": [0, 0], "counts": ""}
            raise HTTPException(
                400, reason, headers={"X-Request-Id": out.name}
            ) from error

        summary = {
            "code": result.get("code", 0),
            "size": result["size"],
            "object_count": 1 if legacy else len(result["objects"]),
            "artifacts": result.get("artifacts", {}),
        }
        failure = None
        if summary["code"] != 0:
            failure = "Image segmentation failed"
            summary["object_count"] = 0
        await asyncio.to_thread(store.finish, out.name, summary, failure)
        (out / "worker.lock").unlink(missing_ok=True)
        if not any(out.iterdir()):
            out.rmdir()
        return result

    @router.post("/imageMask")
    async def image_mask(raw: dict, response: Response):
        legacy = "mode" not in raw
        body = parse(raw, LegacyImage, ImageRequest)
        out = root / uuid4().hex
        response.headers["X-Request-Id"] = out.name
        return await asyncio.shield(background(run_image(body, out, legacy)))

    def signal_cancel(out):
        try:
            (out / "cancel").touch()
        except OSError:
            # Admission can precede mkdir. The reporter retries while cancelling.
            logger.debug("SAM3 cancel marker pending for %s", out.name)

    async def report_progress(url, out, legacy):
        last = None
        while True:
            try:
                progress = int((out / "progress").read_text())
            except FileNotFoundError:
                progress = 0
            row = await asyncio.to_thread(store.progress, out.name, progress)
            state = public_state(row)
            if state["status"] == "cancelling":
                signal_cancel(out)
            if last != (state["status"], state["progress"]):
                await callback(client, url, state, legacy)
                last = state["status"], state["progress"]
            await asyncio.sleep(1)

    async def run_video(body, out, legacy, url):
        # The video slot serializes callbacks. Start each run with a fresh cookie jar.
        client.cookies.clear()
        result = reason = None
        reporter = asyncio.create_task(report_progress(url, out, legacy))
        try:
            if legacy and body["kind"] != "videoMask":
                result = {"artifacts": {"masks": "", "bboxs": ""}}
            else:
                result = await execute(body, "video", out, submit, legacy)
        except Exception as error:
            reason = execution_error(error)
            logger.warning(
                "SAM3 video run %s failed (%s)", out.name, type(error).__name__
            )
        finally:
            reporter.cancel()
            await asyncio.gather(reporter, return_exceptions=True)

        row = await asyncio.to_thread(store.finish, out.name, result, reason)
        state = public_state(row)
        try:
            if url:
                if legacy and state["status"] == "succeeded":
                    await callback(
                        client,
                        url,
                        {**state, "status": "running", "progress": 99},
                        legacy,
                    )
                await asyncio.to_thread(store.sending, out.name)
                error = await callback(client, url, state, legacy)
                await asyncio.to_thread(store.delivered, out.name, error)
        finally:
            if state["status"] != "succeeded":
                shutil.rmtree(out, ignore_errors=True)
            elif out.exists():
                (out / "worker.lock").unlink(missing_ok=True)
                (out / "progress").unlink(missing_ok=True)
                if not any(out.iterdir()):
                    out.rmdir()

    async def admit_video(body, legacy):
        url = body.get("callbackUrl")
        if not url and legacy:
            template = os.getenv(
                "SGLANG_SAM3_CALLBACK_TEMPLATE",
                "http://flowcut.mediacloud.imgo.tv/tasks/{taskId}/callback",
            )
            url = template.replace("{taskId}", quote(body["taskId"], safe=""))
        out = root / uuid4().hex
        try:
            await asyncio.to_thread(store.admit, out, "video", body, legacy, bool(url))
        except VideoBusy:
            return {"code": 2, "msg": "A task is running."}
        except DuplicateTask as error:
            raise HTTPException(409, "Duplicate taskId") from error
        background(run_video(body, out, legacy, url))
        return {"code": 0, "msg": ""}

    @router.post("/videoMask")
    async def video_mask(raw: dict):
        body = parse(raw, LegacyVideo, VideoRequest)
        return await asyncio.shield(background(admit_video(body, "mode" not in raw)))

    async def lookup(task_id, *, cancel=False):
        try:
            return await asyncio.to_thread(store.latest, task_id, cancel=cancel)
        except KeyError as error:
            raise HTTPException(404, "Unknown taskId") from error

    @router.get("/videoMask/{taskId}")
    async def status(taskId: str):
        return public_state(await lookup(taskId))

    @router.delete("/videoMask/{taskId}")
    async def cancel(taskId: str):
        row = await lookup(taskId, cancel=True)
        if row["status"] == "cancelling":
            signal_cancel(Path(row["work_dir"]))
        return public_state(row)

    return router
