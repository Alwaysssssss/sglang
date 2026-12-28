# SPDX-License-Identifier: Apache-2.0
"""Isolate object credentials and callback URLs from the GPU processes."""

import json
import os
import re
import shutil
import time
from datetime import timedelta
from pathlib import Path

import requests

from .protocol import GenerateRequest


def callback_url(req):
    if req.callbackUrl:
        return req.callbackUrl
    host = "flowcut.test" if os.getenv("ENVIRONMENT") == "dev" else "flowcut"
    return f"http://{host}.mediacloud.imgo.tv/tasks/{req.taskId}/callback"


def model_inputs(req, video, mask, bbox, prompts):
    inputs = req.model_dump(exclude={"minioConfig", "callbackUrl"})
    inputs.update(
        videoUrl=str(video),
        masks=str(mask),
        bboxs=str(bbox),
        prompts=prompts,
        videoName=video.name,
        videoObjectKey=req.videoUrl,
        final_video_save_path=str(video.with_name("inferred" + video.suffix)),
    )
    return inputs


class Archive:
    """Server-side replay only. Match original object keys without contacting storage."""

    def __init__(self, cfg, req: GenerateRequest):
        for folder in sorted(Path(cfg.archive_root).glob("[0-9][0-9]_*")):
            saved = json.loads((folder / "request.json").read_text())
            if all(
                saved[key] == getattr(req, key)
                for key in ("taskId", "videoUrl", "masks", "bboxs")
            ):
                self.folder = folder
                self.req = req
                return
        raise ValueError("No matching archived erase request")

    def prepare(self, directory):
        (source,) = (self.folder / "input").glob("input.*")
        video = directory / source.name
        shutil.copyfile(source, video)
        prompts = self.req.prompts
        if not prompts:
            text = (self.folder / "prompt.txt").read_text()
            captions = {
                int(i): s.strip()
                for i, s in re.findall(
                    r"\[scene (\d+)\]\s*(.*?)(?=\[scene |\Z)", text, re.DOTALL
                )
            }
            prompts = [captions[i] for i, _ in self.req.scenes]
        return model_inputs(
            self.req,
            video,
            self.folder / "mask/mask.json",
            self.folder / "mask/bbox.csv",
            prompts,
        )

    def save(self, args, start, result=None, error=None):
        """Publish run.json last so the replay client never sees a partial file."""
        directory = Path(args.output_path) / self.folder.name
        directory.mkdir(exist_ok=True)
        info = {"status": "failed", "reason": error}
        if result is not None:
            dest = directory / result.name
            tmp = dest.with_suffix(".part")
            shutil.copyfile(result, tmp)
            tmp.replace(dest)
            cfg = args.pipeline_config
            info = {
                "case": self.folder.name,
                "model": cfg.model_version,
                "engine": "sglang-erase",
                "quant_attention": os.getenv("QUANT_ATTN_PROCESSOR", "true").lower()
                == "true",
                "status": "succeeded",
                "steps": cfg.steps,
                "host_gpus": os.getenv("HOST_GPUS"),
                "service_seed": cfg.service_seed,
                "pin_memory": os.getenv("PIN_MEMORY", "true"),
                "request_seed": self.req.seed,
                "world_size": cfg.world_size,
                "seconds": round(time.monotonic() - start, 3),
            }
        path = directory / "run.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, indent=2) + "\n")
        if os.geteuid() == 0:
            parent = directory.parent.stat()
            for item in (tmp, directory, dest if result is not None else None):
                if item is not None:
                    os.chown(item, parent.st_uid, parent.st_gid, follow_symlinks=False)
        tmp.replace(path)


class Storage:
    def __init__(self, cfg, req: GenerateRequest):
        from minio import Minio

        self.req = req
        params = req.minioConfig
        if params is None:
            path = Path(cfg.config_dir) / (
                "cos.json" if req.storage == "cos" else "mos.json"
            )
            config = json.loads(path.read_text())
            params = config.get(req.storage) or config["mos"]
        self.client = Minio(
            params["endpoint"],
            access_key=params["access_key"],
            secret_key=params["secret_key"],
            region=params.get("region"),
            secure=params.get("secure", False),
        )
        self.bucket = params["bucket_name"]
        self.urls = [
            self.client.presigned_get_object(
                self.bucket, key, expires=timedelta(days=7)
            )
            for key in (req.videoUrl, req.masks, req.bboxs)
        ]

    def _download(self, url, dest):
        for attempt in range(3):
            now = time.monotonic()
            deadline = now + (self.req.downloadTimeout or 100)
            if self.req.timeout:
                deadline = min(deadline, self.started + self.req.timeout)
            if deadline <= now:
                raise TimeoutError("Erase request timed out while downloading inputs")
            try:
                with requests.get(url, stream=True, timeout=deadline - now) as resp:
                    resp.raise_for_status()
                    with dest.open("wb") as file:
                        for chunk in resp.iter_content(1024 * 1024):
                            if time.monotonic() >= deadline:
                                raise TimeoutError()
                            file.write(chunk)
                if not dest.stat().st_size:
                    raise OSError("Empty download")
                return
            except OSError:
                if attempt == 2:
                    # Do not include presigned query parameters in errors.
                    raise RuntimeError(f"Failed to download {dest.name}") from None

    def prepare(self, directory):
        self.started = time.monotonic()
        video = directory / ("input" + Path(self.req.videoUrl).suffix)
        mask = directory / "mask.json"
        bbox = directory / "bbox.csv"
        for url, dest in zip(self.urls, (video, mask, bbox)):
            self._download(url, dest)
        return model_inputs(self.req, video, mask, bbox, self.req.prompts)

    def deliver(self, path):
        stem, ext = os.path.splitext(self.req.videoUrl)
        key = f"{stem}_result_{int(time.time() * 1000)}{ext}"
        self.client.fput_object(self.bucket, key, str(path))
        return key
