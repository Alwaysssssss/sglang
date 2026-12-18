# SPDX-License-Identifier: Apache-2.0
"""FaceSwap jobs on the SGLang scheduler."""

import asyncio
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from sglang.multimodal_gen.configs.pipeline_configs.faceswap import (
    FaceSwapPipelineConfig,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.stores import VIDEO_STORE
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
    add_common_data_to_response,
    build_sampling_params,
    process_generation_batch,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.video_api import (
    _cleanup_video_request,
    _start_video_job,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.video_cancel import (
    CancelDeliveryError,
    publish_cancel,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.video_progress import (
    VIDEO_PROGRESS,
)
from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
from sglang.multimodal_gen.runtime.faceswap.service import Jobs

router = APIRouter(tags=["faceswap"])
logger = logging.getLogger(__name__)


async def require_faceswap_submission(request: Request):
    if request.method == "POST":
        raise HTTPException(400, "Submit FaceSwap jobs at /v1/videos/faceswaps")


class SchedulerJobs(Jobs):
    def __init__(self, args):
        super().__init__(
            args.pipeline_config.data_root,
            args.output_path,
            VIDEO_STORE,
            port=args.port,
            execution=args.pipeline_config.execution,
            reference=args.pipeline_config.reference,
            model=getattr(args, "served_model_name", None) or "faceswap",
        )
        self.args = args

    def start(self, job_id, coroutine):
        return _start_video_job(job_id, coroutine)

    async def generate(self, job_id, pair, control):
        from sglang.multimodal_gen.runtime.scheduler_client import (
            async_scheduler_client,
        )

        inputs = pair.inputs(self.data_root, self.output_root)
        sampling = build_sampling_params(
            job_id,
            prompt="",
            video_input_path=inputs.pop("video"),
            head_image_path=inputs.pop("head_image"),
            swap_num_frames=inputs.pop("num_frames"),
            **inputs,
            output_path=str(self.output_root),
            output_file_name=pair.result_name,
            save_output=True,
            return_file_paths_only=True,
        )
        batch = prepare_request(server_args=self.args, sampling_params=sampling)
        batch.report_progress = True
        batch.cancellable = True

        def interrupt():
            try:
                publish_cancel(job_id)
            except CancelDeliveryError:
                # Still discard the output when the current GPU call returns.
                logger.warning("FaceSwap scheduler could not interrupt %s", job_id)

        try:
            VIDEO_PROGRESS.register(job_id, num_outputs=1)
            control.interrupt = interrupt
            paths, result = await process_generation_batch(
                async_scheduler_client, batch
            )
            control.check()
            if (
                len(paths) != 1
                or Path(paths[0]).resolve()
                != self.output_root / job_id / pair.result_name
            ):
                raise ValueError("Unexpected FaceSwap output path")
            fields = await asyncio.to_thread(
                sampling.validate_video_final_outputs, paths, batch
            )
            return add_common_data_to_response(fields, request_id=job_id, result=result)
        finally:
            control.interrupt = None
            VIDEO_PROGRESS.unregister(job_id)
            await _cleanup_video_request(batch)


@router.get("/admin/queue")
async def admin_queue(
    request: Request, status: str | None = None, limit: int = Query(100, ge=1, le=1000)
):
    return await request.app.state.faceswap_jobs.admin_queue(status, limit)


@router.post("/v1/videos/faceswaps")
async def create_faceswap(request: Request):
    args = request.app.state.server_args
    if (
        not isinstance(args.pipeline_config, FaceSwapPipelineConfig)
        or not args.output_path
    ):
        return {
            "code": 1,
            "message": "FaceSwap requires a working directory",
            "id": None,
        }
    try:
        payload = await request.json()
    except (ValueError, RecursionError):
        return {"code": 1, "message": "Invalid JSON", "id": None}
    return await request.app.state.faceswap_jobs.submit(payload)


@router.get("/v1/videos/{video_id}/progress")
async def progress(request: Request, video_id: str):
    job = await request.app.state.faceswap_jobs.lookup(video_id)
    if not job:
        raise HTTPException(404, "Video not found")
    return job


@router.delete("/v1/videos/{video_id}")
async def cancel(request: Request, video_id: str):
    job = await request.app.state.faceswap_jobs.cancel(video_id)
    if not job:
        raise HTTPException(404, "Video not found")
    return job
