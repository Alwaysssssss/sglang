import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, FiniteFloat, model_validator
from sglang.multimodal_gen.runtime.scheduler_client import async_scheduler_client

router = APIRouter()
log = logging.getLogger(__name__)


class MediaInput(BaseModel, extra="forbid"):
    video: str
    audio: str | None = None


class Clip(BaseModel):
    startTime: FiniteFloat = Field(ge=0)
    endTime: FiniteFloat = Field(gt=0)

    @model_validator(mode="after")
    def validate_interval(self):
        if self.endTime <= self.startTime:
            raise ValueError("endTime must exceed startTime")
        return self


class DetectInput(MediaInput):
    clips: list[Clip] = Field(default_factory=list)


class FaceTrack(BaseModel):
    video: str
    timeline_signature: str
    start_frame: int = Field(ge=0)
    bboxes: list[tuple[int, int, int, int]] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_boxes(self):
        if any(
            x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1 for x1, y1, x2, y2 in self.bboxes
        ):
            raise ValueError(
                "Each face box must have non-negative coordinates and positive area"
            )
        return self


class SyncInput(MediaInput):
    track: FaceTrack | None = None
    frames: int = Field(default=282, ge=1, le=282)
    bbox: tuple[int, int, int, int] | None = None
    steps: int = Field(default=30, ge=1, le=100)
    seed: int = Field(default=42, ge=0, lt=2**63)
    ref_cfg: FiniteFloat = 2.5
    audio_cfg: FiniteFloat = 10.0
    trace: bool = False

    @model_validator(mode="after")
    def validate_selection(self):
        if self.track is not None and self.bbox is not None:
            raise ValueError("Choose either a detected face or a fixed bbox")
        return self


async def dispatch(request, operation, **sampling):
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

    payload = request.model_dump()
    for field in ("video", "audio"):
        if payload[field] is None:
            continue
        path = Path(payload[field])
        if not path.is_absolute() or not path.is_file():
            raise HTTPException(422, f"{field} must be a local absolute file path")
        payload[field] = str(path.resolve())
    req = Req(
        sampling_params=SamplingParams(
            prompt="",
            **sampling,
            save_output=False,
        ),
        extra={operation: payload},
    )
    try:
        result = await async_scheduler_client.forward(req)
    except TimeoutError as exc:
        raise HTTPException(504, "SGLang scheduler timed out") from exc
    if result.error:
        log.error("X-Dub inference failed: %s", result.error)
        raise HTTPException(500, "X-Dub inference failed; see scheduler logs")
    return result


@router.post("/xdub/detect")
async def detect(request: DetectInput):
    result = await dispatch(request, "xdub_detect")
    return result.detection


@router.post("/xdub/sync")
async def sync(request: SyncInput):
    result = await dispatch(
        request,
        "xdub",
        num_frames=request.frames,
        seed=request.seed,
        num_inference_steps=request.steps,
    )
    (output_path,) = result.output_file_paths
    return {
        "output_path": output_path,
        "trace_path": str(Path(output_path).with_suffix(".json"))
        if request.trace
        else None,
    }
