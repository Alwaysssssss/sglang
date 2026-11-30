"""Public SAM2/SAM3 contracts. Pixel coordinates are normalized only at inference."""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SUITES = ("image_concept", "image_instance", "video_concept", "video_instance")
Box = tuple[float, float, float, float]
Point = tuple[float, float]


class LegacyImage(BaseModel):
    kind: str
    imageBase64: str
    maskType: str
    bboxs: list
    pos_points: list
    neg_points: list


class StorageConfig(BaseModel):
    endpoint: str
    bucket_name: str
    access_key: str
    secret_key: str
    secure: bool = False
    region: str = "us-east-1"


class StorageOptions(BaseModel):
    minioConfig: dict | None = None
    storage: str | None = "mos"
    downloadTimeout: float = Field(default=60, gt=0)


class LegacyVideo(StorageOptions):
    taskId: str
    kind: str
    videoUrl: str
    input: list
    scenes: list
    callbackUrl: str | None = None


class RLE(BaseModel):
    size: tuple[int, int]
    counts: str


class ObjectPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: int = Field(gt=0, strict=True)
    frame: int = Field(default=0, ge=0)
    points: list[Point] = Field(default_factory=list)
    point_labels: list[Literal[0, 1]] = Field(default_factory=list)
    box: Box | None = None
    mask: RLE | None = None
    mask_path: str | None = None
    maskUrl: str | None = None

    @model_validator(mode="after")
    def valid_prompt(self):
        if len(self.points) != len(self.point_labels):
            raise ValueError("Every point needs a label")
        sources = sum(v is not None for v in (self.mask, self.mask_path, self.maskUrl))
        if sources:
            if sources != 1 or self.box or self.points:
                raise ValueError(
                    "Choose one mask source or point/box prompts per object and frame"
                )
        elif self.box is None and 1 not in self.point_labels:
            raise ValueError("An instance needs a box, a positive point or a mask")
        return self


class ExampleBox(BaseModel):
    box: Box
    label: Literal[0, 1] = 1


class ConceptPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str | None = None
    boxes: list[ExampleBox] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_prompt(self):
        if not (self.text and self.text.strip()) and not any(
            b.label for b in self.boxes
        ):
            raise ValueError("Provide text or a positive example box")
        return self


class Segmentation(StorageOptions):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    mode: Literal["concept", "instance"]
    prompt: ConceptPrompt | None = None
    objects: list[ObjectPrompt] = Field(default_factory=list)
    threshold: float | None = Field(default=None, ge=0, le=1)
    multimask: bool = False
    outputs: list[str] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def prompts_match_mode(self):
        if self.mode == "concept":
            if self.prompt is None or self.objects:
                raise ValueError("Concept mode requires prompt")
            if self.multimask:
                raise ValueError("Multimask applies to instance prompts")
        if self.mode == "instance" and (
            not self.objects or self.prompt or self.threshold is not None
        ):
            raise ValueError("Instance mode requires objects")
        keys = [(o.frame, o.id) for o in self.objects]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate object ID on a frame")
        return self


class ImageRequest(Segmentation):
    imageBase64: str | None = None
    imagePath: str | None = None
    imageUrl: str | None = None

    @model_validator(mode="after")
    def valid_image(self):
        if sum(bool(s) for s in (self.imageBase64, self.imagePath, self.imageUrl)) != 1:
            raise ValueError("Provide exactly one image source")
        if any(
            o.frame or o.mask is not None or o.mask_path or o.maskUrl
            for o in self.objects
        ):
            raise ValueError("Image instances accept box and point prompts")
        if set(self.outputs or []) - {"rle", "png", "npz", "overlay"}:
            raise ValueError("Unknown image output")
        return self


class VideoRequest(Segmentation):
    taskId: str = Field(min_length=1)
    videoUrl: str | None = None
    videoPath: str | None = None
    callbackUrl: str | None = None
    scenes: list[tuple[int, int]] | None = None

    @model_validator(mode="after")
    def valid_video(self):
        if bool(self.videoUrl) == bool(self.videoPath):
            raise ValueError("Provide exactly one video source")
        if self.prompt and len(self.prompt.boxes) > 1:
            raise ValueError("SAM3 video concept prompts accept one initial visual box")
        if set(self.outputs or []) - {"rle", "csv", "npz", "overlay"}:
            raise ValueError("Unknown video output")
        return self


def pixel_coordinates(values, width, height):
    coords = [v / scale for v, scale in zip(values, (width, height, width, height))]
    if len(coords) not in (2, 4) or any(not 0 <= v <= 1 for v in coords):
        raise ValueError("Coordinates outside the original frame")
    if len(coords) == 4 and (coords[2] <= coords[0] or coords[3] <= coords[1]):
        raise ValueError("Invalid XYXY box")
    return coords


def normalize_prompts(body, width, height):
    if body["mode"] == "concept":
        prompt = dict(body["prompt"])
        prompt["boxes"] = [
            {**item, "box": pixel_coordinates(item["box"], width, height)}
            for item in prompt.get("boxes", [])
        ]
        return prompt, {}
    frames = defaultdict(list)
    for item in body["objects"]:
        obj = dict(item)
        frame = obj.pop("frame", 0)
        if obj.get("box") is not None:
            obj["box"] = pixel_coordinates(obj["box"], width, height)
        obj["points"] = [
            pixel_coordinates(p, width, height) for p in obj.get("points", [])
        ]
        frames[frame].append(obj)
    return None, frames


def scene_ranges(scenes, frame_count):
    ranges = sorted(scenes if scenes is not None else [(0, frame_count)])
    prev = 0
    if not ranges:
        raise ValueError("No scene intervals")
    for start, end in ranges:
        if not prev <= start < end <= frame_count:
            raise ValueError(
                "Expected non-overlapping [start,end) scene intervals inside the video"
            )
        prev = end
    return ranges
