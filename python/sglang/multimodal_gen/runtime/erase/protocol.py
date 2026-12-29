# SPDX-License-Identifier: Apache-2.0
"""Public /generate body. Keep field spelling, nullability and defaults in sync with V3."""

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    """Request model for video generation."""

    taskId: str
    videoUrl: str
    masks: str
    bboxs: str
    scenes: list[list[int]]
    videoName: str | None = ""
    videoObjectKey: str | None = ""
    prompts: list[str] | None = []
    seed: int | None = -1
    dilate: int | None = 1
    enable_colorfix: int | None = 1
    direct_out: int | None = 1
    guss_dialate_iter: int | None = 1
    ori_mask_dialate_iter: int | None = 1
    timeout: int | None = 0
    final_video_save_path: str | None = ""
    strength: float | None = 1.0
    guidance_scale: float | None = 5.0
    dynamic_cfg: bool | None = True
    cfg_step: int | None = 12
    enable_dynamic_cfg_space: float | None = False
    teacache_threshold: float | None = 0.04
    max_teacache_consecutive_skip: int | None = 2
    downloadTimeout: float | None = 100
    callbackUrl: str | None = ""
    scale_area_ratio: float | None = 2.5
    max_pixels: int | None = 1920 * 1088
    min_pixels: int | None = 640 * 640
    storage: str | None = "mos"
    minioConfig: dict | None = Field(None, repr=False)
    ref_frame_idx: int | None = 0
    ref_overlap_frames: int | None = 9
    mask_union: bool | None = False
    stabilize_mask_union: bool | None = False
    stabilize_mask_shape: bool | None = False
    overlap_frames: int | None = None
