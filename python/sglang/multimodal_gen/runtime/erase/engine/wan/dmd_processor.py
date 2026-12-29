# SPDX-License-Identifier: Apache-2.0
"""Bridge the V3 crop/overlap/compositing engine and the Wan DMD clip model."""

import torch
import torch.nn.functional as F

from ..common import InferenceArgs
from ..processor.executor import EraseExecutor
from ..processor.inference import EraseInferenceProcessor
from ..processor.post_process import ErasePostProcessor
from ..processor.pre_process import ErasePreProcessor
from ..processor.processor_runtime import EraseProcessorShareRuntime
from .assembler import EraseWan2_2Assembler

# WanEraserFileMaskDataset's 640-pixel aspect buckets, indexed by H/W.
ASPECT_RATIO_640 = {
    0.25: (320, 1280),
    0.26: (320, 1216),
    0.27: (320, 1184),
    0.28: (352, 1248),
    0.32: (352, 1088),
    0.33: (352, 1056),
    0.35: (384, 1088),
    0.40: (416, 1024),
    0.42: (416, 992),
    0.48: (448, 928),
    0.50: (448, 896),
    0.52: (448, 864),
    0.57: (480, 832),
    0.60: (480, 800),
    0.68: (512, 768),
    0.72: (544, 736),
    0.78: (576, 736),
    0.82: (576, 704),
    0.88: (608, 672),
    0.94: (608, 640),
    1.00: (640, 640),
    1.07: (640, 608),
    1.13: (672, 608),
    1.21: (704, 576),
    1.29: (736, 576),
    1.38: (736, 544),
    1.46: (768, 512),
    1.67: (800, 480),
    1.75: (832, 480),
    2.00: (896, 448),
    2.09: (928, 448),
    2.40: (1024, 416),
    2.50: (1024, 416),
    2.89: (1088, 384),
    3.00: (1088, 352),
    3.11: (1120, 352),
    3.62: (1184, 320),
    3.75: (1216, 320),
    3.88: (1248, 320),
    4.00: (1280, 320),
}


class DMDExecutor(EraseExecutor):
    def modal_embedding(self, task):
        # DMD takes the actual scene prompt and owns its text encoder.
        return task


class DMDInferenceProcessor(EraseInferenceProcessor):
    def __call__(self, task, **kwargs):
        clip = task.current_task()
        video = clip._tmp_video_input
        height, width = video.data.shape[-2:]
        size = ASPECT_RATIO_640[
            min(ASPECT_RATIO_640, key=lambda r: abs(r - height / width))
        ]
        frames = F.interpolate(
            video.data.float(), size, mode="bicubic", align_corners=False
        )
        mask = F.interpolate(
            clip._tmp_mask_video_input.data.float(), size, mode="nearest"
        )
        # Erased pixels are black before the dataset's [-1, 1] normalization.
        frames = (
            frames.mul(255).round_().clamp_(0, 255).mul_(1 - mask).div_(127.5).sub_(1)
        )
        generated = self.__pipeline__(
            prompt=clip.prompt,
            masked_video=frames.movedim(0, 1),
            mask=mask.movedim(0, 1),
            seed=self.__seed__,
            progress=task.progress_recorder(),
        )
        result = F.interpolate(
            generated.float().div_(255),
            (height, width),
            mode="bicubic",
            align_corners=False,
        )
        clip._tmp_video_gen = video.shallow_copy()
        clip._tmp_video_gen.data = result.clamp_(0, 1).to(video.dtype)
        clip.set_progress_pos_vae_decode()
        return task


def build_dmd_executor(args, pipeline):
    shared = EraseProcessorShareRuntime(
        device=InferenceArgs.default_device,
        dtype=torch.float32,
        model_assember=EraseWan2_2Assembler(),
        weights=args.weight_fold,
        use_pin_memory=False,
        use_dynamic_offload=False,
        cmd_args=args,
        pipeline=pipeline,
    )
    return DMDExecutor(
        pre_processor=ErasePreProcessor(shared),
        inference_processor=DMDInferenceProcessor(shared, seed=args.seed),
        post_processor=ErasePostProcessor(shared),
        share_runtime=shared,
    )
