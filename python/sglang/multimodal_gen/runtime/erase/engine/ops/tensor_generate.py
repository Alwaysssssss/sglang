# SPDX-License-Identifier: Apache-2.0
import torch

from ..video.video_data import VideoData


def zero_frames(num: int, ref_video: VideoData) -> VideoData:
    shape = list(ref_video.shape)
    shape[0] = num

    return VideoData(
        tensor=torch.zeros(size=shape, device=ref_video.device, dtype=ref_video.dtype),
        format=ref_video.format,
        scale=ref_video.scale,
    )


def ones_frames(num: int, ref_video: VideoData) -> VideoData:
    shape = list(ref_video.shape)
    shape[0] = num

    return VideoData(
        tensor=torch.ones(size=shape, device=ref_video.device, dtype=ref_video.dtype),
        format=ref_video.format,
        scale=ref_video.scale,
    )
