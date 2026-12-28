# SPDX-License-Identifier: Apache-2.0
import torch

from ..base.context.share_runtime import ShareRuntimeBase
from ..ops.frame_cache import FrameCache
from ..video.video_data import VideoData
from ..video.video_info import VideoInfo
from ..video.video_info_coco import VideoInfoCoco
from ..video.video_info_ffmpeg import VideoInfoFfmpeg
from ..video.video_stream_writer_ffmpeg import VideoStreamWriterFfmpeg
from .progress_recorder import EraseProgressRecorder


class EraseShareRuntime(ShareRuntimeBase):
    def __init__(
        self,
        video_file_path: str,
        mask_file_path: str,
        storge_file_path: str | None = None,
        storge_file_writer: VideoStreamWriterFfmpeg = None,
        progress_recorder: EraseProgressRecorder = None,
        allow_load_future_frame: bool = True,
    ):
        super().__init__(
            video_file_path=video_file_path,
            storge_file_path=storge_file_path,
            storge_file_writer=storge_file_writer,
            progress_recorder=progress_recorder,
            allow_load_future_frame=allow_load_future_frame,
        )

        self.ori_mask_video_info = self.__load_mask_video__(
            mask_video_path=mask_file_path
        )
        self.__cache_mask_video_frames__ = FrameCache(start_index=0)

    def __load_mask_video__(self, mask_video_path: str) -> VideoInfo:
        if mask_video_path.endswith(".json") or "http" in mask_video_path:
            self.ori_mask_video_info = VideoInfoCoco(file_path=mask_video_path)
        else:
            self.ori_mask_video_info = VideoInfoFfmpeg(file_path=mask_video_path)
        return self.ori_mask_video_info

    def append_mask_frames(
        self, video_data: VideoData, save_dtype: torch.dtype
    ) -> bool:
        if video_data is None or video_data.num_frame < 1:
            return False

        video_data.data = video_data.data.max(dim=1, keepdim=True)[0]  # to (N,1,H,W)
        video_data.data = torch.where(
            video_data.data <= torch.max(video_data.data) * 0.3, 0, 1.0
        ).to(save_dtype)
        video_data.scale = 2**8 - 1
        self.__cache_mask_video_frames__.append(video_data)
        return True

    def pop_mask_frames(self, length: int):
        self.__cache_mask_video_frames__.pop(length=length)
