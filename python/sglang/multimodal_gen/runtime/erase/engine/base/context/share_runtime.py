# SPDX-License-Identifier: Apache-2.0
import os

from ...video.video_data import VideoData
from ...video.video_info_ffmpeg import VideoInfoFfmpeg
from ...video.video_stream_writer_ffmpeg import VideoStreamWriterFfmpeg
from ...video.video_writer import TensorSaveVideo
from .progress_recorder import ProgressRecorderBase


class ShareRuntimeBase:
    def __init__(
        self,
        video_file_path: str,
        storge_file_path: str | None = None,
        storge_file_writer: VideoStreamWriterFfmpeg = None,
        progress_recorder: ProgressRecorderBase = None,
        allow_load_future_frame: bool = True,
    ):
        self.__allow_load_future_frame__ = allow_load_future_frame
        self.__extern_writer__ = False
        self.progress_recorder = progress_recorder

        self.ori_video_info = VideoInfoFfmpeg(file_path=video_file_path)
        self.video_writer = self.init_video_writer(
            storge_file_path=storge_file_path, storge_file_writer=storge_file_writer
        )
        self.record_length = 0

    def write_video_data(self, video_data: VideoData):
        if video_data is None or video_data.num_frame < 1:
            return

        if self.video_writer is not None:
            if video_data.is_norm():
                assert video_data.try_denorm(), "fail to denorm video_ori"

            TensorSaveVideo.videodata_to_stream(
                data=video_data, writer=self.video_writer
            )
        self.record_length += video_data.num_frame

    def init_video_writer(
        self,
        storge_file_path: str | None = None,
        storge_file_writer: VideoStreamWriterFfmpeg = None,
    ) -> VideoStreamWriterFfmpeg | None:
        self.__extern_writer__ = False
        if storge_file_writer is not None:
            self.video_writer = storge_file_writer
            self.__extern_writer___ = True
            return self.video_writer

        if storge_file_path is None:
            self.video_writer = None
            return self.video_writer

        assert self.ori_video_info.valid, "you need to init ori-video before"

        if os.path.exists(storge_file_path):
            os.remove(storge_file_path)

        os.makedirs(os.path.dirname(storge_file_path), exist_ok=True)
        self.video_writer = VideoStreamWriterFfmpeg(
            save_path=storge_file_path,
            refer_file=self.ori_video_info.file_path,
        )
        return self.video_writer

    def wait_finish(self) -> bool:
        if self.video_writer is not None:
            print(
                f"save modified video to {self.video_writer.path}, expected={self.ori_video_info.num_frame}, real={self.record_length}"
            )

            if not self.__extern_writer__:
                self.video_writer.Close()
            self.video_writer = None
        return True

    @property
    def task_id(self) -> int:
        return id(self)
