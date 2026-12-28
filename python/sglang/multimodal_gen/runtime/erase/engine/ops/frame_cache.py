# SPDX-License-Identifier: Apache-2.0
from abc import ABC
from collections import deque

import torch

from ..video.video_data import VideoData


class FrameCache(ABC):
    def __init__(self, start_index: int = 0, store_device: torch.device = None):
        super().__init__()

        self.__cache__ = deque()
        self.__start_index__ = start_index

        self.__store_device__ = store_device

    def integrate(self):
        if self.num_frame < 1 or len(self.__cache__) <= 1:
            return
        else:
            data = VideoData(
                tensor=torch.cat([v.data for v in self.__cache__], dim=0),
                format=self.format,
                scale=self.scale,
            )
            self.__cache__.clear()
            self.__cache__.append(data)

    @property
    def start_index(self) -> int:
        return self.__start_index__

    @property
    def device(self) -> torch.device | None:
        if len(self.__cache__) > 0:
            return self.__cache__[0].device
        else:
            return self.__store_device__

    @property
    def scale(self) -> float | None:
        if len(self.__cache__) > 0:
            return self.__cache__[0].scale
        else:
            return None

    @property
    def num_frame(self) -> int:
        if len(self.__cache__) > 0:
            return sum([frame.num_frame for frame in self.__cache__])
        else:
            return 0

    def __len__(self):
        return self.num_frame

    @property
    def channel(self) -> int | None:
        if len(self.__cache__) > 0:
            return self.__cache__[0].channel
        else:
            return None

    @property
    def height(self) -> int | None:
        if len(self.__cache__) > 0:
            return self.__cache__[0].height
        else:
            return None

    @property
    def width(self) -> int | None:
        if len(self.__cache__) > 0:
            return self.__cache__[0].width
        else:
            return None

    @property
    def shape(self):
        if len(self.__cache__) > 0:
            return self.__cache__[0].shape
        else:
            return None

    @property
    def dtype(self) -> torch.dtype | None:
        if len(self.__cache__) > 0:
            return self.__cache__[0].dtype
        else:
            return None

    @property
    def format(self) -> torch.dtype | None:
        if len(self.__cache__) > 0:
            return self.__cache__[0].format
        else:
            return None

    @property
    def data(self) -> torch.Tensor | None:
        if len(self.__cache__) > 0:
            self.integrate()
            return self.__cache__[0].data
        else:
            return None

    @property
    def video_data(self) -> VideoData | None:
        self.integrate()
        if len(self.__cache__) > 0:
            return self.__cache__[0]
        else:
            return None

    def is_norm(self) -> bool | None:
        if len(self.__cache__) > 0:
            return self.__cache__[0].is_norm()
        else:
            return None

    def __to_device__(self, frames: VideoData) -> VideoData:
        device = self.device
        return frames.to_device(device=device) if device is not None else frames

    def append(self, frames: VideoData, clone: bool = False):
        if frames is None:
            return

        if clone:
            frames = frames.clone()
        else:
            frames = frames.shallow_copy()

        frames = self.__to_device__(frames=frames)

        if len(self.__cache__) < 1:
            self.__cache__.append(frames)
            return
        else:
            frames = frames.to_format(self.format)
            if self.is_norm():
                assert frames.try_norm(dtype=self.dtype)
            self.__cache__.append(frames)

    def narraw(self, dim: int, start: int, length: int) -> VideoData:
        self.integrate()
        if len(self.__cache__) > 0:
            return self.__cache__[0].narraw(dim=dim, start=start, length=length)
        else:
            return None

    def narraw_frame(self, start: int, length: int) -> VideoData:
        self.integrate()
        return self.narraw(dim=0, start=start - self.start_index, length=length)

    def pop(self, length: int, check_num: bool = True) -> VideoData:
        """
        remove frames from cache

        :param length: -1 means all
        :type length: int
        :param check_num: if check_num is out of range, will throw exception
        :type check_num: bool
        :return: cache frames, None means no frame
        :rtype: VideoData
        """
        if check_num:
            assert length <= self.num_frame, f"try to pop {length} > {self.num_frame}"

        if length < 0 or length > self.num_frame:
            length = self.num_frame
        elif length == 0:
            if len(self.__cache__) < 1:
                return None
            else:
                return self.__cache__[0].narraw(0, 0, 0)

        pop_cache = []
        while True:
            if length < 1:
                break

            frame_chunk = self.__cache__.popleft()
            if length >= frame_chunk.num_frame:
                pop_cache.append(frame_chunk)
            else:
                pop_cache.append(frame_chunk.narraw(dim=0, start=0, length=length))
                self.__cache__.appendleft(
                    frame_chunk.narraw(
                        dim=0, start=length, length=frame_chunk.num_frame - length
                    )
                )
            length -= pop_cache[-1].num_frame
            self.__start_index__ += pop_cache[-1].num_frame

        if len(pop_cache) < 1:
            return None
        else:
            return VideoData(
                tensor=torch.cat([v.data for v in pop_cache], dim=0),
                format=pop_cache[0].format,
                scale=pop_cache[0].scale,
            )

    def pop_all(self) -> VideoData:
        return self.pop(length=-1)
