# SPDX-License-Identifier: Apache-2.0
import json

import numpy as np
import torch
from pycocotools import mask as mask_util

from ..bench.time_bench import test_time
from ..common import GlobalValues
from .video_data import VideoData
from .video_info import VideoInfo


class VideoInfoCoco(VideoInfo):
    """
    read coco json to mask video
    """

    def __init__(
        self,
        file_path=None,
        channel=3,
        black_value: int | tuple = 0,
        white_value: int | tuple = 1,
        fps=30,
    ):
        super().__init__(file_path)
        self.fps = fps
        self.channel = channel
        self.white_value = max(0, min(255, int(white_value)))
        self.black_value = max(0, min(255, int(black_value)))

        assert self.white_value * self.black_value == 0, (
            "white and black can not all >0"
        )

        # self.white_value = self.__value_tensor__(white_value, channel=self.channel)
        # self.black_value = self.__value_tensor__(black_value, channel=self.channel)

        self.init(file_path=file_path)

    def __value_tensor__(self, value: int | tuple, channel: int) -> torch.Tensor:
        if isinstance(value, int):
            value = [value]
        else:
            value = list(value)

        value = [max(0, min(255, int(v))) for v in value]
        return torch.tensor(value, dtype=torch.uint8).expand(size=(channel,))

    def init(self, file_path=None) -> bool:
        self.file_path = file_path
        if file_path is None:
            self.raw_num_frame = 0
            self.num_frame = 0
            self.width = 0
            self.height = 0
            self.bit_rate = 0

            self.pix_fmt = None
            self.color_space = None
            self.color_transfer = None
            self.color_primaries = None
            self.duration = None

            self.addition_tag = None
            return False
        else:
            with open(file_path, "rb") as fp:
                mask_json = json.load(fp)
            self.mask_json = mask_json
            self.num_frame = len(mask_json)

            self.height, self.width = mask_json[0]["size"]
            self.bit_rate = self.height * self.width * self.channel * self.fps

            self.pix_fmt = "rgb24"
            self.color_space = None
            self.color_transfer = None
            self.color_primaries = None
            self.duration = self.num_frame / self.fps

            self.addition_tag = None
        return True

    @test_time(enable=GlobalValues.ENABLE_PER)
    def load_data_by_index(
        self, indexs: list[int], device="cpu", format="NHWC"
    ) -> VideoData:
        device_str, _ = self.read_device(device)
        if device_str == "cpu":
            pass
        else:
            raise RuntimeError(
                f"VideoInfoDecord device only support cpu, {device_str} is given"
            )

        indexs = [index for index in indexs if (index >= 0 and index < self.num_frame)]
        if len(indexs) < 1:
            return None

        ori = []
        for i in indexs:
            binary_mask = mask_util.decode(
                {
                    "counts": self.mask_json[i]["counts"][0]["mask"],
                    "size": self.mask_json[i]["size"],
                }
            )
            ori.append(binary_mask)

        if format.upper() == "NHWC":
            ori = np.repeat(np.expand_dims(np.array(ori), 3), self.channel, axis=3)
        else:
            ori = np.repeat(np.expand_dims(np.array(ori), 1), self.channel, axis=1)

        return VideoData(
            torch.where(
                torch.from_numpy(ori) > 0, self.white_value, self.black_value
            ).to(torch.uint8),
            format=format,
            scale=255,
        )
