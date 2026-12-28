# SPDX-License-Identifier: Apache-2.0
import argparse
import gc
import os
import weakref

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from transformers import T5EncoderModel, T5Tokenizer

from ..bench.time_bench import test_time
from ..common import GlobalValues
from ..manager.manager import EraseModelManagerBase
from .autoencoder_kl import AutoencoderKLLTXVideo
from .pipeline_ltx_inpainting import LTXVideoToVideoPipeline
from .transformer import LTXVideoTransformer3DModel


class EraseLtx095Manager(EraseModelManagerBase):
    def __init__(
        self,
        weight_dtype: torch.dtype,
        device: torch.device,
        weight: str = "datas/weights",
        pin_memory: bool = False,
        dynamic_offload: bool = False,
        cmd_args: argparse.Namespace | None = None,
    ):
        super().__init__(
            weight_dtype=weight_dtype,
            cmd_args=cmd_args,
            device=device,
            weight=weight,
            pin_memory=pin_memory,
            dynamic_offload=dynamic_offload,
        )
        self.check_files()

    def check_files(self):
        ok, need_files = self.files_exist(
            self.__weight__,
            [
                "scheduler",
                "text_encoder",
                "tokenizer",
                "transformer",
                "vae",
            ],
        )

        if not ok:
            raise ValueError(f"model files: ({need_files}) is not exist")

    @test_time(enable=GlobalValues.ENABLE_PER)
    def load_raw_models(self) -> bool:
        assert self.__weight__ is not None, "need weights"

        self.tokenizer = T5Tokenizer.from_pretrained(
            self.__weight__,
            subfolder="tokenizer",
        )

        self.text_encoder = T5EncoderModel.from_pretrained(
            self.__weight__,
            subfolder="text_encoder",
            revision=False,
            variant=None,
            torch_dtype=self.__weight_dtype__,
        )

        self.vae = AutoencoderKLLTXVideo.from_pretrained(
            self.__weight__,
            subfolder="vae",
        ).to(self.__weight_dtype__)
        self.vae.scaling_factor = self.vae.config.scaling_factor

        self.transformer = LTXVideoTransformer3DModel.from_pretrained(
            self.__weight__,
            subfolder="transformer",
        ).to(self.__weight_dtype__)

        try:
            import json

            with open(
                os.path.join(self.__weight__, "transformer", "addition_config.json"),
                "r",
            ) as fp:
                addition_config = json.load(fp)
                self.transformer.addition_config = addition_config
        except (OSError, ValueError):
            self.transformer.addition_config = {}

        self.noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            self.__weight__,
            subfolder="scheduler",
            torch_dtype=self.__weight_dtype__,
        )

    @test_time(enable=GlobalValues.ENABLE_PER)
    def InitPipeline(self) -> LTXVideoToVideoPipeline:
        pipeline = LTXVideoToVideoPipeline(
            tokenizer=self.tokenizer,
            vae=self.vae,
            text_encoder=self.text_encoder,
            transformer=self.transformer,
            scheduler=self.noise_scheduler,
        )

        self.weak_pipeline = weakref.ref(pipeline)
        gc.collect()
        torch.cuda.empty_cache()
        return pipeline
