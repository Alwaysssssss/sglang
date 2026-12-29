# SPDX-License-Identifier: Apache-2.0
import argparse

import torch

from ..base.processor import ProcessorShareRuntimeBase
from ..manager.assembler import EraseModelAssemblerBase


class EraseProcessorShareRuntime(ProcessorShareRuntimeBase):
    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype,
        model_assember: EraseModelAssemblerBase,
        weights: str,
        use_pin_memory: bool,
        use_dynamic_offload: bool,
        vae_max_parallelism: int = 0,
        cmd_args: argparse.Namespace | None = None,
        pipeline=None,
    ):
        super().__init__(
            device=device,
            dtype=dtype,
            model_assember=model_assember,
            weights=weights,
            use_pin_memory=use_pin_memory,
            use_dynamic_offload=use_dynamic_offload,
            vae_max_parallelism=vae_max_parallelism,
            cmd_args=cmd_args,
            pipeline=pipeline,
        )
