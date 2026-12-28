# SPDX-License-Identifier: Apache-2.0
import os

import torch

from .ops.type_transfer import str2bool


class GlobalValues:
    __RELOAD_ENV_FLAG__ = "EARSE_RELOAD_ENV"
    ENABLE_PER = str2bool(os.environ.get("EARSE_PERF", "true"))
    PERF_CPU = str2bool(os.environ.get("PERF_CPU", "true"))
    PERF_CUDA = str2bool(os.environ.get("PERF_CUDA", "true"))
    DEBUG = str2bool(os.environ.get("EARSE_DEBUG", "true"))
    PROFILING = str2bool(os.environ.get("EARSE_PROFILING", "false"))

    MAX_PROCESS_BLOCK = 150  # skip scene can cause loading too much data at once into the memory,which lead to OOM error
    MIN_PROCESS_BLOCK = 81

    # debug args
    save_model_io = str2bool(os.environ.get("EARSE_SAVE_MODEL_IO", "false"))

    fix_type = "RGB"
    per_channel = True
    only_gussedge = True

    # progress
    rich_console = None
    rich_progress = None

    @staticmethod
    def reload_env_values():
        GlobalValues.ENABLE_PER = str2bool(os.environ.get("EARSE_PERF", "true"))
        GlobalValues.PERF_CPU = str2bool(os.environ.get("PERF_CPU", "true"))
        GlobalValues.PERF_CUDA = str2bool(os.environ.get("PERF_CUDA", "true"))
        GlobalValues.DEBUG = str2bool(os.environ.get("EARSE_DEBUG", "true"))

    @staticmethod
    def reload_env_flag() -> bool:
        return str2bool(os.environ.get(GlobalValues.__RELOAD_ENV_FLAG__, "true"))


class InferenceArgs:
    default_device = torch.device("cuda")
    allow_cfg_batch = False

    profiling_handle = None
    cpu_dist_group = None

    @staticmethod
    def get_cpu_rank() -> int:
        if InferenceArgs.cpu_dist_group is None:
            return -1
        else:
            return torch.distributed.get_rank(group=InferenceArgs.cpu_dist_group)

    @staticmethod
    def get_cpu_world_size() -> int:
        if InferenceArgs.cpu_dist_group is None:
            return -1
        else:
            return torch.distributed.get_world_size(group=InferenceArgs.cpu_dist_group)
