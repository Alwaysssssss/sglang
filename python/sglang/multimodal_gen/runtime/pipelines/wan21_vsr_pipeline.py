# SPDX-License-Identifier: Apache-2.0
"""Native Wan2.1 DMD VSR: continuous VAE, latent carry, three bridge steps."""

from functools import partial
from pathlib import Path
import math
import threading
import time

import torch

from sglang.multimodal_gen.configs.pipeline_configs.wan21_vsr import (
    Wan21VSRPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.wan21_vsr import Wan21VSRSamplingParams
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.wan21_vsr import (
    Wan21VSRPrepareStage,
    Wan21VSRReadStage,
    Wan21VSREncodeStage,
    Wan21VSRConditionStage,
    Wan21VSRDenoiseStage,
    Wan21VSRDecodeStage,
    Wan21VSRWriteStage,
    Wan21VSRFinalizeStage,
)
from sglang.multimodal_gen.runtime.request_timeout import check_request_timeout
from sglang.multimodal_gen.runtime.videoedit.progress import write_videoedit_progress


class Wan21VSRPipeline(ComposedPipelineBase):
    pipeline_name = "Wan21VSRPipeline"
    pipeline_config_cls = Wan21VSRPipelineConfig
    sampling_params_cls = Wan21VSRSamplingParams
    is_video_pipeline = True
    _required_config_modules = []

    def load_modules(self, server_args, loaded_modules=None):
        from sglang.multimodal_gen.runtime.wan21_vsr import model
        from sglang.multimodal_gen.runtime.wan21_vsr.config import build_model_args
        from sglang.multimodal_gen.runtime.wan21_vsr.trace import install
        from sglang.multimodal_gen.runtime.wan21_vsr.control import reference_attention
        import sglang.multimodal_gen.envs as envs

        if envs.SGLANG_CACHE_DIT_ENABLED:
            raise ValueError("CacheDiT is unsupported by Wan21 VSR")

        for name in (
            "num_gpus",
            "tp_size",
            "sp_degree",
            "dp_size",
            "ring_degree",
            "ulysses_degree",
        ):
            if getattr(server_args, name, 1) not in (None, 1):
                raise ValueError(f"Wan21 VSR P0 requires {name}=1; PP is deferred")
        for name in (
            "lora_path",
            "enable_torch_compile",
            "cache_dit_config",
            "enable_cache_dit",
            "vae_cpu_offload",
            "dit_cpu_offload",
            "text_encoder_cpu_offload",
            "image_encoder_cpu_offload",
            "warmup",
            "attention_backend",
            "use_fsdp_inference",
            "enable_cfg_parallel",
        ):
            if getattr(server_args, name, None):
                raise ValueError(
                    f"Wan21 VSR does not support generic {name}; use its own config"
                )
        if (
            server_args.component_paths
            or server_args.transformer_weights_path
            or server_args.transformer_quantization
        ):
            raise ValueError(
                "Use Wan21 VSR's fixed lora_dir/base_transformer paths; generic component overrides are unsupported"
            )
        args = build_model_args(self.model_path, server_args.pipeline_config)
        prefetch = server_args.dit_offload_prefetch_size
        if not math.isfinite(prefetch) or prefetch < 0:
            raise ValueError(
                "dit_offload_prefetch_size must be finite and non-negative"
            )
        for name in (
            "dit_layerwise_offload",
            "dit_offload_prefetch_size",
            "pin_cpu_memory",
        ):
            setattr(args, name, getattr(server_args, name))
        self.trace = install(model)
        started = time.monotonic()
        with reference_attention():
            self.engine = model.Engine(
                args, torch.device("cuda", torch.cuda.current_device())
            )
        self.load_seconds = time.monotonic() - started
        self.engine.args.model_load_seconds = self.load_seconds
        self.request_lock = threading.Lock()
        return dict(loaded_modules or {})

    def create_pipeline_stages(self, server_args):
        self.add_stages(
            [
                Wan21VSRPrepareStage(),
                Wan21VSRReadStage(),
                Wan21VSREncodeStage(),
                Wan21VSRConditionStage(),
                Wan21VSRDenoiseStage(),
                Wan21VSRDecodeStage(),
                Wan21VSRWriteStage(),
                Wan21VSRFinalizeStage(),
            ]
        )

    @torch.no_grad()
    def forward(self, batch, server_args):
        from sglang.multimodal_gen.runtime.wan21_vsr.control import (
            request_control,
            reference_attention,
        )
        from sglang.multimodal_gen.runtime.wan21_vsr.output_format import (
            VIDEO_SUFFIXES,
            output_suffix,
        )
        from sglang.multimodal_gen.runtime.wan21_vsr.session import RequestState

        params = batch.sampling_params
        if not isinstance(params, Wan21VSRSamplingParams):
            raise TypeError("Wan21VSRPipeline requires Wan21VSRSamplingParams")
        params.validate_vsr()
        if not params.output_path:
            raise ValueError("output_path is required")
        path = Path(params.output_path)
        if path.is_dir() or path.suffix.lower() not in VIDEO_SUFFIXES:
            path = path / (params.output_file_name or "vsr")
        path = path.with_suffix(
            output_suffix(params.video_input_path, params.output_format)
        )
        if not self.request_lock.acquire(blocking=False):
            raise RuntimeError("Wan21 VSR is busy")
        state = RequestState(
            self.engine,
            params,
            path,
            partial(check_request_timeout, batch),
            partial(write_videoedit_progress, params.progress_path),
            trace=getattr(self, "trace", None),
        )
        batch.extra["wan21_state"] = state
        try:
            if getattr(self, "trace", None):
                self.trace.begin_request(
                    params.request_id or path.stem, self.engine.prompt_embeds
                )
            with (
                reference_attention(),
                request_control(state.check),
                self.executor.profile_execution(batch, dump_rank=0),
            ):
                self.executor.execute(self.stages[:1], batch, server_args)
                if state.offline_group_size:
                    state.execute_grouped(lambda lo, hi: self.executor.execute(
                        self.stages[lo:hi], batch, server_args))
                else:
                    for k in range(len(state.plan)):
                        for group in state.begin_window(k):
                            state.group_index = group
                            self.executor.execute(self.stages[1:3], batch, server_args)
                        self.executor.execute(self.stages[3:7], batch, server_args)
                self.executor.execute(self.stages[7:], batch, server_args)
            return OutputBatch(
                output_file_paths=[str(path.resolve())],
                metrics=batch.metrics,
                peak_memory_mb=torch.cuda.max_memory_allocated(self.engine.device)
                / 2**20,
            )
        finally:
            try:
                state.close()
            finally:
                batch.extra.pop("wan21_state", None)
                self.request_lock.release()


EntryClass = Wan21VSRPipeline
