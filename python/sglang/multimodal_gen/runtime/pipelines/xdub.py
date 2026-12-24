import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar
from uuid import uuid4

from sglang.multimodal_gen.configs.pipeline_configs.base import (
    ModelTaskType,
    PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.lipsync.distributed_cfg import DistributedCFG
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

worker_log = init_logger("sglang.multimodal_gen.xdub")


@dataclass
class DetectionOutput(OutputBatch):
    detection: dict | None = None


class XDubStage(PipelineStage):
    def __init__(self, pipe, dit):
        super().__init__()
        self.pipe = pipe
        self.dit = dit

    def forward(self, batch, server_args):
        if "xdub_detect" in batch.extra:
            if self.pipe is not None:
                from sglang.multimodal_gen.runtime.lipsync.detection import detect_video

                batch.extra["detection"] = detect_video(batch.extra["xdub_detect"])
            return batch
        if server_args.num_gpus == 1:
            return self.run_root(batch, server_args)

        import torch
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_world_group,
        )

        from sglang.multimodal_gen.runtime.lipsync.diffsynth.pipelines.lip_sync import (
            model_fn_wan_video,
        )

        device = torch.device("cuda", torch.cuda.current_device())
        forward = self.pipe.model_fn if self.pipe is not None else model_fn_wan_video
        dispatch = DistributedCFG(forward, device, get_world_group().cpu_group)
        if dispatch.rank != 0:
            dispatch.serve(self.dit)
            self.log_cfg(dispatch)
            return batch

        self.pipe.model_fn = dispatch
        try:
            result = self.run_root(batch, server_args)
        finally:
            self.pipe.model_fn = forward
            dispatch.finish()
        self.log_cfg(dispatch)
        return result

    @staticmethod
    def log_cfg(dispatch):
        worker_log.info(
            "X-Dub CFG rank=%d branch=%s steps=%d",
            dispatch.rank,
            ("negative", "reference", "reference_audio")[dispatch.rank],
            dispatch.steps,
        )

    def run_root(self, batch, server_args):
        from sglang.multimodal_gen.runtime.lipsync.video_utils import (
            save_video_with_audio,
        )
        from sglang.multimodal_gen.runtime.lipsync.sglang_io import (
            infer_clip,
            prepare_sample,
        )

        if "xdub_clip" in batch.extra:
            import torch

            from sglang.multimodal_gen.runtime.lipsync.sglang_io import (
                run_prepared_clip,
            )

            try:
                batch.extra["xdub_output"] = run_prepared_clip(
                    self.pipe,
                    batch.extra["xdub_clip"],
                    seed=batch.seed,
                    steps=batch.num_inference_steps,
                )
            except torch.cuda.OutOfMemoryError:
                worker_log.exception("X-Dub prepared clip ran out of GPU memory")
                batch.extra["xdub_error"] = "gpu_out_of_memory"
            return batch

        request = batch.extra["xdub"]
        output_dir = Path(server_args.output_path).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".xdub-", dir=output_dir) as temp_dir:
            sample = prepare_sample(
                request["video"],
                request["audio"],
                request["frames"],
                request["bbox"],
                Path(temp_dir) / "input.wav",
                track=request.get("track"),
            )
            frames, trace = infer_clip(
                self.pipe,
                sample,
                seed=batch.seed,
                steps=batch.num_inference_steps,
                ref_cfg=request["ref_cfg"],
                audio_cfg=request["audio_cfg"],
                trace=request["trace"],
            )
            mp4 = Path(
                save_video_with_audio(
                    frames,
                    sample.audio_path,
                    f"xdub-{uuid4().hex}",
                    temp_dir,
                    timeline=sample.timeline,
                )
            )
            result = output_dir / mp4.name
            if trace is not None:
                trace_file = mp4.with_suffix(".json")
                trace_file.write_text(json.dumps(trace), encoding="utf-8")
                trace_file.replace(result.with_suffix(".json"))
            mp4.replace(result)
        batch.extra["xdub_output"] = str(result)
        return batch


@dataclass
class XDubConfig(PipelineConfig):
    task_type: ModelTaskType = ModelTaskType.I2V


class XDubPipeline(ComposedPipelineBase):
    pipeline_name = "XDubPipeline"
    pipeline_config_cls = XDubConfig
    sampling_params_cls = SamplingParams
    _required_config_modules: ClassVar[list[str]] = []

    def load_modules(self, server_args, loaded_modules=None):
        import torch
        import torch.distributed as dist

        if (
            server_args.num_gpus not in (1, 3)
            or server_args.sp_degree != server_args.num_gpus
        ):
            raise ValueError(
                "X-Dub requires one GPU or three GPUs in one sequence-parallel group"
            )
        checkpoint = Path(server_args.model_path).resolve()
        if server_args.num_gpus == 1 or dist.get_rank() == 0:
            os.environ.setdefault("LIP_TALKNET_DIR", str(checkpoint.parent / "talknet"))
            from sglang.multimodal_gen.runtime.lipsync.engine import load_model

            return {"xdub": load_model(checkpoint)}

        from sglang.multimodal_gen.runtime.lipsync.diffsynth.models.model_loader import (
            ModelPool,
        )

        pool = ModelPool()
        config = pool.default_vram_config()
        config["computation_device"] = f"cuda:{torch.cuda.current_device()}"
        pool.auto_load_model(str(checkpoint), vram_config=config)
        return {"xdub_dit": pool.fetch_model("wan_video_dit")}

    def create_pipeline_stages(self, server_args):
        self.add_stage(XDubStage(self.get_module("xdub"), self.get_module("xdub_dit")))

    def forward(self, batch, server_args):
        result = super().forward(batch, server_args)
        if "xdub_detect" in result.extra:
            return DetectionOutput(
                detection=result.extra.get("detection"), metrics=result.metrics
            )
        path = result.extra.get("xdub_output")
        return OutputBatch(
            output_file_paths=[path] if path else None,
            metrics=result.metrics,
            error=result.extra.get("xdub_error"),
        )


EntryClass = XDubPipeline
