"""Stable Python facade: every request enters DiffGenerator's scheduler/worker."""

from pathlib import Path

from sglang.multimodal_gen import DiffGenerator
from sglang.multimodal_gen.configs.pipeline_configs.wan21_vsr import (
    Wan21VSRPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.wan21_vsr import Wan21VSRSamplingParams
from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
from sglang.multimodal_gen.runtime.server_args import Backend, ServerArgs


def make_server_args(model_path, config, output_path="outputs", **kwargs):
    options = dict(
        vae_cpu_offload=False,
        dit_cpu_offload=False,
        dit_layerwise_offload=True,
        dit_offload_prefetch_size=1,
        text_encoder_cpu_offload=False,
        image_encoder_cpu_offload=False,
    )
    options.update(kwargs)
    return ServerArgs.from_kwargs(
        model_path=model_path,
        pipeline_class_name="Wan21VSRPipeline",
        pipeline_config=config,
        backend=Backend.SGLANG,
        num_gpus=1,
        output_path=output_path,
        **options,
    )


class Wan21VSR:
    def __init__(
        self,
        model_path,
        config: Wan21VSRPipelineConfig,
        output_path="outputs",
        **kwargs,
    ):
        args = make_server_args(model_path, config, output_path, **kwargs)
        self.generator = DiffGenerator.from_pretrained(
            model_path=model_path, server_args=args, local_mode=True
        )

    def restore(self, input_path, output_path, *, output_format="source", **kwargs):
        output_path = Path(output_path).resolve()
        if output_path.is_dir():
            output_path = output_path / Path(input_path).name
        params = Wan21VSRSamplingParams.from_user_kwargs(
            self.generator.server_args,
            video_input_path=str(Path(input_path).resolve()),
            output_path=str(output_path.parent),
            output_file_name=output_path.name,
            output_format=output_format,
            **kwargs,
        )
        request = prepare_request(
            server_args=self.generator.server_args, sampling_params=params
        )
        result = self.generator._send_to_scheduler_and_wait_for_response([request])
        if result.error:
            raise RuntimeError(str(result.error))
        if not result.output_file_paths:
            raise RuntimeError("Wan21 VSR returned no completed file")
        return result.output_file_paths[0]

    def close(self):
        self.generator.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
