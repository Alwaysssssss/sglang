# SPDX-License-Identifier: Apache-2.0
"""Native SGLang launch and offline execution, sharing the same pipeline."""

from pathlib import Path


def server_args(args):
    from sglang.multimodal_gen.configs.pipeline_configs.faceswap import (
        FaceSwapPipelineConfig,
    )
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    config = FaceSwapPipelineConfig(
        faceswap_root=str(args.faceswap_root.resolve(strict=True)),
        data_root=str(args.data_root.resolve(strict=True)),
        qwen_path=str(args.qwen_path.resolve(strict=True)),
        faceswap_lora=str(args.lora.resolve(strict=True)),
        reference=args.reference,
        preload=getattr(args, "preload", False),
        adaln=getattr(args, "adaln", True),
        precompute_head=getattr(args, "precompute_head", None),
        execution=getattr(args, "execution", {}),
    )
    return ServerArgs.from_kwargs(
        model_path=str(args.model_path.resolve(strict=True)),
        pipeline_class_name="MiniMaxH3FaceSwapPipeline",
        pipeline_config=config,
        host=getattr(args, "host", "127.0.0.1"),
        port=getattr(args, "port", 30000),
        num_gpus=1,
        output_path=str(args.output_root.resolve()),
        warmup_mode="off",
        # H3 handles block offload itself. A second offloader would evict
        # buffers while the prefetch stream still owns them.
        dit_cpu_offload=False,
        dit_layerwise_offload=False,
        text_encoder_cpu_offload=False,
        image_encoder_cpu_offload=False,
        vae_cpu_offload=False,
        enable_torch_compile=False,
    )


class OfflinePipeline:
    """Run the registered pipeline and its SyncExecutor without HTTP or ZMQ."""

    def __init__(self, args):
        from sglang.multimodal_gen.runtime.pipelines_core import build_pipeline
        from sglang.multimodal_gen.runtime.server_args import set_global_server_args

        self.args = server_args(args)
        set_global_server_args(self.args)
        self.pipeline = build_pipeline(self.args)
        self.root = Path(self.args.pipeline_config.data_root)

    def request(self, payload):
        return self.pipeline.engine.request(payload)

    def run(self, request, job_id, report):
        from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
        from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request

        params = SamplingParams.from_user_sampling_params_args(
            self.args.model_path,
            self.args,
            request_id=job_id,
            prompt="",
            video_input_path=str(request.video.relative_to(self.root)),
            head_image_path=str(request.head.relative_to(self.root)),
            swap_num_frames=request.num_frames,
            frame_strategy=request.frame_strategy,
            denoise_profile=request.denoise_profile,
            faster_steps=request.faster_steps,
            seed=request.seed,
            output_path=self.args.output_path,
            output_file_name="result.mp4",
            save_output=True,
            return_file_paths_only=True,
        )
        batch = prepare_request(self.args, params)
        result = self.pipeline.forward(batch, self.args)
        params.validate_video_final_outputs(result.output_file_paths, batch)
        return params.runtime_job.metrics

    def close(self):
        self.pipeline.engine.close()
