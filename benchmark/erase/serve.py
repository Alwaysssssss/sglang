# SPDX-License-Identifier: Apache-2.0
"""Launch SGLang Diffusion with the V3 erase pipeline."""

import os
from pathlib import Path


def server_args():
    from sglang.multimodal_gen.configs.pipeline_configs.erase import ErasePipelineConfig
    from sglang.multimodal_gen.registry import get_pipeline_class
    from sglang.multimodal_gen.runtime.erase import DMD_MODELS
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    # Resolve the explicit pipeline before serving the first /generate request.
    pipeline_name = "VideoErasePipeline"
    if get_pipeline_class(pipeline_name) is None:
        raise RuntimeError(f"Pipeline not registered: {pipeline_name}")
    version = os.getenv("MODEL_VERSION", "wan2.2")
    dmd = version in DMD_MODELS
    cfg = ErasePipelineConfig(
        config_dir=os.getenv("ERASE_CONFIG_DIR", "/etc/sglang/erase"),
        model_version=version,
        world_size=int(os.getenv("ERASE_WORLD_SIZE", "1" if dmd else "2")),
        master_port=int(os.getenv("MASTER_PORT", "22500")),
        steps=int(os.getenv("NUM_INFERENCE_STEPS", "4" if dmd else "50")),
        service_seed=int(os.getenv("SEED", "24" if dmd else "42")),
        archive_root=os.getenv("ERASE_ARCHIVE", ""),
    )
    devices = os.getenv("CUDA_VISIBLE_DEVICES") or ",".join(
        map(str, range(cfg.world_size))
    )
    os.environ["ERASE_DEVICES"] = devices
    return ServerArgs(
        model_path=str(Path(os.getenv("WEIGHT_FOLD", "/weights")).resolve(strict=True)),
        pipeline_class_name=pipeline_name,
        pipeline_config=cfg,
        host="0.0.0.0",
        port=int(os.getenv("SERVICE_PORT", "7785")),
        num_gpus=1,
        output_path=os.getenv("OUTPUT_ROOT", "/results"),
        warmup_mode="off",
        dit_cpu_offload=False,
        dit_layerwise_offload=False,
        text_encoder_cpu_offload=False,
        image_encoder_cpu_offload=False,
        vae_cpu_offload=False,
        enable_torch_compile=False,
    )


if __name__ == "__main__":
    from sglang.multimodal_gen.runtime.launch_server import launch_server

    launch_server(server_args())
