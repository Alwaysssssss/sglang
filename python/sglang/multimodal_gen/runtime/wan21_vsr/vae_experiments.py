"""Worker-local Wan2.1 VAE experiments. Configure once after loading the model."""

import os
from functools import wraps

import torch

from .autoencoder_kl_wan import WanCausalConv3d


def _count_compiled_decoder_call(module, args, output):
    # This hook runs after the compiled forward, outside the Dynamo graph.
    module.vsr_compiled_calls += 1


def configure_vae_experiments(vae, options=None):
    if options is None:
        options = os.getenv("SGLANG_WAN21_VSR_VAE_EXPERIMENT", "")
    enabled = set(filter(None, options.split(",")))
    unknown = enabled - {
        "decoder_layout", "decoder_benchmark", "decoder_compile", "decoder_pad",
        "stream_blend", "hot_tile", "encoder_compile", "mean_only", "terminal_history", "reuse_history",
    }
    if unknown:
        raise ValueError(f"Unknown Wan21 VAE experiments: {sorted(unknown)}")
    if ("decoder_benchmark" in enabled and os.getenv("SGLANG_WAN21_VSR_VAE_DEVICE") is not None
            and os.getenv("SGLANG_WAN21_VSR_STAGE_OVERLAP") == "1"):
        # cuDNN benchmark is process-wide. A concurrent DiT patch convolution
        # on the other device would observe the decoder's search setting.
        raise ValueError("decoder_benchmark requires serial stage execution")
    if "decoder_layout" in enabled:
        torch.nn.utils.convert_conv3d_weight_memory_format(vae.decoder, torch.channels_last_3d)
    if "decoder_pad" in enabled:
        for module in vae.decoder.modules():
            if isinstance(module, WanCausalConv3d):
                w, _, h, _, t, _ = module._padding
                # H/W are symmetric zero padding; only the causal time prefix
                # and its optional history remain explicit.
                module.padding = (0, h, w)
                module._padding = (0, 0, 0, 0, t, 0)
                module.implicit_spatial_padding = True
    for name in ("encoder", "decoder"):
        if name + "_compile" in enabled:
            module = getattr(vae, name)
            module.forward = torch.compile(
                module.forward, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
            if name == "decoder" and hasattr(module.forward, "_torchdynamo_orig_callable"):
                module.vsr_compiled_calls = 0
                module.register_forward_hook(_count_compiled_decoder_call)
    if "decoder_benchmark" in enabled:
        forward = vae.decoder.forward

        @wraps(forward)
        def searched(*args, **kwargs):
            previous = torch.backends.cudnn.benchmark
            try:
                torch.backends.cudnn.benchmark = True
                return forward(*args, **kwargs)
            finally:
                torch.backends.cudnn.benchmark = previous

        vae.decoder.forward = searched
    vae.vsr_stream_blend = "stream_blend" in enabled
    vae.vsr_hot_tile = "hot_tile" in enabled
    vae.vsr_mean_only = "mean_only" in enabled
    vae.vsr_terminal_history = "terminal_history" in enabled
    vae.vsr_reuse_history = "reuse_history" in enabled
