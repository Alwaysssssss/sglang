"""Opt-in tensorwise FP8 FFN for the L40S 14B inference bucket."""
from functools import cache

import torch
import torch.nn.functional as F


def quantize_tensor(x):
    scale = x.abs().amax().float().clamp_min(1e-12) / 448
    return (x / scale).to(torch.float8_e4m3fn), scale


def fp8_ffn(x, up_weight, up_scale, up_bias, down_weight, down_scale, down_bias):
    inp, scale = quantize_tensor(x.flatten(0, 1).contiguous())
    up = torch._scaled_mm(
        inp, up_weight, scale_a=scale, scale_b=up_scale, bias=up_bias, out_dtype=torch.bfloat16
    )
    act, scale = quantize_tensor(F.gelu(up, approximate="tanh"))
    down = torch._scaled_mm(
        act, down_weight, scale_a=scale, scale_b=down_scale, bias=down_bias, out_dtype=torch.bfloat16
    )
    return down.unsqueeze(0)


@cache
def compiled_ffn():
    return torch.compile(fp8_ffn, options={"triton.cudagraphs": False})


def prepare_ffn(ffn):
    # The two weights remain live for this block's chunks only. The layerwise
    # CPU master stays BF16, including for refit and precision fallback.
    up, down = ffn.net[0].proj, ffn.net[2]
    up_weight, up_scale = quantize_tensor(up.weight)
    down_weight, down_scale = quantize_tensor(down.weight)
    return compiled_ffn(), (up_weight.T, up_scale, up.bias, down_weight.T, down_scale, down.bias)
