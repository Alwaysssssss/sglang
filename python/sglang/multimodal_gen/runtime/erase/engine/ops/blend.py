# SPDX-License-Identifier: Apache-2.0
import math

import torch


def tensors_blend(
    tensor1: torch.Tensor,
    tensor2: torch.Tensor,
    mode: str = "cosine",
    dim: int = 0,
) -> torch.Tensor:
    """
    blend tensors with weight

    :type tensor1: torch.Tensor
    :type tensor2: torch.Tensor
    :param mode: "before" | "after"  | "cosine" | "linear" | "sigmoid" | f"value:{float}"
    :type mode: str
    :param dim: dim to blend
    :type dim: int
    :return: blend tensor
    :rtype: Tensor
    """
    assert tensor1.shape == tensor2.shape, "tensors must have same shape"

    mode = mode.strip().lower()
    if mode == "before":
        return tensor1
    elif mode == "after":
        return tensor2

    dim_size = tensor1.size(dim)
    assert (
        dim_size > 1
        and tensor1.device == tensor2.device
        and tensor1.dtype == tensor2.dtype
    ), f"dim size must >1 for mode={mode}"

    weights = None
    device = tensor1.device
    dtype = tensor1.dtype
    if mode == "cosine":
        weights = torch.cos(torch.linspace(0, math.pi / 2, dim_size, device=device))
    elif mode == "linear":
        weights = torch.linspace(1, 0, dim_size, device=device)
    elif mode == "sigmoid":
        weights = torch.sigmoid(torch.linspace(6, -6, dim_size, device=device))
    elif mode.strip().lower().startswith("value:"):
        ratio = float(mode[6:].strip())
        assert isinstance(ratio, (float, int)) and (ratio >= 0) and (ratio <= 1), (
            f"{ratio} unsupport, must 0~1.0"
        )
        weights = torch.ones(size=(dim_size,), device=device) * ratio
    else:
        raise ValueError(
            f"unsupport tensors_blend mode={mode}, dim={dim}, shape={tensor1.shape}|{tensor2.shape}"
        )

    shape = [1 if d != dim else -1 for d in range(tensor1.ndim)]
    weights = weights.view(size=shape)

    blended_tensor = weights * tensor1 + (1 - weights) * tensor2

    return blended_tensor.to(dtype=dtype, device=device)
