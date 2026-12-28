# SPDX-License-Identifier: Apache-2.0
import torch
import torchvision.transforms.functional as F


def reduce_mask(mask: torch.Tensor, iter=1):
    if iter < 1:
        return mask

    for _ in range(iter):
        mask = torch.nn.functional.max_pool2d(mask, (3, 3), stride=1, padding=1)
    return mask


def concrete_mask_iter(mask: torch.Tensor, iter=1, ksize=7, sigma=0.8):
    if iter < 1:
        return mask

    for _ in range(iter):
        mask = F.gaussian_blur(
            mask,
            kernel_size=ksize,
            sigma=sigma,
        )
    return mask


def concrete_mask(ori_mask: torch.Tensor, ksize=3, sigma=0.8) -> torch.Tensor:
    if ori_mask.ndim == 4:
        ori_mask = ori_mask.unsqueeze(0)

    masks = []

    for i in range(ori_mask.size(0)):
        mask = ori_mask[i]
        mask_device, mask_dtype = mask.device, mask.dtype
        mask = (1.0 - mask).to(torch.float32)

        while True:
            if mask.min().item() > 0:
                break
            mask = F.gaussian_blur(
                mask,
                kernel_size=ksize,
                sigma=sigma,
            )
        masks.append((1.0 - mask).to(device=mask_device, dtype=mask_dtype))

    return torch.stack(masks)
