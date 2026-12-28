# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor


def calc_mean_std_mask_per_channel(feat: Tensor, mask: Tensor = None, eps=1e-8):
    """
    do per-channel
    Calculate mean and std for adaptive_instance_normalization.
    Args:
        feat (Tensor): 4D tensor.
        eps (float): A small value added to the variance to avoid
            divide-by-zero. Default: 1e-5.
    """
    size = feat.size()
    assert len(size) == 4, "The input feature should be 4D tensor."

    b, c = size[:2]

    if mask is None:
        feat_line = feat.contiguous().view(b, c, -1)
        feat_std = (feat_line.var(dim=2) + eps).sqrt().contiguous().view(b, c, 1, 1)
        feat_mean = feat_line.mean(dim=2).contiguous().view(b, c, 1, 1)
        return feat_mean, feat_std
    else:
        assert feat.shape == mask.shape, (
            f"mask({mask.shape}) and feat({feat.shape}) has different shape"
        )
        feat_line = feat.contiguous().view(b, c, -1)
        mask_line = mask.contiguous().view(b, c, -1).to(torch.bool)
        feat_mean = torch.zeros((b, c, 1, 1), device=feat.device, dtype=torch.float32)
        feat_std = torch.zeros((b, c, 1, 1), device=feat.device, dtype=torch.float32)
        for _b in range(b):
            for _c in range(c):
                line = feat_line[_b, _c, ...][mask_line[_b, _c, ...]]
                if len(line) < 1:
                    feat_std[_b, _c, 0, 0] = eps
                    feat_mean[_b, _c, 0, 0] = 0
                else:
                    feat_std[_b, _c, 0, 0] = (line.var(dim=0) + eps).sqrt()
                    feat_mean[_b, _c, 0, 0] = line.mean(dim=0)
        return feat_mean, feat_std


def calc_mean_std_mask_per_tensor(feat: Tensor, mask: Tensor = None, eps=1e-8):
    """
    do per-tensor

    Calculate mean and std for adaptive_instance_normalization.
    Args:
        feat (Tensor): 4D tensor.
        eps (float): A small value added to the variance to avoid
            divide-by-zero. Default: 1e-5.
    """
    size = feat.size()
    assert len(size) == 4, "The input feature should be 4D tensor."

    b, c = size[:2]

    if mask is None:
        feat_line = feat.contiguous().view(b, -1)
        feat_std = (
            (feat_line.var(dim=1) + eps)
            .sqrt()
            .contiguous()
            .view(b, 1, 1, 1)
            .expand((b, c, 1, 1))
        )
        feat_mean = (
            feat_line.mean(dim=1).contiguous().view(b, 1, 1, 1).expand((b, c, 1, 1))
        )
        return feat_mean, feat_std
    else:
        assert feat.shape == mask.shape, (
            f"mask({mask.shape}) and feat({feat.shape}) has different shape"
        )
        feat_line = feat.contiguous().view(b, -1)
        mask_line = mask.contiguous().view(b, -1).to(torch.bool)
        feat_mean = torch.zeros((b, 1, 1, 1), device=feat.device, dtype=torch.float32)
        feat_std = torch.zeros((b, 1, 1, 1), device=feat.device, dtype=torch.float32)
        for _b in range(b):
            line = feat_line[_b, ...][mask_line[_b, ...]]
            if len(line) < 1:
                feat_std[_b, 0, 0, 0] = eps
                feat_mean[_b, 0, 0, 0] = eps
            else:
                feat_std[_b, 0, 0, 0] = (line.var(dim=0) + eps).sqrt()
                feat_mean[_b, 0, 0, 0] = line.mean(dim=0)
        return feat_mean.expand((b, c, 1, 1)), feat_std.expand((b, c, 1, 1))


# yuv
@torch.no_grad()
def rgb2yuv(tensor: torch.Tensor) -> torch.Tensor:
    import kornia.color as kc

    return kc.rgb_to_yuv(tensor)


@torch.no_grad()
def yuv2rgb(tensor: torch.Tensor) -> torch.Tensor:
    import kornia.color as kc

    return kc.yuv_to_rgb(tensor)


# hsv
@torch.no_grad()
def rgb2hsv(tensor: torch.Tensor) -> torch.Tensor:
    import kornia.color as kc

    return kc.rgb_to_hsv(tensor)


@torch.no_grad()
def hsv2rgb(tensor: torch.Tensor) -> torch.Tensor:
    import kornia.color as kc

    return kc.hsv_to_rgb(tensor)


# hls
@torch.no_grad()
def rgb2hls(tensor: torch.Tensor) -> torch.Tensor:
    import kornia.color as kc

    return kc.rgb_to_hls(tensor)


@torch.no_grad()
def hls2rgb(tensor: torch.Tensor) -> torch.Tensor:
    import kornia.color as kc

    return kc.hls_to_rgb(tensor)


# lab
@torch.no_grad()
def rgb2lab(tensor: torch.Tensor) -> torch.Tensor:
    import kornia.color as kc

    return kc.rgb_to_lab(tensor)


@torch.no_grad()
def lab2rgb(tensor: torch.Tensor) -> torch.Tensor:
    import kornia.color as kc

    return kc.lab_to_rgb(tensor)


def adaptive_instance_normalization_mask(
    content_feat: Tensor,
    style_feat: Tensor,
    refer_mask: Tensor = None,
    valid_mask: Tensor = None,
    type="RGB",
    per_channel=True,
    gain=1.0,
    iter=1,
    esp=10e-8,
):
    """
    refer_mask: mean area you refer, then you know how to adjust valid_mask area

    valid_mask: mean the area you consider, None mean total image

    type:: ["RGB", "YUV", "HSV", "HLS", "LAB"]

    Adaptive instance normalization.

    Adjust the reference features to have the similar color and illuminations

    as those in the degradate features.

    Args:
        content_feat (Tensor): The reference feature.

        style_feat (Tensor): The degradate features.

        gain: mask-std = gain*refer_style_std*gen_content_mask_std/refer_content_std, mask-std = gain*refer_style_mean*gen_content_mask_mean/refer_content_mean

        iter: repeate-iter
    """
    if refer_mask is not None:
        refer_mask = refer_mask.expand_as(content_feat)
    if valid_mask is not None:
        valid_mask = valid_mask.expand_as(content_feat)

    dtype = content_feat.dtype
    content_feat = content_feat.to(torch.float32)
    style_feat = style_feat.to(torch.float32)

    if type == "YUV":
        content_feat = rgb2yuv(content_feat)
        style_feat = rgb2yuv(style_feat)
    elif type == "LAB":
        content_feat = rgb2lab(content_feat)
        style_feat = rgb2lab(style_feat)
    elif type == "HSV":
        content_feat = rgb2hsv(content_feat)
        style_feat = rgb2hsv(style_feat)
    elif type == "HLS":
        content_feat = rgb2hls(content_feat)
        style_feat = rgb2hls(style_feat)
    elif type == "RGB":
        pass

    calc_mean_std = None
    if per_channel:
        calc_mean_std = calc_mean_std_mask_per_channel
    else:
        calc_mean_std = calc_mean_std_mask_per_tensor

    size = content_feat.size()

    style_mean_refer, style_std_refer = calc_mean_std(style_feat, mask=refer_mask)
    for _ in range(iter):
        content_mean_refer, content_std_refer = calc_mean_std(
            content_feat, mask=refer_mask
        )
        content_mean, content_std = calc_mean_std(content_feat, mask=valid_mask)
        normalized_feat = (
            content_feat - content_mean.expand(size)
        ) / content_std.expand(size)

        new_mean, new_std = (
            (style_mean_refer + esp) * content_mean * gain / (content_mean_refer + esp),
            (style_std_refer + esp) * content_std * gain / (content_std_refer + esp),
        )

        content_feat = normalized_feat * new_std.expand(size) + new_mean.expand(size)

    result = content_feat
    if type == "YUV":
        result = yuv2rgb(result)
    elif type == "LAB":
        result = lab2rgb(result)
    elif type == "HSV":
        result = hsv2rgb(result)
    elif type == "HLS":
        result = hls2rgb(result)
    elif type == "RGB":
        pass
    return torch.clamp(result, 0, 1.0).to(dtype)
