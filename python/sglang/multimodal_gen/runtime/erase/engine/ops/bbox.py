# SPDX-License-Identifier: Apache-2.0
import math

import torch


def align(value: int, align: int) -> int:
    return int(math.ceil(value / align) * align)


def check_max(side: int, max_side: int, align: int, force_align: bool) -> bool:
    max_side = max_side if not align else (max_side // align * align)
    return side >= max_side


def scale_and_align_bbox(
    bbox: tuple[int],
    video_width: int,
    video_height: int,
    min_pixels: int = 256 * 256,
    max_pixels: int = 1920 * 1088,
    scale_ratio: float = 1.0,
    align_width: int = 32,
    align_height: int = 32,
    force_align: bool = True,
) -> tuple[int] | None:
    """
    :param bbox: (x,y,w,h)
    :type bbox: tuple[int]
    :return: (x,y,w,h)
    :rtype: tuple[int] | None
    """

    x1, y1, width, height = bbox
    x2, y2 = x1 + width, y1 + height

    if max_pixels <= 0:
        max_pixels = float("inf")

    assert width * height <= max_pixels, (
        f"base bbox size out of size, width{width}*height{height} need small than {max_pixels}"
    )

    current_scale_ratio = 1.0
    last_resolution = (1.0, width, height)
    while True:
        target_w, target_h = (
            round(width * current_scale_ratio),
            round(height * current_scale_ratio),
        )
        target_w = min(
            target_w,
            (
                video_width
                if not force_align
                else video_width // align_width * align_width
            ),
        )
        target_h = min(
            target_h,
            (
                video_height
                if not force_align
                else video_height // align_height * align_height
            ),
        )
        target_w, target_h = align(target_w, align_width), align(target_h, align_height)
        if target_w * target_h > max_pixels:
            if current_scale_ratio > 1.0:
                # meet max, use last valid bbox
                print(
                    f"warning: scale {width}x{height} to {target_w}x{target_h} with ratio={current_scale_ratio} is max than {max_pixels}, use scale_ratio={last_resolution[0]} instead"
                )
                current_scale_ratio, target_w, target_h = last_resolution
                break
            else:
                raise ValueError(
                    f"scale {width}x{height} to {target_w}x{target_h} is max than {max_pixels}, not support, scale_ratio={current_scale_ratio}"
                )

        if target_w * target_h >= min_pixels and current_scale_ratio >= scale_ratio:
            break

        # scale box
        w_max = check_max(target_w, video_width, align_width, force_align=force_align)
        h_max = check_max(target_h, video_height, align_height, force_align=force_align)
        if w_max and h_max:
            break
        elif w_max:
            new_scale_ratio = (target_h + align_height) / height
        elif h_max:
            new_scale_ratio = (target_w + align_width) / width
        else:
            new_scale_ratio = min(
                (target_w + align_width) / width, (target_h + align_height) / height
            )

        assert new_scale_ratio > current_scale_ratio, "bad bbox compute"
        last_resolution = (current_scale_ratio, target_w, target_h)
        current_scale_ratio = new_scale_ratio

    target_w = min(target_w, video_width)
    target_h = min(target_h, video_height)

    # final bbox
    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
    new_x1 = min(max(0, center_x - target_w // 2), video_width - target_w)
    new_y1 = min(max(0, center_y - target_h // 2), video_height - target_h)
    new_x2 = max(min(new_x1 + target_w, video_width), target_w)
    new_y2 = max(min(new_y1 + target_h, video_height), target_h)
    final_box = (new_x1, new_y1, new_x2 - new_x1, new_y2 - new_y1)

    return final_box


def scale_and_align_bbox_(
    bbox: tuple[int],
    video_width: int,
    video_height: int,
    min_pixels: int = 256 * 256,
    max_pixels: int = 1920 * 1088,
    scale_ratio: float = 1.0,
    align_width: int = 32,
    align_height: int = 32,
    force_align: bool = True,
) -> tuple[int] | None:
    """
    :param bbox: (x,y,w,h)
    :type bbox: tuple[int]
    :return: (x,y,w,h)
    :rtype: tuple[int] | None
    """

    x1, y1, width, height = bbox
    x2, y2 = x1 + width, y1 + height

    assert width * height <= max_pixels or max_pixels <= 0, (
        f"base bbox size out of size, width*height need small than {max_pixels}"
    )

    bbox_pixels = width * height
    min_scale_ratio = (
        max(math.sqrt(min_pixels / bbox_pixels), 1.0) if min_pixels > 0 else 1.0
    )
    max_scale_ratio = (
        max(math.sqrt(max_pixels / bbox_pixels), min_scale_ratio)
        if max_pixels > 0
        else float("inf")
    )

    if width <= 0 or height <= 0:
        return None

    if scale_ratio >= 1.0:
        new_scale_ratio = max(min_scale_ratio, min(scale_ratio, max_scale_ratio))
        target_w = min(math.ceil(width * new_scale_ratio), video_width)
        target_h = min(math.ceil(height * new_scale_ratio), video_height)
    elif scale_ratio < 0:
        if (video_width / width) < (video_height / height):
            target_w = video_width
            target_h = max_pixels // target_w
        else:
            target_h = video_height
            target_w = max_pixels // target_h
    else:
        raise ValueError("scale ratio not support 0~1.0")

    target_w = align(target_w, align_width)
    target_h = align(target_h, align_height)

    # try to smaller
    if target_w > target_h:
        target_w = max(
            min(target_w, align(min_pixels / target_h, align_width)),
            min(align(width * scale_ratio, align_width), align(width, align_width)),
        )
    else:
        target_h = max(
            min(target_h, align(min_pixels / target_w, align_height)),
            min(align(height * scale_ratio, align_height), align(height, align_height)),
        )

    assert target_w * target_h <= max_pixels or max_pixels <= 0, (
        f"base bbox size out of size, ({width}*{scale_ratio}->{target_w})x({height}*{scale_ratio}->{target_h}) need <= {max_pixels}"
    )

    # no large than video and ensure align
    if force_align:
        target_w = min(target_w, video_width // align_width * align_width)
        target_h = min(target_h, video_height // align_height * align_height)
    else:
        target_w = min(target_w, video_width)
        target_h = min(target_h, video_height)

    # final bbox
    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
    new_x1 = min(max(0, center_x - target_w // 2), video_width - target_w)
    new_y1 = min(max(0, center_y - target_h // 2), video_height - target_h)
    new_x2 = max(min(new_x1 + target_w, video_width), target_w)
    new_y2 = max(min(new_y1 + target_h, video_height), target_h)
    final_box = (new_x1, new_y1, new_x2 - new_x1, new_y2 - new_y1)

    return final_box


def get_max_bbox(
    bboxes: torch.Tensor,
) -> tuple[int]:
    """
    :param bboxes: (B,4) with (x0,y0,x1,y1)
    :type bboxes: torch.Tensor
    :return: (x,y,w,h)
    :rtype: tuple[int]
    """

    valid_bboxs = bboxes[torch.any(bboxes > 0, dim=-1)]
    if valid_bboxs.size(0) < 1:
        # no valid frame
        return None

    _min_ = valid_bboxs.min(dim=0)[0]
    _max_ = valid_bboxs.max(dim=0)[0]
    max_bbox = (
        int(_min_[0]),  # x
        int(_min_[1]),  # y
        int(_max_[2]) - int(_min_[0]),  # w
        int(_max_[3]) - int(_min_[1]),  # h
    )
    if max_bbox[2] <= 0 or max_bbox[3] <= 0:
        return None
    return max_bbox
