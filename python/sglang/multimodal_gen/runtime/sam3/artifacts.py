"""逐条保存业务输出。视频结果边生成边写，不在 Python 列表中堆积全部 mask。"""

from __future__ import annotations

from os import PathLike, fspath
from typing import Any, BinaryIO
from zipfile import ZIP_DEFLATED, ZipFile


def validate_result(result: dict, height: int, width: int) -> None:
    import numpy as np

    masks = np.asarray(result["masks"], dtype=bool)
    ids = np.asarray(result["ids"]).reshape(-1)
    if masks.ndim != 3 or masks.shape[0] != len(ids):
        raise ValueError(f"输出维度应为 KxHxW，且 K 等于对象 ID 数；实际 {masks.shape}")
    if masks.shape[1:] != (height, width):
        raise ValueError("SAM3 returned masks with the wrong spatial dimensions")
    if len(set(map(int, ids))) != len(ids):
        raise ValueError("同一帧出现重复对象 ID")
    scores = np.asarray(result["scores"]).reshape(-1)
    boxes = np.asarray(result["boxes"]).reshape(-1, 4)
    if len(scores) != len(ids) or len(boxes) != len(ids):
        raise ValueError("mask、框、分数和对象 ID 的数量不一致")
    if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
        raise ValueError("模型输出含非有限分数或坐标")


def save_arrays(path: str | PathLike[str] | BinaryIO, result: dict) -> None:
    import numpy as np

    if isinstance(path, (str, PathLike)):
        path = fspath(path)
        if not path.endswith(".npz"):
            path += ".npz"
    arrays = {
        "masks": result["masks"],
        "ids": result["ids"],
        "boxes_xyxy_pixels": result["boxes"],
        "scores": result["scores"],
    }
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for name, values in arrays.items():
            with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                np.save(member, values)


def overlay_rgb(image: Any, result: dict) -> Any:
    """按对象 ID 固定颜色；视频相同对象跨帧使用同一颜色。"""
    import numpy as np
    from PIL import Image, ImageDraw

    rgb = np.array(image.convert("RGB"), copy=True)
    colors = [
        (255, 80, 80),
        (60, 220, 100),
        (70, 130, 255),
        (250, 200, 50),
        (210, 70, 240),
        (50, 220, 220),
    ]
    for oid, mask in zip(result["ids"], result["masks"]):
        color = np.asarray(colors[(int(oid) - 1) % len(colors)])
        mask = np.asarray(mask, dtype=bool)
        rgb[mask] = (rgb[mask] * 0.6 + color * 0.4).astype(np.uint8)
    rendered = Image.fromarray(rgb)
    draw = ImageDraw.Draw(rendered)
    for oid, box in zip(result["ids"], result["boxes"]):
        color = colors[(int(oid) - 1) % len(colors)]
        x0, y0, x1, y1 = map(float, box)
        if x1 > x0 and y1 > y0:
            draw.rectangle((x0, y0, x1, y1), outline=color, width=2)
            draw.text((x0 + 3, y0 + 3), f"id={int(oid)}", fill=color)
    return rendered
