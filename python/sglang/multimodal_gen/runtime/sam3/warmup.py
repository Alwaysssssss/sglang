"""使用专用小样本预热；与正式输入、输出目录和正式任务 session 分离。"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any


def _sample_image() -> Any:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (320, 192), (80, 90, 105))
    ImageDraw.Draw(image).rectangle((80, 35, 225, 170), fill=(220, 100, 60))
    return image


def _sample_video(path: Path) -> None:
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (320, 192))
    if not writer.isOpened():
        raise RuntimeError("无法创建预热视频，请确认 OpenCV 的 mp4v 编码器可用")
    try:
        # 概念路径有启动缓冲，32 帧用于覆盖实际传播与输出，不只跑首帧。
        rgb = np.asarray(_sample_image())
        for _ in range(32):
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def warm_up_suite(owner: Any, suite: str) -> None:
    """由 RuntimeOwner 去重调用；此函数不会在模块导入时自行运行。"""
    import numpy as np
    from PIL import Image

    from .video_ops import seed_concept, seed_instances, stream_request

    image = _sample_image()
    prompt = {"text": "object", "boxes": [{"box": [0.25, 0.18, 0.71, 0.9], "label": 1}]}
    instance = {
        "id": 1,
        "box": [0.25, 0.18, 0.71, 0.9],
        "points": [[0.45, 0.5], [0.05, 0.05]],
        "point_labels": [1, 0],
    }
    if suite == "image_concept":
        owner.image_concept(image, prompt)
        return
    if suite == "image_instance":
        owner.image_instances(image, [instance])
        return
    with tempfile.TemporaryDirectory(prefix="sam3_business_warmup_") as directory:
        path = Path(directory) / "warmup.mp4"
        _sample_video(path)
        with owner.video_session(str(path)) as sid:
            if suite == "video_concept":
                seed_concept(owner, sid, prompt, 0.5)
            else:
                # 图片实例的框+点计算单独预热；Tracker 用确切种子 mask，
                # 不要求合成图像先检测出一个特定语义对象。
                owner.image_instances(image, [instance])
                mask = np.zeros((192, 320), dtype=np.uint8)
                mask[35:170, 80:225] = 255
                mask_path = Path(directory) / "seed.png"
                Image.fromarray(mask).save(mask_path)
                # 覆盖原生点和 mask 初始化；框转 mask 使用的图片路径已预热。
                objects = [
                    {"id": 1, "mask_path": str(mask_path)},
                    {"id": 2, "points": [[0.45, 0.5]], "point_labels": [1]},
                ]
                seed_instances(owner, sid, str(path), objects)
            iterator = owner.video_predictor.handle_stream_request(
                stream_request(sid, suite, 32, 0.5)
            )
            try:
                for _ in iterator:
                    pass  # 预热不导出结果，也不把合成图像的检测质量当业务结论。
            finally:
                iterator.close()
        if suite == "video_concept":
            # 合成图像可能没有概念检测结果，再用确定的 mask 覆盖记忆传播计算。
            # 仍复用同一视频模型，使用独立 session，避免把种子混入概念任务。
            with owner.video_session(str(path)) as sid:
                mask = np.zeros((192, 320), dtype=bool)
                mask[35:170, 80:225] = True
                owner.video_predictor.handle_request(
                    {
                        "type": "add_mask",
                        "session_id": sid,
                        "frame_index": 0,
                        "obj_id": 1,
                        "mask": mask,
                    }
                )
                iterator = owner.video_predictor.handle_stream_request(
                    stream_request(sid, "video_instance", 32, 0.5)
                )
                try:
                    for _ in iterator:
                        pass
                finally:
                    iterator.close()
