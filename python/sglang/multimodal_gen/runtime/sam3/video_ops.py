"""视频初始提示适配：概念框与实例框在这里明确走不同路径。"""

from __future__ import annotations

from typing import Any


def probe_video(path: str) -> dict:
    """只读取容器信息；不在这里循环解码整段视频。"""
    import math

    import cv2

    reader = cv2.VideoCapture(path)
    try:
        if not reader.isOpened():
            raise ValueError(f"无法打开视频：{path}")
        fps = float(reader.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("视频没有有效 FPS，当前脚本需要有时间基准的视频文件")
        return {
            "fps": fps,
            "width": int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        reader.release()


def read_frame(path: str, index: int) -> Any:
    """读取原始提示帧，用图片实例分割生成种子 mask。"""
    import cv2
    from PIL import Image

    reader = cv2.VideoCapture(path)
    try:
        if index:
            reader.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = reader.read()
        if not ok:
            raise ValueError(f"无法读取视频首帧：{path}")
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        reader.release()


def session_info(owner: Any, sid: str) -> dict:
    # 当前 start_session 只返回 session_id。把这一处版本相关的状态读取集中管理。
    state = owner.video_predictor._get_session(sid)["state"]
    return {
        "num_frames": state["num_frames"],
        "width": state["orig_width"],
        "height": state["orig_height"],
    }


def seed_concept(
    owner: Any, sid: str, prompt: dict, threshold: float, frame: int = 0
) -> None:
    request = {
        "type": "add_prompt",
        "session_id": sid,
        "frame_index": frame,
        "output_prob_thresh": threshold,
    }
    if prompt.get("text"):
        request["text"] = prompt["text"]
    if prompt.get("boxes"):
        # 视频概念入口用归一化 XYWH，图片概念入口用 CXCYWH，配置统一 XYXY。
        request["bounding_boxes"] = [
            [x0, y0, x1 - x0, y1 - y0]
            for x0, y0, x1, y1 in (b["box"] for b in prompt["boxes"])
        ]
        request["bounding_box_labels"] = [b["label"] for b in prompt["boxes"]]
    # 文本与全部概念框一次性提交。分别 add_prompt 会重置前一个概念任务。
    owner.video_predictor.handle_request(request)


def seed_instances(
    owner: Any,
    sid: str,
    path: str,
    objects: list[dict],
    multimask: bool = False,
    frame: int = 0,
) -> list[dict]:
    """在指定关键帧提交该帧的对象提示。

    点：原生 Tracker 点入口。
    mask：原生 add_mask。
    框/框+点：在提示帧做一次图片实例分割，再把 mask 送入 Tracker。
    这样实例框表示“此目标”，不会误走概念框的“寻找同类”语义。
    """
    import numpy as np
    from PIL import Image

    info = session_info(owner, sid)
    boxes = [obj for obj in objects if "box" in obj]
    generated = {}
    if boxes:
        result = owner.image_instances(read_frame(path, frame), boxes, multimask)
        generated = {
            int(oid): mask for oid, mask in zip(result["ids"], result["masks"])
        }
    seeds = []
    for obj in objects:
        oid = obj["id"]
        if oid in generated or "mask_path" in obj or "mask" in obj:
            if oid in generated:
                mask = generated[oid]
                method = "image_instance_to_mask"
            elif "mask" in obj:
                encoded = obj["mask"]
                if list(encoded["size"]) != [info["height"], info["width"]]:
                    raise ValueError("Seed RLE dimensions differ from video dimensions")
                from .outputs import decode_mask

                mask = decode_mask(encoded)
                method = "rle"
            else:
                with Image.open(obj["mask_path"]) as image:
                    # 只接收原始尺寸二值 mask；非零像素作为目标，0 作为背景。
                    pixels = np.asarray(image.convert("L"))
                    if not np.isin(pixels, [0, 1, 255]).all():
                        raise ValueError("初始化 mask 请使用 0/1 或 0/255 的二值 PNG")
                    mask = pixels > 0
                method = "binary_mask"
            if mask.shape != (info["height"], info["width"]):
                raise ValueError(f"对象 {oid} 的初始化 mask 必须与视频原始尺寸一致")
            owner.video_predictor.handle_request(
                {
                    "type": "add_mask",
                    "session_id": sid,
                    "frame_index": frame,
                    "obj_id": oid,
                    "mask": mask,
                }
            )
        else:
            method = "tracker_points"
            owner.video_predictor.handle_request(
                {
                    "type": "add_prompt",
                    "session_id": sid,
                    "frame_index": frame,
                    "obj_id": oid,
                    "points": obj["points"],
                    "point_labels": obj["point_labels"],
                    "rel_coordinates": True,
                }
            )
        seeds.append({"id": oid, "initialization_method": method})
    return seeds


def stream_request(sid: str, suite: str, target_frames: int, threshold: float) -> dict:
    return {
        "type": "propagate_in_video",
        "session_id": sid,
        "propagation_direction": "forward",
        "start_frame_index": 0,
        # 当前原生参数表示从 start 起的最大偏移，结束索引包含在内。
        "max_frame_num_to_track": target_frames - 1,
        "output_prob_thresh": threshold,
        # 实例任务明确沿已初始化的 ID 跟踪，不走“只取缓存”的传播分支。
        "force_tracker_propagation": suite == "video_instance",
        # 本版不做后续人工编辑，已经交付的结果可以从会话缓存中删除。
        "evict_cached_frame_outputs": True,
    }


def normalize_video_output(outputs: dict, width: int, height: int) -> dict:
    import numpy as np

    boxes = (
        np.asarray(outputs["out_boxes_xywh"], dtype=np.float32).reshape(-1, 4).copy()
    )
    # SAM3 视频返回归一化 XYWH；统一导出为原图像素 XYXY。
    boxes[:, 2:] += boxes[:, :2]
    boxes *= [width, height, width, height]
    return {
        "ids": np.asarray(outputs["out_obj_ids"], dtype=np.int64),
        "scores": np.asarray(outputs["out_probs"], dtype=np.float32),
        "boxes": boxes,
        "masks": np.asarray(outputs["out_binary_masks"], dtype=bool),
    }
