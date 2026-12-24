"""Face detection/tracking adapter on top of TalkNet-ASD (S3FD + IoU tracks).

Public API (unchanged signatures, used by gradio_app.py):
  - prepare_face_selection_image(video_path)
  - process_video_with_face_tracking(video_path, selected_bbox, device)
  - draw_face_bboxes_on_frame(frame, bboxes, selected_idx, colors)

The heavy lifting lives in sglang.multimodal_gen.runtime.lipsync.speaker_detection (S3FD detection, IoU
tracking, active-speaker scoring). ArcFace/DWPose are gone.
"""

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sglang.multimodal_gen.runtime.lipsync.speaker_detection import (
    detect_faces as s3fd_detect_faces,
    get_s3fd,
    track_shot,
    _smooth_crop_boxes,
)

log = logging.getLogger(__name__)


def draw_face_bboxes_on_frame(
    frame: Image.Image,
    bboxes: List[List[int]],
    selected_idx: Optional[int] = None,
    colors: Optional[List[Tuple[int, int, int]]] = None,
) -> Image.Image:
    """Draw face bboxes on frame for visualization (unchanged behaviour)."""
    frame_copy = frame.copy()
    draw = ImageDraw.Draw(frame_copy)

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40
        )
    except OSError:
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 40
            )
        except OSError:
            font = ImageFont.load_default()

    if colors is None:
        colors = [(255, 0, 0) for _ in bboxes]

    for i, bbox in enumerate(bboxes):
        x1, y1, x2, y2 = bbox
        color = colors[i]
        if selected_idx is None or i == selected_idx:
            draw.rectangle([x1, y1, x2, y2], outline=color, width=6)
            text = str(i)
            text_bbox = draw.textbbox((x1 + 10, y1 + 10), text, font=font)
            draw.rectangle(text_bbox, fill=(0, 0, 0))
            draw.text((x1 + 10, y1 + 10), text, fill=(255, 255, 255), font=font)

    return frame_copy


def read_video_frames(video_path: str) -> list[np.ndarray]:
    """Read a video into a list of BGR frames."""
    from sglang.multimodal_gen.runtime.lipsync.timeline import read_video
    return read_video(video_path)[0]


def crop_face_from_frames(
    frames: List[Image.Image], bboxes: List[List[int]]
) -> List[Image.Image]:
    """Crop the face from each frame using the given bboxes, keeping the bbox size."""
    cropped_frames = []
    for frame, bbox in zip(frames, bboxes):
        w, h = frame.size
        x1 = max(0, min(int(bbox[0]), w - 1))
        y1 = max(0, min(int(bbox[1]), h - 1))
        x2 = max(x1 + 1, min(int(bbox[2]), w))
        y2 = max(y1 + 1, min(int(bbox[3]), h))
        cropped_frames.append(frame.crop((x1, y1, x2, y2)))
    return cropped_frames


def prepare_face_selection_image(
    video_path: str,
) -> Tuple[Image.Image, List[List[int]]]:
    """Detect faces on the first frame and draw their bboxes for user selection."""
    frames_bgr = read_video_frames(video_path)
    if not frames_bgr:
        raise ValueError(f"no frames in video: {video_path}")
    bboxes = s3fd_detect_faces(frames_bgr[0])
    log.info("Detected %d faces on the first frame", len(bboxes))
    annotated = draw_face_bboxes_on_frame(
        Image.fromarray(cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2RGB)), bboxes
    )
    return annotated, bboxes


def _select_track_bboxes(
    frames_bgr: list[np.ndarray], selected_bbox: List[int], device: str, frame_times
) -> List[List[int]]:
    """Per-frame bbox of the face nearest to ``selected_bbox``.

    S3FD runs on every frame, IoU tracking stitches detections into tracks
    (linear interpolation over gaps <= NUM_FAILED_DET frames), and the track
    whose box overlaps ``selected_bbox`` most wins. Its median-smoothed boxes
    (as used by TalkNet's own visualization/pipeline) are returned for every
    frame: frames outside the track's range repeat the first/last box.
    """
    detector = get_s3fd(device)
    frame_faces = []
    for idx, frame in enumerate(frames_bgr):
        dets = detector.detect_faces(frame)
        frame_faces.append([{"frame": idx, "bbox": det[:4].tolist()} for det in dets])

    tracks = track_shot(frame_faces, frame_times=frame_times)
    if tracks:
        # pick the track whose first box overlaps the seed box most
        best = max(tracks, key=lambda t: _iou_of(t["bbox"][0], selected_bbox))
        dets = _smooth_crop_boxes(best["bbox"], frame_times=np.asarray(frame_times)[best["frame"]])
        boxes = np.stack(
            [
                dets["x"] - dets["s"],
                dets["y"] - dets["s"],
                dets["x"] + dets["s"],
                dets["y"] + dets["s"],
            ],
            axis=1,
        )
        covered = set(best["frame"].tolist())
        per_frame = {int(f): boxes[i] for i, f in enumerate(best["frame"])}
        out, last = [], boxes[0]
        for idx in range(len(frames_bgr)):
            if idx in per_frame:
                last = per_frame[idx]
            out.append([int(round(v)) for v in last])
        log.info("Selected track covers %d/%d frames", len(covered), len(frames_bgr))
        return out

    # No long-enough track: per-frame nearest detection, carrying the last box.
    out, last = [], list(selected_bbox)
    for frame in frames_bgr:
        dets = detector.detect_faces(frame)
        best, best_iou = None, 0.0
        for det in dets:
            iou = _iou_of(det[:4].tolist(), selected_bbox)
            if iou > best_iou:
                best, best_iou = det[:4].tolist(), iou
        if best is not None and best_iou > 0.3:
            last = [int(round(v)) for v in best]
        out.append(list(last))
    return out


def _iou_of(box_a, box_b) -> float:
    x_a, y_a = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x_b, y_b = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, x_b - x_a) * max(0, y_b - y_a)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / float(area_a + area_b - inter)


def process_video_with_face_tracking(
    video_path: str,
    selected_bbox: List[int],
    device="cuda",
) -> Tuple[List[Image.Image], List[Image.Image], List[List[int]]]:
    """Process video with face tracking (S3FD + IoU track selection).

    Returns:
        raw_video: original frames (RGB PIL)
        face_video: face crops per frame (native bbox size)
        bboxes: bbox used for each frame
    """
    from sglang.multimodal_gen.runtime.lipsync.timeline import read_video
    frames_bgr, timeline = read_video(video_path)
    if not frames_bgr:
        raise ValueError(f"no frames in video: {video_path}")
    raw_video = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_bgr
    ]

    tracked_bboxes = _select_track_bboxes(frames_bgr, selected_bbox, device, timeline.times)
    face_video = crop_face_from_frames(raw_video, tracked_bboxes)
    return raw_video, face_video, tracked_bboxes
