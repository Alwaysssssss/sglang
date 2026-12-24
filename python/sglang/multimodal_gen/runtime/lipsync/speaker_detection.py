"""TalkNet-ASD based face detection, tracking and active-speaker scoring.

Replaces the previous dwpose/ArcFace pipeline. The pipeline mirrors
TalkNet-ASD's demoTalkNet.py for a single-shot video (scene detection is
skipped — inputs are single-shot clips):

1. S3FD face detection on every frame (conf 0.9, scale 0.25)
2. IoU > 0.5 face tracking with linear interpolation over short gaps
3. 224x224 face crops + MFCC -> TalkNet multi-duration active-speaker scores

Weights live under ``$LIP_TALKNET_DIR`` or ``$LIP_CHECKPOINTS_DIR/talknet``;
missing files are downloaded via gdown so a pre-provisioned directory skips
all network access.
"""

import logging
import os
from pathlib import Path

import cv2
import numpy as np
import python_speech_features
import torch
from scipy.io import wavfile

from sglang.multimodal_gen.runtime.lipsync.talknet.s3fd import S3FD
from sglang.multimodal_gen.runtime.lipsync.talknet.talknet import talkNet

log = logging.getLogger(__name__)

S3FD_WEIGHT_NAME = "sfd_face.pth"
TALKNET_WEIGHT_NAME = "pretrain_TalkSet.model"
S3FD_GDOWN_ID = "1KafnHz7ccT-3IyddBsL5yi2xGtxAKypt"
TALKNET_GDOWN_ID = "1AbN9fCf9IexMxEKXLQY2KYBlb-IhSEea"

# Demo defaults (demoTalkNet.py)
FACEDET_CONF_TH = 0.9
FACEDET_SCALE = 0.25
IOU_THRES = 0.5
MAX_DETECTION_GAP_SECONDS = 0.4
MIN_TRACK_SECONDS = 0.4
SMOOTH_WINDOW_SECONDS = 0.52
MIN_FACE_SIZE = 1
CROP_SCALE = 0.40
SCORE_DURATION_SET = (1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6)

_S3FD_DETECTOR = None
_TALKNET_ASD = None
_S3FD_DEVICE = None
_TALKNET_DEVICE = None


def talknet_weights_dir() -> Path:
    """Locate (and create) the TalkNet weights directory."""
    directory = os.environ.get("LIP_TALKNET_DIR")
    if directory:
        path = Path(directory)
    else:
        path = Path(os.environ.get("LIP_CHECKPOINTS_DIR", "checkpoints")) / "talknet"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _ensure_weight(path: Path, gdown_id: str) -> Path:
    if not path.is_file():
        import gdown

        log.info("Downloading TalkNet weight %s (gdown id %s)", path.name, gdown_id)
        gdown.download(id=gdown_id, output=str(path), quiet=False)
    if not path.is_file():
        raise FileNotFoundError(f"TalkNet weight missing and download failed: {path}")
    return path


def get_s3fd(device="cuda") -> S3FD:
    """Process-wide S3FD detector singleton (one instance per device)."""
    global _S3FD_DETECTOR, _S3FD_DEVICE
    if _S3FD_DETECTOR is None or _S3FD_DEVICE != device:
        weight = _ensure_weight(talknet_weights_dir() / S3FD_WEIGHT_NAME, S3FD_GDOWN_ID)
        _S3FD_DETECTOR = S3FD(device=device, weight_path=str(weight))
        _S3FD_DEVICE = device
    return _S3FD_DETECTOR


def get_talknet(device="cuda") -> talkNet:
    """Process-wide TalkNet ASD model singleton (one instance per device)."""
    global _TALKNET_ASD, _TALKNET_DEVICE
    if _TALKNET_ASD is None or _TALKNET_DEVICE != device:
        weight = _ensure_weight(
            talknet_weights_dir() / TALKNET_WEIGHT_NAME, TALKNET_GDOWN_ID
        )
        detector = talkNet(device=device)
        detector.loadParameters(str(weight))
        detector.eval()
        _TALKNET_ASD = detector
        _TALKNET_DEVICE = device
    return _TALKNET_ASD


def detect_faces(frame_bgr: np.ndarray, device="cuda") -> list[list[int]]:
    """Detect faces in one BGR frame; returns [[x1, y1, x2, y2], ...]."""
    dets = get_s3fd(device).detect_faces(
        frame_bgr, conf_th=FACEDET_CONF_TH, scales=[FACEDET_SCALE]
    )
    height, width = frame_bgr.shape[:2]
    boxes = []
    for det in dets:
        x1, y1, x2, y2 = (int(round(v)) for v in det[:4])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width - 1, x2), min(height - 1, y2)
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return boxes


def _iou(box_a, box_b) -> float:
    x_a, y_a = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x_b, y_b = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, x_b - x_a) * max(0, y_b - y_a)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / float(area_a + area_b - inter)


def _frame_times(values, count):
    times = np.asarray(values, dtype=np.float64)
    if (times.shape != (count,) or not np.all(np.isfinite(times))
            or np.any(times < 0) or np.any(np.diff(times) <= 0)):
        raise ValueError("frame_times must contain one strictly increasing finite time per frame")
    return times


def track_shot(frame_faces: list[list[dict]], frame_times) -> list[dict]:
    """IoU-based face tracking (port of demoTalkNet.track_shot).

    ``frame_faces[frame]`` is a list of ``{"frame": int, "bbox": [x1,y1,x2,y2]}``.
    Returns tracks ``{"frame": np.ndarray, "bbox": (N, 4) interpolated}``.
    """
    times = _frame_times(frame_times, len(frame_faces))
    tracks = []
    frame_faces = [list(faces) for faces in frame_faces]  # mutate our own copies
    while True:
        track = []
        for faces in frame_faces:
            for face in faces:
                if not track:
                    track.append(face)
                    faces.remove(face)
                elif times[face["frame"]] - times[track[-1]["frame"]] <= MAX_DETECTION_GAP_SECONDS + 1e-9:
                    if _iou(face["bbox"], track[-1]["bbox"]) > IOU_THRES:
                        track.append(face)
                        faces.remove(face)
                        continue
                else:
                    break
        if not track:
            break
        if times[track[-1]["frame"]] - times[track[0]["frame"]] < MIN_TRACK_SECONDS - 1e-9:
            continue
        frame_num = np.array([f["frame"] for f in track])
        bboxes = np.array([f["bbox"] for f in track], dtype=np.float64)
        frame_i = np.arange(frame_num[0], frame_num[-1] + 1)
        interpolated = np.stack(
            [np.interp(times[frame_i], times[frame_num], bboxes[:, j]) for j in range(4)], axis=1
        )
        mean_w = np.mean(interpolated[:, 2] - interpolated[:, 0])
        mean_h = np.mean(interpolated[:, 3] - interpolated[:, 1])
        if max(mean_w, mean_h) > MIN_FACE_SIZE:
            tracks.append({"frame": frame_i, "bbox": interpolated})
    return tracks


def _smooth_crop_boxes(track_bboxes: np.ndarray, frame_times) -> dict:
    """Median crop centers/sizes within a centered 0.52-second window."""
    times = _frame_times(frame_times, len(track_bboxes))
    dets = {"x": [], "y": [], "s": []}
    for det in track_bboxes:
        dets["s"].append(max(det[3] - det[1], det[2] - det[0]) / 2)
        dets["y"].append((det[1] + det[3]) / 2)
        dets["x"].append((det[0] + det[2]) / 2)
    left = np.searchsorted(times, times - SMOOTH_WINDOW_SECONDS / 2, side="left")
    right = np.searchsorted(times, times + SMOOTH_WINDOW_SECONDS / 2, side="right")
    for key in ("s", "y", "x"):
        values = np.asarray(dets[key])
        dets[key] = np.array([np.median(values[a:b]) for a, b in zip(left, right)])
    return dets


def _crop_face(
    frame_bgr: np.ndarray, det: dict, crop_scale: float = CROP_SCALE
) -> np.ndarray:
    """112x112 grayscale TalkNet input crop from a full frame."""
    bs = det["s"]
    bsi = int(bs * (1 + 2 * crop_scale))
    padded = np.pad(
        frame_bgr,
        ((bsi, bsi), (bsi, bsi), (0, 0)),
        "constant",
        constant_values=(110, 110),
    )
    my, mx = det["y"] + bsi, det["x"] + bsi
    face = padded[
        int(my - bs) : int(my + bs * (1 + crop_scale)),
        int(mx - bs * (1 + crop_scale)) : int(mx + bs * (1 + crop_scale)),
    ]
    face = cv2.resize(face, (224, 224))
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    return gray[56:168, 56:168]


def _score_track(
    pipe,
    audio: np.ndarray,
    frames_bgr: list[np.ndarray],
    dets: dict,
    track_frames: np.ndarray,
    frame_times,
    frame_durations,
    check=None,
) -> np.ndarray:
    """Score every original frame, sampling only audio on its display interval.

    MFCC timestamps are window centers (12.5 ms + k * 10 ms), not starts.
    Audio is kept at the full clip origin. Silence pads short/missing audio at
    the end; queries before the first MFCC center use that first feature.
    """
    times = _frame_times(frame_times, len(frames_bgr))
    durations = np.asarray(frame_durations, dtype=np.float64)
    if (durations.shape != times.shape or not np.all(np.isfinite(durations))
            or np.any(durations <= 0)):
        raise ValueError("frame_durations must contain one positive finite duration per frame")
    if not len(track_frames):
        return np.empty(0, dtype=float)
    if audio.ndim != 1:
        raise ValueError("expected mono audio")
    track_times = times[track_frames]
    track_durations = durations[track_frames]
    # Include the complete last MFCC window, including its right-hand half.
    end = float(np.max(track_times + track_durations))
    samples = max(400, int(np.ceil((end + 0.025) * 16000)))
    audio = np.pad(audio, (0, max(0, samples - len(audio))))
    audio_feature = python_speech_features.mfcc(
        audio, 16000, numcep=13, winlen=0.025, winstep=0.010
    )
    mfcc_times = 0.0125 + np.arange(len(audio_feature)) * 0.010
    queries = (track_times[:, None]
               + track_durations[:, None] * (np.arange(4) + 0.5) / 4).reshape(-1)
    aligned_audio = np.stack([
        np.interp(queries, mfcc_times, audio_feature[:, column])
        for column in range(audio_feature.shape[1])
    ], axis=1)
    video_feature = [
        _crop_face(
            frames_bgr[frame], {"s": dets["s"][i], "x": dets["x"][i], "y": dets["y"][i]}
        )
        for i, frame in enumerate(track_frames)
    ]
    video_feature = np.array(video_feature)
    all_scores = []
    for duration in SCORE_DURATION_SET:
        # Group original frames by elapsed seconds; never resample the video.
        groups = np.floor((track_times - track_times[0]) / duration).astype(np.int64)
        boundaries = np.r_[0, np.flatnonzero(np.diff(groups)) + 1, len(track_frames)]
        scores = np.empty(len(track_frames), dtype=float)
        with torch.no_grad():
            for start, stop in zip(boundaries[:-1], boundaries[1:]):
                if check:
                    check()
                input_a = torch.FloatTensor(aligned_audio[start * 4:stop * 4]).unsqueeze(0).to(pipe.device)
                input_v = torch.FloatTensor(video_feature[start:stop]).unsqueeze(0).to(pipe.device)
                embed_a = pipe.model.forward_audio_frontend(input_a)
                embed_v = pipe.model.forward_visual_frontend(input_v)
                if embed_a.shape[1] != stop - start or embed_v.shape[1] != stop - start:
                    raise ValueError("TalkNet frontends must preserve one embedding per original frame")
                embed_a, embed_v = pipe.model.forward_cross_attention(embed_a, embed_v)
                out = pipe.model.forward_audio_visual_backend(embed_a, embed_v)
                batch_scores = np.asarray(pipe.lossAV.forward(out, labels=None)).reshape(-1)
                if len(batch_scores) != stop - start:
                    raise ValueError("TalkNet must return one score per original frame")
                scores[start:stop] = batch_scores
        all_scores.append(scores)
    return np.round(np.mean(np.stack(all_scores), axis=0), 1).astype(float)


def run_speaker_detection(
    frames_bgr: list[np.ndarray], audio_wav: str, device="cuda", timeline=None, *, check=None,
) -> dict:
    """Full detect pipeline on original frames with a required seconds timeline.

    ``audio_wav`` must be a 16 kHz mono s16le wav (worker normalizes it; when
    the request omits oriAudio it is extracted from the video).

    Returns ``{"tracks": [...]}`` where each track has:
      - ``frames``: np.ndarray of covered frame indices (contiguous)
      - ``bboxes``: (N, 4) float smoothed [x1, y1, x2, y2] per covered frame
      - ``scores``: (N,) float active-speaker score, exactly one per original frame
    """
    if not frames_bgr:
        raise ValueError("no frames to process")
    if timeline is None:
        raise ValueError("speaker detection requires the original video timeline")
    times = _frame_times(timeline.times, len(frames_bgr))
    durations = np.asarray(timeline.durations, dtype=np.float64)
    if (durations.shape != times.shape or not np.all(np.isfinite(durations))
            or np.any(durations <= 0) or not np.isfinite(timeline.end)
            or timeline.end < np.max(times + durations) - 1e-6):
        raise ValueError("invalid video timeline durations/end")

    # 1. Per-frame S3FD detection
    detector = get_s3fd(device)
    frame_faces = []
    for idx, frame in enumerate(frames_bgr):
        if check:
            check()
        dets = detector.detect_faces(
            frame, conf_th=FACEDET_CONF_TH, scales=[FACEDET_SCALE]
        )
        frame_faces.append([{"frame": idx, "bbox": det[:4].tolist()} for det in dets])

    # 2. IoU tracking (single-shot input: one "scene" spans the whole video)
    tracks = track_shot(frame_faces, frame_times=times)
    log.info(
        "TalkNet detection: %d track(s) from %d frames", len(tracks), len(frames_bgr)
    )
    if not tracks:
        return {"tracks": []}

    # 3. Per-track active-speaker scoring
    sample_rate, audio = wavfile.read(audio_wav)
    if sample_rate != 16000:
        raise ValueError(f"expected 16 kHz mono wav, got {sample_rate} Hz")

    asd = get_talknet(device)
    result = []
    for track in tracks:
        if check:
            check()
        track_frames = track["frame"]
        dets = _smooth_crop_boxes(track["bbox"], frame_times=times[track_frames])
        scores = _score_track(asd, audio, frames_bgr, dets, track_frames,
                              frame_times=times, frame_durations=durations,
                              check=check)
        result.append(
            {
                "frames": track_frames,
                "bboxes": np.stack(
                    [
                        dets["x"] - dets["s"],
                        dets["y"] - dets["s"],
                        dets["x"] + dets["s"],
                        dets["y"] + dets["s"],
                    ],
                    axis=1,
                ),
                "scores": scores,
            }
        )
    return {"tracks": result}
