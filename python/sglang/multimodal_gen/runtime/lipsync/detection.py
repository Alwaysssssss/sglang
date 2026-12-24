"""Local-file X-Dub active-speaker detection and clip bindings."""

import base64
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
from PIL import Image
from scipy.io import wavfile

from .speaker_detection import run_speaker_detection
from .timeline import read_video
from .video_utils import cut_audio_segment


def clip_bindings(tracks, clips, timeline):
    bindings = []
    for clip in clips:
        start, end = timeline.range(clip["startTime"], clip["endTime"])
        scores = []
        candidates = []
        for face, track in enumerate(tracks):
            frames = track["frames"]
            values = track["scores"][(frames >= start) & (frames < end)]
            score = float(values.mean()) if values.size else -99.0
            scores.append(score)
            if values.size:
                candidates.append((face, score))
        bindings.append(
            {
                **clip,
                "scores": scores,
                "scoreAlignedToFaces": True,
                "faceNumber": max(candidates, key=lambda item: item[1])[0]
                if candidates
                else -1,
            }
        )
    return bindings


def detect_video(request):
    video, audio = request["video"], request["audio"]
    frames, timeline = read_video(video)
    with TemporaryDirectory(prefix=".xdub-detect-") as temp:
        wav = Path(temp) / "input.wav"
        cut_audio_segment(audio or video, str(wav), 0, timeline.end)
        if audio is None:
            with av.open(video) as container:
                stream = container.streams.audio[0]
                if stream.start_time is not None:
                    offset = round(
                        (stream.start_time * stream.time_base - timeline.origin) * 16000
                    )
                    if offset > 0:
                        rate, samples = wavfile.read(wav)
                        wavfile.write(wav, rate, np.pad(samples, (offset, 0)))
        tracks = run_speaker_detection(frames, str(wav), timeline=timeline)["tracks"]

    faces = []
    signature = timeline.signature
    for track in tracks:
        best = int(np.argmax(track["scores"]))
        frame = frames[track["frames"][best]]
        h, w = frame.shape[:2]
        boxes = np.rint(track["bboxes"]).astype(int)
        boxes[:, :2] = np.clip(boxes[:, :2], 0, [w - 1, h - 1])
        boxes[:, 2:] = np.clip(boxes[:, 2:], boxes[:, :2] + 1, [w, h])
        x1, y1, x2, y2 = boxes[best]
        preview = BytesIO()
        Image.fromarray(frame[y1:y2, x1:x2, ::-1]).save(preview, format="PNG")
        faces.append(
            {
                "preview": "data:image/png;base64,"
                + base64.b64encode(preview.getvalue()).decode("ascii"),
                "track": {
                    "video": video,
                    "timeline_signature": signature,
                    "start_frame": int(track["frames"][0]),
                    "bboxes": boxes.tolist(),
                },
            }
        )
    return {
        "video": video,
        "faces": faces,
        "clips": clip_bindings(tracks, request["clips"], timeline),
        "num_frames": len(frames),
        "timeline": timeline.to_dict(),
    }


def selected_boxes(track, video, timeline, count):
    if track["video"] != video or track["timeline_signature"] != timeline.signature:
        raise ValueError("The face track belongs to a different video or timeline")
    first = track["start_frame"]
    boxes = track["bboxes"]
    if first + len(boxes) > len(timeline.pts):
        raise ValueError("Face track exceeds video length")
    return [boxes[max(0, min(i - first, len(boxes) - 1))] for i in range(count)]
