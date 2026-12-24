from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("python_speech_features")
pytest.importorskip("scipy")
import torch

from sglang.multimodal_gen.runtime.lipsync import speaker_detection as speaker
from sglang.multimodal_gen.runtime.lipsync.talknet.talknet_model import talkNetModel


def faces(times, offsets=None):
    offsets = offsets or [0] * len(times)
    return [[{"frame": i, "bbox": [x, 0, x + 100, 100]}] for i, x in enumerate(offsets)]


def test_tracking_uses_seconds_and_time_interpolation():
    times = [0, 0.05, 0.3, 0.5]
    detections = faces(times, [0, 0, 30, 50])
    detections[1] = []
    tracks = speaker.track_shot(detections, frame_times=times)
    assert len(tracks) == 1
    np.testing.assert_array_equal(tracks[0]["frame"], np.arange(4))
    assert tracks[0]["bbox"][1, 0] == pytest.approx(5)
    assert len(detections[0]) == 1


def test_tracking_rejects_short_time_span_even_with_many_frames():
    times = np.arange(30) / 120
    assert speaker.track_shot(faces(times), frame_times=times) == []


def test_tracking_splits_large_time_gap_even_with_adjacent_indices():
    times = [0, 0.2, 0.4, 1, 1.2, 1.4, 1.6]
    tracks = speaker.track_shot(faces(times), frame_times=times)
    assert all(not (0 in t["frame"] and 3 in t["frame"]) for t in tracks)
    assert tracks


def test_smoothing_uses_seconds_without_zero_padding_short_tracks():
    boxes = np.array([[0, 0, 20, 20], [2, 2, 22, 22], [100, 100, 120, 120]])
    result = speaker._smooth_crop_boxes(boxes, frame_times=[0, 0.1, 1])
    np.testing.assert_allclose(result["s"], [10, 10, 10])
    np.testing.assert_allclose(result["x"], [11, 11, 110])
    one = speaker._smooth_crop_boxes(boxes[:1], frame_times=[5])
    assert one["s"][0] == 10


class RecordingModel:
    def __init__(self):
        self.audio_inputs = []
        self.video_inputs = []

    def forward_audio_frontend(self, value):
        self.audio_inputs.append(value.cpu().numpy())
        return value[:, ::4, :]

    def forward_visual_frontend(self, value):
        self.video_inputs.append(value.cpu().numpy())
        return value[:, :, 0, :1]

    def forward_cross_attention(self, audio, video):
        assert audio.shape[1] == video.shape[1]
        return audio, video

    def forward_audio_visual_backend(self, audio, video):
        return video.reshape(-1)


def score_inputs(monkeypatch, times, durations, track_frames=None, audio=None):
    frames = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(len(times))]
    monkeypatch.setattr(speaker, "_crop_face", lambda frame, det: frame[:, :, 0])
    model = RecordingModel()
    pipe = SimpleNamespace(
        device="cpu",
        model=model,
        lossAV=SimpleNamespace(forward=lambda out, labels: out.numpy()),
    )
    if track_frames is None:
        track_frames = np.arange(len(times))
    dets = {key: np.ones(len(track_frames)) for key in ("s", "x", "y")}
    scores = speaker._score_track(
        pipe,
        np.zeros(16000, dtype=np.int16) if audio is None else audio,
        frames,
        dets,
        np.asarray(track_frames),
        frame_times=times,
        frame_durations=durations,
    )
    return scores, model


def test_scoring_queries_mfcc_centers_on_full_audio_origin(monkeypatch):
    seen = []

    def mfcc(audio, *args, **kwargs):
        seen.append(audio)
        centers = 0.0125 + np.arange(500) * 0.01
        return np.repeat(centers[:, None], 13, axis=1)

    monkeypatch.setattr(speaker.python_speech_features, "mfcc", mfcc)
    monkeypatch.setattr(speaker, "SCORE_DURATION_SET", (1, 2))
    source_audio = np.arange(60000, dtype=np.int16)
    scores, model = score_inputs(
        monkeypatch,
        [0, 0.2, 2, 2.1, 3.4],
        [0.2, 1.8, 0.1, 1.3, 0.2],
        track_frames=[2, 3, 4],
        audio=source_audio,
    )
    np.testing.assert_array_equal(scores, [2, 3, 4])
    np.testing.assert_array_equal(seen[0][: len(source_audio)], source_audio)
    assert [a.shape[1] for a in model.audio_inputs] == [8, 4, 12]
    assert [v.shape[1] for v in model.video_inputs] == [2, 1, 3]
    expected = np.concatenate(
        [2 + (np.arange(4) + 0.5) * 0.1 / 4, 2.1 + (np.arange(4) + 0.5) * 1.3 / 4]
    )
    np.testing.assert_allclose(model.audio_inputs[0][0, :, 0], expected, atol=1e-6)


@pytest.mark.parametrize("rate", [24, 30, 60])
def test_original_frame_counts_are_preserved_at_different_rates(monkeypatch, rate):
    monkeypatch.setattr(speaker, "SCORE_DURATION_SET", (1, 2))
    times = np.arange(rate + 2) / rate
    scores, model = score_inputs(monkeypatch, times, np.full(len(times), 1 / rate))
    np.testing.assert_array_equal(scores, np.arange(len(times)))
    assert sum(v.shape[1] for v in model.video_inputs) == len(times) * 2
    assert sum(a.shape[1] for a in model.audio_inputs) == len(times) * 8


def test_duration_scores_are_fused_on_original_frame_indices(monkeypatch):
    monkeypatch.setattr(speaker, "SCORE_DURATION_SET", (1, 1, 2))
    original = RecordingModel.forward_audio_visual_backend

    def backend(self, audio, video):
        return original(self, audio, video) + video.shape[1]

    monkeypatch.setattr(RecordingModel, "forward_audio_visual_backend", backend)
    scores, _ = score_inputs(monkeypatch, [0, 0.1, 1.1], [0.1, 1, 0.1])
    # 1s groups have lengths [2, 1], 2s has length [3]; duplicates retain weight.
    np.testing.assert_allclose(scores, [2.3, 3.3, 3.7])


def test_missing_audio_pads_silence_and_keeps_every_frame(monkeypatch):
    monkeypatch.setattr(speaker, "SCORE_DURATION_SET", (1, 3))
    scores, model = score_inputs(
        monkeypatch,
        [0, 0.017, 0.061],
        [0.017, 0.044, 0.2],
        audio=np.array([], dtype=np.int16),
    )
    np.testing.assert_array_equal(scores, [0, 1, 2])
    assert all(np.isfinite(value).all() for value in model.audio_inputs)
    assert all(value.shape[1] == 12 for value in model.audio_inputs)


@pytest.mark.parametrize("frame_count", [1, 2, 3, 7])
def test_actual_talknet_frontends_accept_short_tracks(frame_count):
    torch.set_num_threads(1)
    model = talkNetModel().eval()
    with torch.no_grad():
        audio = model.forward_audio_frontend(torch.zeros(1, frame_count * 4, 13))
        video = model.forward_visual_frontend(torch.zeros(1, frame_count, 112, 112))
        assert audio.shape == video.shape == (1, frame_count, 128)
        audio, video = model.forward_cross_attention(audio, video)
        output = model.forward_audio_visual_backend(audio, video)
        assert output.shape == (frame_count, 256)


def test_entry_requires_real_timeline_before_loading_models():
    with pytest.raises(ValueError, match="timeline"):
        speaker.run_speaker_detection([np.zeros((2, 2, 3))], "unused.wav")


@pytest.mark.parametrize("times", [[0, 0], [0, np.nan], [0], [-1, 0]])
def test_invalid_times_are_rejected(times):
    with pytest.raises(ValueError, match="frame_times"):
        speaker.track_shot([[], []], frame_times=times)


def test_pipeline_passes_original_frames_full_audio_and_timeline(monkeypatch):
    times = [0, 0.2, 0.4, 0.6]
    timeline = SimpleNamespace(times=times, durations=[0.2] * 4, end=0.8)
    frames = [np.zeros((2, 2, 3), dtype=np.uint8) for _ in times]
    audio = np.arange(16000, dtype=np.int16)
    detector = SimpleNamespace(
        detect_faces=lambda *args, **kwargs: np.array([[0, 0, 20, 20, 1]])
    )
    monkeypatch.setattr(speaker, "get_s3fd", lambda device: detector)
    monkeypatch.setattr(speaker, "get_talknet", lambda device: object())
    monkeypatch.setattr(speaker.wavfile, "read", lambda path: (16000, audio))

    def score(pipe, received_audio, received_frames, dets, track_frames, **kwargs):
        assert received_audio is audio
        assert received_frames is frames
        np.testing.assert_array_equal(kwargs["frame_times"], times)
        np.testing.assert_array_equal(kwargs["frame_durations"], timeline.durations)
        return np.ones(len(track_frames))

    monkeypatch.setattr(speaker, "_score_track", score)
    result = speaker.run_speaker_detection(
        frames, "unused.wav", device="cpu", timeline=timeline
    )
    assert len(result["tracks"]) == 1
    np.testing.assert_array_equal(result["tracks"][0]["frames"], np.arange(4))
    assert len(result["tracks"][0]["scores"]) == 4


def test_detection_returns_clips_and_sync_track(monkeypatch):
    import base64
    from io import BytesIO
    from fractions import Fraction
    from PIL import Image
    from sglang.multimodal_gen.runtime.lipsync import detection
    from sglang.multimodal_gen.runtime.lipsync.timeline import VideoTimeline

    timeline = VideoTimeline([0, 2, 6, 9], [2, 4, 3, 1], Fraction(1, 10))
    frames = [np.zeros((16, 16, 3), np.uint8) for _ in timeline.pts]
    tracks = [
        dict(
            frames=np.array([0, 1]),
            scores=np.array([0.4, 0.8]),
            bboxes=np.array([[0, 0, 5, 5], [1, 2, 9, 12]]),
        ),
        dict(
            frames=np.array([1, 2, 3]),
            scores=np.array([1.0, 0.3, -0.2]),
            bboxes=np.tile([8, 0, 16, 8], (3, 1)),
        ),
    ]
    monkeypatch.setattr(detection, "read_video", lambda _: (frames, timeline))
    monkeypatch.setattr(detection, "cut_audio_segment", lambda *args: None)
    monkeypatch.setattr(
        detection, "run_speaker_detection", lambda *a, **kw: {"tracks": tracks}
    )
    payload = dict(
        video="/v.mp4",
        audio="/a.wav",
        clips=[
            dict(startTime=0.2, endTime=0.6),
            dict(startTime=0.6, endTime=1),
            dict(startTime=2, endTime=3),
        ],
    )
    result = detection.detect_video(payload)
    assert [clip["faceNumber"] for clip in result["clips"]] == [1, 1, -1]
    assert result["clips"][0]["scores"] == [0.8, 1.0]
    assert result["clips"][1]["scores"] == pytest.approx([-99, 0.05])
    face = result["faces"][0]
    with Image.open(BytesIO(base64.b64decode(face["preview"].split(",")[1]))) as image:
        assert image.size == (8, 10)
    boxes = detection.selected_boxes(face["track"], "/v.mp4", timeline, 4)
    assert boxes == [[0, 0, 5, 5]] + [[1, 2, 9, 12]] * 3
    with pytest.raises(ValueError, match="different video"):
        detection.selected_boxes(face["track"], "/other.mp4", timeline, 4)


def test_http_detection_dispatch(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sglang.multimodal_gen.runtime.lipsync import api

    app = FastAPI()
    app.include_router(api.router)
    video = tmp_path / "reference.mp4"
    video.touch()
    requests = []

    async def forward(req):
        requests.append(req)
        if "xdub_detect" in req.extra:
            return SimpleNamespace(error=None, detection={"faces": []})
        return SimpleNamespace(error=None, output_file_paths=["/outputs/test.mp4"])

    monkeypatch.setattr(api.async_scheduler_client, "forward", forward)
    with TestClient(app) as client:
        payload = {"video": str(video), "clips": [{"startTime": 0, "endTime": 1}]}
        response = client.post("/xdub/detect", json=payload)
        assert response.status_code == 200
        assert response.json() == {"faces": []}
        assert requests[0].extra == {"xdub_detect": {**payload, "audio": None}}
        payload["clips"][0]["endTime"] = 0
        assert client.post("/xdub/detect", json=payload).status_code == 422
        assert len(requests) == 1
        track = {
            "video": str(video),
            "timeline_signature": "abc",
            "start_frame": 0,
            "bboxes": [[1, 2, 5, 6]],
        }
        sync = {"video": str(video), "track": track}
        response = client.post("/xdub/sync", json=sync)
        assert response.json() == {
            "output_path": "/outputs/test.mp4",
            "trace_path": None,
        }
        assert requests[-1].extra["xdub"]["track"]["start_frame"] == 0
        for invalid in (
            {"detect_id": "old"},
            {"request_id": "old"},
            {"track": track, "bbox": [0, 0, 1, 1]},
        ):
            assert (
                client.post(
                    "/xdub/sync", json={"video": str(video), **invalid}
                ).status_code
                == 422
            )
