import asyncio
import base64
import csv
import json
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from sglang.multimodal_gen.runtime.sam3 import api
from sglang.multimodal_gen.runtime.sam3.inference import run_job
from sglang.multimodal_gen.runtime.sam3.outputs import decode_mask, encode_mask


def wait_for(client, task):
    limit = time.monotonic() + 10
    while time.monotonic() < limit:
        result = client.get(f"/videoMask/{task}").json()
        if result["status"] not in ("running", "cancelling"):
            return result
        time.sleep(0.01)
    pytest.fail("Video task did not finish")


def app_client(tmp_path, submit):
    app = FastAPI()
    app.include_router(api.create_router(submit, tmp_path / "jobs"))
    return TestClient(app)


def test_create_app_selects_sam3_routes(tmp_path, monkeypatch):
    from sglang.multimodal_gen.configs.pipeline_configs.sam3 import Sam3PipelineConfig
    from sglang.multimodal_gen.configs.pipeline_configs.videoedit_wan import (
        WanVideoEditPipelineConfig,
    )
    from sglang.multimodal_gen.runtime.entrypoints.http_server import create_app

    monkeypatch.setenv("SGLANG_SAM3_OUTPUT_DIR", str(tmp_path / "outputs"))

    sam3 = create_app(SimpleNamespace(pipeline_config=Sam3PipelineConfig()))
    videoedit = create_app(
        SimpleNamespace(pipeline_config=WanVideoEditPipelineConfig())
    )
    sam3_paths = sam3.openapi()["paths"]
    videoedit_paths = videoedit.openapi()["paths"]
    for path, methods in {
        "/healthz": {"get"},
        "/imageMask": {"post"},
        "/videoMask": {"post"},
        "/videoMask/{taskId}": {"get", "delete"},
    }.items():
        assert set(sam3_paths[path]) == methods
        assert path not in videoedit_paths
    assert "post" in videoedit_paths["/v1/videos/repairs"]


class Predictor:
    def __init__(self):
        self.events = []
        self.mask = None

    def _get_session(self, sid):
        return {"state": {"orig_width": 24, "orig_height": 16, "num_frames": 8}}

    def handle_request(self, req):
        self.events.append(req["type"])
        if req["type"] == "add_mask":
            self.mask = req["mask"]
        elif req["type"] == "reset_session":
            self.mask = None

    def handle_stream_request(self, req):
        start, n = req["start_frame_index"], req["max_frame_num_to_track"]
        if req["propagation_direction"] == "backward":
            frames = range(start - 1, start - n - 1, -1)
        else:
            frames = range(start, start + n + 1)
        for frame in frames:
            yield {
                "frame_index": frame,
                "outputs": {
                    "out_obj_ids": [0],
                    "out_probs": [0.9],
                    "out_boxes_xywh": [[0, 0, 1, 1]],
                    "out_binary_masks": [self.mask],
                },
            }


class Owner:
    def __init__(self):
        self.video_predictor = Predictor()
        self.encoded = 0

    def locked(self):
        return nullcontext()

    def encode_image(self, image):
        self.encoded += 1
        return {"image": image}

    def image_instances(self, image, objects, multimask, state):
        assert state["image"] is image
        assert multimask == (len(objects) > 1)
        masks = np.zeros((len(objects), image.height, image.width), bool)
        masks[:, 1:4, 2:8] = True
        return {
            "ids": np.array([o["id"] for o in objects]),
            "masks": masks,
            "boxes": np.tile([2, 1, 8, 4], (len(objects), 1)),
            "scores": np.ones(len(objects)),
        }

    @contextmanager
    def video_session(self, source):
        try:
            yield "session"
        finally:
            self.video_predictor.events.append("close")


def test_image_contracts(tmp_path):
    owner = Owner()

    async def submit(job):
        return run_job(owner, job)

    path = tmp_path / "test.png"
    Image.new("RGB", (24, 16)).save(path)
    with app_client(tmp_path, submit) as client:
        assert client.get("/healthz").json() == "OK"
        raw = {
            "kind": "imageMask",
            "imageBase64": base64.b64encode(path.read_bytes()).decode(),
            "maskType": "bbox",
            "bboxs": [2, 1, 8, 4],
            "pos_points": [],
            "neg_points": [],
        }
        result = client.post("/imageMask", json=raw).json()
        assert set(result) == {"code", "msg", "size", "counts"}
        assert result["code"] == 0 and decode_mask(result).sum() == 18
        assert (
            client.post("/imageMask", json={**raw, "imageBase64": "bad"}).json()["code"]
            == 1
        )
        assert client.post("/imageMask", json={}).status_code == 422
        req = {
            "mode": "instance",
            "imagePath": str(path),
            "multimask": True,
            "outputs": ["rle", "png", "npz", "overlay"],
            "objects": [
                {"id": 3, "box": [1, 2, 9, 10]},
                {"id": 9, "points": [[3, 4]], "point_labels": [1]},
            ],
        }
        result = client.post("/imageMask", json=req).json()
        assert [obj["id"] for obj in result["objects"]] == [3, 9]
        assert all(Path(p).is_file() for p in result["artifacts"].values())
        assert owner.encoded == 2
        assert (
            client.post("/imageMask", json={**req, "mode": "concept"}).status_code
            == 422
        )


def test_legacy_video_keyframes_empty_scene_storage_and_callback(tmp_path, monkeypatch):
    owner = Owner()
    received = []
    uploaded = {}
    source = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 8, (24, 16))
    for _ in range(8):
        writer.write(np.zeros((16, 24, 3), np.uint8))
    writer.release()

    class Store:
        def close(self):
            pass

        def download_file(self, bucket, key, path):
            assert (bucket, key) == ("test", "clips/scene.mp4")
            Path(path).write_bytes(source.read_bytes())

        def upload_file(self, path, bucket, key, ExtraArgs):
            assert bucket == "test"
            uploaded[key] = Path(path).read_bytes()

    store = Store()
    monkeypatch.setattr(api, "storage_client", lambda body: (store, "test"))

    def receive(request):
        received.append(json.loads(request.content))
        return httpx.Response(200)

    normal_client = httpx.AsyncClient
    monkeypatch.setattr(
        api.httpx,
        "AsyncClient",
        lambda **kw: normal_client(transport=httpx.MockTransport(receive), **kw),
    )

    async def submit(job):
        return run_job(owner, job)

    first = np.zeros((16, 24), bool)
    first[2:6, 3:7] = True
    second = np.roll(first, 3, axis=0)
    req = {
        "kind": "videoMask",
        "taskId": "legacy",
        "videoUrl": "clips/scene.mp4",
        "scenes": [[1, 6], [7, 8]],
        "input": [
            {"frame": 3, **encode_mask(first)},
            {"frame": 5, **encode_mask(second)},
        ],
    }
    with app_client(tmp_path, submit) as client:
        assert client.post("/videoMask", json=req).json() == {"code": 0, "msg": ""}
        result = wait_for(client, "legacy")
    assert result["status"] == "succeeded"
    assert owner.video_predictor.events == [
        "add_mask",
        "add_mask",
        "reset_session",
        "close",
    ]
    frames = json.loads(uploaded["clips/scene_mask.json"])
    assert [r["frame"] for r in frames] == [1, 2, 3, 4, 5, 7]
    for row, expected in zip(frames, [first] * 4 + [second, np.zeros_like(first)]):
        (obj,) = row["counts"]
        assert obj["object_id"] == 0
        np.testing.assert_array_equal(
            decode_mask(dict(size=row["size"], counts=obj["mask"])), expected
        )
    rows = list(
        csv.DictReader(
            uploaded["clips/scene_bbox.csv"].decode("utf-8-sig").splitlines()
        )
    )
    assert json.loads(rows[0]["bboxes"]) == [[3, 2, 7, 6]]
    assert json.loads(rows[-1]["bboxes"]) == [[0, 0, 0, 0]]
    assert received[-1]["status"] == "succeeded"
    assert json.loads(received[-1]["output"]) == result["artifacts"]


def test_cancel_and_busy(tmp_path):
    source = tmp_path / "video"
    source.touch()

    async def submit(job):
        while not (Path(job["out"]) / "cancel").exists():
            await asyncio.sleep(0.005)
        raise InterruptedError("Task cancelled")

    req = {
        "mode": "concept",
        "prompt": {"text": "person"},
        "taskId": "a",
        "videoPath": str(source),
    }
    with app_client(tmp_path, submit) as client:
        assert (
            client.post(
                "/videoMask",
                json={
                    **req,
                    "prompt": {
                        "boxes": [
                            {"box": [0, 0, 12, 8], "label": 1},
                            {"box": [12, 8, 24, 16], "label": 0},
                        ]
                    },
                },
            ).status_code
            == 422
        )
        assert client.post("/videoMask", json=req).json()["code"] == 0
        assert (
            client.post("/videoMask", json={**req, "taskId": "b"}).json()["code"] == 2
        )
        assert client.delete("/videoMask/a").status_code == 200
        assert wait_for(client, "a")["status"] == "cancelled"
        assert client.delete("/videoMask/a").json()["status"] == "cancelled"
        assert client.get("/videoMask/missing").status_code == 404
        assert (
            client.post("/videoMask", json={**req, "taskId": "b"}).json()["code"] == 0
        )
        client.delete("/videoMask/b")
        assert wait_for(client, "b")["status"] == "cancelled"


def test_rle_validation():
    for counts in ["!", "P", "0", "ZZZZZZZZZZZZZZZZ"]:
        with pytest.raises(ValueError):
            decode_mask({"size": [4, 4], "counts": counts})


def test_video_concept_uses_native_threshold_and_box_coordinates(tmp_path, monkeypatch):
    from sglang.multimodal_gen.runtime.sam3 import inference

    owner = Owner()
    requests = []
    predictor = owner.video_predictor
    predictor.mask = np.ones((16, 24), dtype=bool)
    stream = predictor.handle_stream_request

    def propagate(request):
        requests.append(request)
        yield from stream(request)

    monkeypatch.setattr(predictor, "handle_request", requests.append)
    monkeypatch.setattr(predictor, "handle_stream_request", propagate)
    monkeypatch.setattr(inference, "probe_video", lambda _: {"width": 24, "height": 16})
    result = run_job(
        owner,
        {
            "source": "clip",
            "out": str(tmp_path),
            "media": "video",
            "legacy": False,
            "body": {
                "mode": "concept",
                "prompt": {
                    "text": "person",
                    "boxes": [{"box": [6, 4, 18, 12], "label": 0}],
                },
                "threshold": 0.82,
                "scenes": [[0, 2]],
                "outputs": ["rle"],
            },
        },
    )
    assert result["frames"] == 2
    prompt, track = requests
    assert prompt["text"] == "person"
    assert prompt["bounding_boxes"] == [[0.25, 0.25, 0.5, 0.5]]
    assert prompt["bounding_box_labels"] == [0]
    assert prompt["output_prob_thresh"] == track["output_prob_thresh"] == 0.82


def test_video_instance_features_skip_detection_and_reuse_frame(monkeypatch):
    from unittest.mock import Mock

    import torch
    from sglang.multimodal_gen.runtime.sam3.upstream.model.sam3_video_inference import (
        Sam3VideoInferenceWithInstanceInteractivity,
    )

    frames = [torch.full((3, 2, 2), i, dtype=torch.float16) for i in range(2)]

    def encode(image, *, need_sam3_out):
        assert not need_sam3_out
        assert image.shape == (1, 3, 2, 2)
        assert image.dtype == torch.float32
        return {
            "sam2_backbone_out": {
                "backbone_fpn": [image] * 3,
                "vision_pos_enc": [image] * 3,
            }
        }

    encoder = Mock(side_effect=encode)
    detector = SimpleNamespace(backbone=SimpleNamespace(forward_image=encoder))
    tracker = SimpleNamespace(
        sam_mask_decoder=SimpleNamespace(
            conv_s0=lambda x: x + 10, conv_s1=lambda x: x + 20
        )
    )
    model = Sam3VideoInferenceWithInstanceInteractivity(
        detector=detector, tracker=tracker
    )
    model._device = torch.device("cpu")
    model.world_size = 1
    grounding = Mock()
    monkeypatch.setattr(model, "run_backbone_and_detection", grounding)
    cache = {"multigpu_buffer": {}}
    state = {
        "input_batch": SimpleNamespace(img_batch=frames),
        "feature_cache": cache,
        "constants": {"empty_geometric_prompt": None},
        "per_frame_geometric_prompt": [None, None],
        "num_frames": len(frames),
    }
    for frame_idx, reverse in [(0, False), (0, False), (1, False), (0, True)]:
        model._prepare_backbone_feats(state, frame_idx, reverse)
        assert set(cache) == {frame_idx}
        frame, features = cache[frame_idx]
        assert frame is frames[frame_idx]
        tracker_features = features["tracker_backbone_out"]
        fpn = tracker_features["backbone_fpn"]
        for level, offset in zip(fpn, [10, 20, 0]):
            torch.testing.assert_close(level, frame.float().unsqueeze(0) + offset)
        assert tracker_features["vision_features"] is fpn[-1]
        torch.testing.assert_close(tracker_features["vision_pos_enc"][0], fpn[-1])
    assert encoder.call_count == 3
    grounding.assert_not_called()

    model.world_size = 2
    model._prepare_backbone_feats(state, 1, reverse=False)
    grounding.assert_called_once()
    assert encoder.call_count == 3


@pytest.mark.parametrize("scalp", [0, 1])
def test_tracker_fpn_skips_unused_projections(monkeypatch, scalp):
    from unittest.mock import Mock

    import torch
    from sglang.multimodal_gen.runtime.sam3.upstream.model.necks import (
        Sam3DualViTDetNeck,
    )
    from sglang.multimodal_gen.runtime.sam3.upstream.model.position_encoding import (
        PositionEmbeddingSine,
    )
    from sglang.multimodal_gen.runtime.sam3.upstream.model.vl_combiner import (
        SAM3VLBackbone,
    )

    class Trunk(torch.nn.Module):
        channel_list = [8]

        def forward(self, image):
            return [image]

    neck = Sam3DualViTDetNeck(
        Trunk(), PositionEmbeddingSine(8), d_model=8, add_sam2_neck=True
    )
    backbone = SAM3VLBackbone(neck, text=None, scalp=scalp).eval()
    image = torch.arange(2 * 8 * 4 * 4, dtype=torch.float32).reshape(2, 8, 4, 4)
    with torch.inference_mode():
        expected = backbone.forward_image(image)["sam2_backbone_out"]
        levels = len(neck.sam2_convs) - scalp
        assert len(expected["backbone_fpn"]) == levels
        for projection in [*neck.convs, *neck.sam2_convs[levels:]]:
            monkeypatch.setattr(
                projection,
                "forward",
                Mock(side_effect=AssertionError("unused projection")),
            )
        trunk_forward = Mock(wraps=neck.trunk.forward)
        monkeypatch.setattr(neck.trunk, "forward", trunk_forward)
        actual = backbone.forward_image(image, need_sam3_out=False)["sam2_backbone_out"]

    trunk_forward.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_torchcodec_ready_frame_and_early_close(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import torch
    from sglang.multimodal_gen.runtime.sam3.upstream.model import io_utils

    reading, resume = Event(), Event()

    class Decoder:
        metadata = SimpleNamespace(num_frames_from_content=100, height=4, width=4)

        def __init__(self, *args, **kwargs):
            pass

        def __getitem__(self, index):
            if index == 1:
                reading.set()
                assert resume.wait(10)
            return torch.zeros(3, 4, 4, dtype=torch.uint8)

    monkeypatch.setattr(io_utils, "TorchCodecDecoder", Decoder)
    loader = io_utils.AsyncVideoFileLoaderWithTorchCodec(
        "fixture.mp4", 4, True, (0.5,) * 3, (0.5,) * 3, gpu_acceleration=False
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            assert reading.wait(5)
            first = pool.submit(loader.__getitem__, 0).result(timeout=2)
            assert torch.all(first == -1)
            closed = pool.submit(loader.close)
            deadline = time.monotonic() + 2
            while not loader._closed and time.monotonic() < deadline:
                time.sleep(0.001)
            assert loader._closed
        finally:
            resume.set()
        closed.result(timeout=5)
    assert loader.num_loaded_frames == 2
    assert loader.thread is loader.async_reader is None
    loader.close()


def test_image_instances_candidate_ties_and_empty_mask(monkeypatch, tmp_path):
    import torch
    from sglang.multimodal_gen.runtime.sam3.runtime import RuntimeConfig, RuntimeOwner

    masks = torch.zeros(1, 3, 3, 5, dtype=torch.bool)
    masks[0, 1, 2, 4] = True
    masks[0, 2, 0, 0] = True
    qualities = iter([[[0.0, 0.5, 0.5]], [[0.75, 0.5, 0.25]]])

    def predict(**kwargs):
        return masks, torch.tensor(next(qualities)), None

    class Model:
        @contextmanager
        def instance_predictor(self, state):
            yield SimpleNamespace(predict_tensors=predict)

    owner = RuntimeOwner(RuntimeConfig(checkpoint=tmp_path, device="cpu"))
    owner._torch = torch
    owner.image_model = Model()
    monkeypatch.setattr(owner, "initialize", lambda suites: None)
    state = {"backbone_out": {}}
    objects = [{"id": i, "box": [0, 0, 1, 1]} for i in [9, 4]]
    result = owner.image_instances(Image.new("RGB", (5, 3)), objects, True, state=state)
    assert state == {}
    assert result["ids"].tolist() == [9, 4]
    assert result["scores"].tolist() == [0.5, 0.75]
    assert result["candidates"] == [
        {"id": 9, "selected_candidate": 1, "candidate_scores": [0, 0.5, 0.5]},
        {"id": 4, "selected_candidate": 0, "candidate_scores": [0.75, 0.5, 0.25]},
    ]
    assert result["masks"].dtype == np.bool_
    np.testing.assert_array_equal(result["masks"], masks[0, [1, 0]].numpy())
    assert result["boxes"].tolist() == [[4, 2, 5, 3], [0, 0, 0, 0]]


def test_sam3_mask_nms_candidate_indices():
    import torch
    from sglang.multimodal_gen.runtime.sam3.upstream.perflib.nms import (
        generic_nms,
        mask_iou,
        nms_masks,
    )

    logits = torch.full((6, 3, 3), -1.0)
    logits[[1, 4], 0, :2] = 1  # identical masks and tied valid scores
    logits[3, 1, :] = 1        # disjoint survivor after suppression
    scores = torch.tensor([0.2, 0.8, 0.5, 0.7, 0.8, 0.1])

    assert not nms_masks(scores, logits, 0.8, 0.5).any()
    single = scores.clone()
    single[3] = 0.95
    assert torch.equal(nms_masks(single, logits, 0.8, 0.5), single > 0.8)

    valid = torch.tensor([1, 3, 4])
    candidates = logits[valid] > 0
    kept = generic_nms(mask_iou(candidates, candidates), scores[valid], 0.5)
    expected = torch.zeros_like(scores, dtype=torch.bool)
    expected[valid[kept]] = True
    assert expected[3] and expected.sum() == 2
    assert torch.equal(nms_masks(scores, logits, 0.5, 0.5), expected)
