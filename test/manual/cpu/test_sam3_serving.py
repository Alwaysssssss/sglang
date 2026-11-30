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
