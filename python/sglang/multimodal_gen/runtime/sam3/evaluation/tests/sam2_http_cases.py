"""Live cases collected explicitly by evaluate.py sam2 inside the managed image."""

import base64
import csv
import json
import statistics
import time
from pathlib import Path
from uuid import uuid4

import cv2
import httpx
import numpy as np
import pytest
from pycocotools import mask as coco

from sam2_http_fixture import serve_bucket

ROOT = Path("/evaluation")
PROFILE = json.loads((ROOT / "profile.json").read_text())
PROTOCOL = PROFILE["protocol"]
SAMPLES = {s["id"]: s for s in json.loads((ROOT / "samples.json").read_text())}
IMAGES = [k for k, v in SAMPLES.items() if v["media"] == "image"]
VIDEOS = [k for k, v in SAMPLES.items() if v["media"] == "video"]
ACCEPTED = {"code": 0, "msg": ""}


@pytest.fixture(scope="module")
def client():
    with httpx.Client(
        base_url=f"http://127.0.0.1:{PROFILE['docker']['port']}",
        timeout=PROTOCOL["timeout"],
        trust_env=False,
    ) as session:
        yield session


@pytest.fixture
def folder(request):
    path = ROOT / "runs" / request.node.name
    path.mkdir(parents=True)
    return path


@pytest.fixture
def bucket(folder):
    with serve_bucket(folder) as store:
        yield store


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def image_request(sample, prompt, frame=0):
    path = Path("/inputs") / sample["asset"]
    if sample["media"] == "video":
        capture = cv2.VideoCapture(str(path))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, pixels = capture.read()
            assert ok, (path, frame)
            ok, image = cv2.imencode(".png", pixels)
            assert ok
            data = image.tobytes()
        finally:
            capture.release()
    else:
        data = path.read_bytes()
    obj = sample["objects"][0]
    return {
        "kind": "imageMask",
        "imageBase64": base64.b64encode(data).decode("ascii"),
        "maskType": "bbox" if prompt == "bbox" else "points",
        "bboxs": obj["box"] if prompt == "bbox" else [],
        "pos_points": [] if prompt == "bbox" else [obj["positive_point"]],
        "neg_points": [sample["background_point"]] if prompt == "posneg" else [],
    }


def decode(size, counts):
    assert isinstance(counts, str) and counts
    mask = coco.decode({"size": size, "counts": counts.encode("ascii")})
    assert list(mask.shape) == size
    return mask


def image_result(client, sample, body):
    response = client.post("/imageMask", json=body)
    elapsed = response.elapsed.total_seconds()
    response.raise_for_status()
    data = response.json()
    assert data["code"] == 0 and data["msg"] == "", data.get("msg")
    dimensions = sample["expected_input"]
    assert data["size"] == [dimensions["height"], dimensions["width"]]
    mask = decode(data["size"], data["counts"])
    assert mask.any()
    for x, y in body["pos_points"]:
        assert mask[y, x]
    for x, y in body["neg_points"]:
        assert not mask[y, x]
    return data, elapsed


def measured(folder, media, run):
    timings = []
    for index in range(PROTOCOL["warmup"] + PROTOCOL[f"{media}_repeats"]):
        elapsed = run(index)
        if index >= PROTOCOL["warmup"]:
            timings.append(elapsed)
    save(
        folder / "timing.json",
        {
            "warmup": PROTOCOL["warmup"],
            "http_seconds": timings,
            "median_http_seconds": statistics.median(timings),
        },
    )


def test_health(client):
    assert client.get("/healthz").raise_for_status().json() == "OK"


@pytest.mark.parametrize("sample_id", IMAGES)
@pytest.mark.parametrize("prompt", ["bbox", "positive", "posneg"])
def test_image(client, folder, sample_id, prompt):
    sample = SAMPLES[sample_id]
    body = image_request(sample, prompt)

    def run(index):
        result, elapsed = image_result(client, sample, body)
        if prompt == "bbox":
            x, y = sample["objects"][0]["positive_point"]
            assert decode(result["size"], result["counts"])[y, x]
        if index == PROTOCOL["warmup"]:
            save(folder / "response.json", result)
        return elapsed

    measured(folder, "image", run)


@pytest.mark.parametrize(
    "route,body",
    [
        (
            "/imageMask",
            {
                "kind": "imageMask",
                "imageBase64": "",
                "maskType": "points",
                "bboxs": [],
                "pos_points": [],
                "neg_points": [],
            },
        ),
        (
            "/videoMask",
            {
                "kind": "videoMask",
                "taskId": "invalid",
                "videoUrl": "missing",
                "scenes": [[0, 1]],
                "input": [],
            },
        ),
    ],
)
def test_required_fields(client, route, body):
    for field in body:
        response = client.post(
            route, json={k: v for k, v in body.items() if k != field}
        )
        assert response.status_code == 422, field
        assert any(err["loc"][-1] == field for err in response.json()["detail"])


@pytest.mark.parametrize("invalid", ["kind", "imageBase64"])
def test_image_execution_error(client, invalid):
    body = image_request(SAMPLES[IMAGES[0]], "bbox")
    body[invalid] = "invalid!"
    response = client.post("/imageMask", json=body).raise_for_status().json()
    assert response["code"] == 1 and response["msg"]
    assert response["size"] == [0, 0] and response["counts"] == ""


def test_unknown_task(client):
    path = "/videoMask/" + uuid4().hex
    assert client.get(path).status_code == client.delete(path).status_code == 404


def video_request(bucket, sample, seeds, scenes):
    task = uuid4().hex
    stem = f"clips/{task}/{sample['id']}"
    source = Path("/inputs") / sample["asset"]
    bucket.inputs[f"/test/{stem}.mp4"] = source
    for suffix in ("_mask.json", "_bbox.csv"):
        bucket.outputs[f"/test/{stem}{suffix}"] = bucket.directory / f"{task}{suffix}"
    return {
        "kind": "videoMask",
        "taskId": task,
        "videoUrl": stem + ".mp4",
        "scenes": scenes,
        "input": seeds,
        "callbackUrl": f"{bucket.url}/callback/{task}",
        "minioConfig": {
            "endpoint": bucket.url,
            "bucket_name": "test",
            "access_key": "fixture",
            "secret_key": "fixture",
        },
    }


def submit(client, body):
    assert client.post("/videoMask", json=body).raise_for_status().json() == ACCEPTED


def terminal(client, bucket, task, expected):
    deadline = time.monotonic() + PROTOCOL["timeout"]
    while time.monotonic() < deadline:
        result = client.get(f"/videoMask/{task}").raise_for_status().json()
        assert result["taskId"] == task and 0 <= result["progress"] <= 100
        if result["status"] not in ("running", "cancelling"):
            break
        time.sleep(PROTOCOL["poll_interval"])
    else:
        pytest.fail(f"Timed out waiting for task {task}")
    end = time.perf_counter()
    save(bucket.directory / f"{task}_{result['status']}.json", result)
    assert result["status"] == expected and result["progress"] == 100, result
    callbacks = bucket.callbacks[task]
    callback_status = "failed" if expected == "cancelled" else expected
    callback_deadline = time.monotonic() + 10
    while not callbacks or callbacks[-1]["status"] == "running":
        assert time.monotonic() < callback_deadline, (task, callbacks)
        time.sleep(PROTOCOL["poll_interval"])
    save(bucket.directory / f"{task}_{expected}_callbacks.json", callbacks)
    final = callbacks[-1]
    assert final["status"] == callback_status
    assert final["progress"] == 100 and final["reason"] == result.get("reason", "")
    assert json.loads(final["output"]) == result.get(
        "artifacts", {"masks": "", "bboxs": ""}
    )
    for update in callbacks[:-1]:
        assert update["status"] == "running" and 0 <= update["progress"] <= 99
        assert update["output"] == ""
    if expected == "succeeded":
        assert callbacks[-2]["progress"] == 99
    else:
        assert result["reason"]
    assert client.delete(f"/videoMask/{task}").raise_for_status().json() == result
    return result, end


def validate_video(bucket, body, result, size):
    stem = body["videoUrl"][:-4]
    keys = {"masks": stem + "_mask.json", "bboxs": stem + "_bbox.csv"}
    assert result["artifacts"] == keys and result["size"] == size
    frames = json.loads(bucket.outputs["/test/" + keys["masks"]].read_text())
    with bucket.outputs["/test/" + keys["bboxs"]].open(encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["frame", "bboxes"]
        rows = list(reader)
    indices = [f for start, end in body["scenes"] for f in range(start, end)]
    assert len(indices) == result["frames"] == len(frames) == len(rows)
    seeds = {s["frame"]: s for s in body["input"]}
    empty = {
        f
        for start, end in body["scenes"]
        if not any(start <= s < end for s in seeds)
        for f in range(start, end)
    }
    for index, row, frame in zip(indices, rows, frames):
        assert int(row["frame"]) == frame["frame"] == index and frame["size"] == size
        (obj,) = frame["counts"]
        assert obj["object_id"] == 0
        mask = decode(size, obj["mask"])
        y, x = np.nonzero(mask)
        bbox = (
            [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]
            if x.size
            else [0] * 4
        )
        assert json.loads(row["bboxes"]) == [bbox], index
        if index in empty:
            assert not x.size, index
        else:
            # The target is visible throughout each seeded scene in these clips.
            assert x.size, index
        if index in seeds:
            seed = decode(size, seeds[index]["counts"])
            assert np.count_nonzero(seed & mask) > np.count_nonzero(seed | mask) / 2, (
                index
            )


@pytest.mark.parametrize("sample_id", VIDEOS)
@pytest.mark.parametrize("scenario", ["full", "correction"])
def test_tracking(client, bucket, sample_id, scenario):
    sample = SAMPLES[sample_id]
    scenes = (
        [[0, sample["expected_input"]["frames"]]]
        if scenario == "full"
        else [[1, 8], [10, 13]]
    )
    seeds = []
    for frame in [0] if scenario == "full" else [3, 5]:
        body = image_request(sample, "bbox", frame)
        data, _ = image_result(client, sample, body)
        seeds.append({"frame": frame, "size": data["size"], "counts": data["counts"]})
    save(bucket.directory / "seeds.json", seeds)

    def run(index):
        body = video_request(bucket, sample, seeds, scenes)
        start = time.perf_counter()
        submit(client, body)
        result, end = terminal(client, bucket, body["taskId"], "succeeded")
        validate_video(bucket, body, result, seeds[0]["size"])
        return end - start

    measured(bucket.directory, "video", run)


@pytest.mark.parametrize(
    "invalid,reason",
    [
        ("missing_object", "404"),
        ("wrong_size", "dimensions"),
        ("bad_rle", "RLE"),
        ("overlap", "non-overlapping"),
        ("no_keyframe", "keyframe"),
    ],
)
def test_failed_video(client, bucket, invalid, reason):
    sample = SAMPLES[VIDEOS[0]]
    size = [sample["expected_input"][k] for k in ("height", "width")]
    counts = coco.encode(np.zeros(size, dtype=np.uint8, order="F"))["counts"].decode()
    seed = {"frame": 0, "size": size, "counts": counts}
    body = video_request(bucket, sample, [seed], [[0, 2]])
    if invalid == "missing_object":
        body["videoUrl"] = "missing.mp4"
    elif invalid == "wrong_size":
        seed["size"] = [1, 1]
    elif invalid == "bad_rle":
        seed["counts"] = "!"
    elif invalid == "overlap":
        body["scenes"].append([1, 3])
    else:
        seed["frame"] = 2
    submit(client, body)
    result, _ = terminal(client, bucket, body["taskId"], "failed")
    assert reason in result["reason"]
    assert not any(path.exists() for path in bucket.outputs.values())


def test_busy_cancel_and_reuse(client, bucket):
    sample = SAMPLES[VIDEOS[0]]
    body = video_request(bucket, sample, [], [[0, 2]])
    bucket.download_gate.clear()
    submit(client, body)
    task = body["taskId"]
    try:
        busy = client.post(
            "/videoMask", json={**body, "taskId": task + "-busy"}
        ).raise_for_status()
        assert busy.json() == {"code": 2, "msg": "A task is running."}
        assert client.get(f"/videoMask/{task}-busy").status_code == 404
        assert (
            client.delete(f"/videoMask/{task}").raise_for_status().json()["status"]
            == "cancelling"
        )
    finally:
        bucket.download_gate.set()
    result, _ = terminal(client, bucket, task, "cancelled")
    assert result["reason"] == "Task cancelled"
    assert not any(path.exists() for path in bucket.outputs.values())
    # Reuse the completed ID and verify the new lookup and callback replace the old job.
    bucket.callbacks[task].clear()
    submit(client, {**body, "videoUrl": "missing.mp4"})
    terminal(client, bucket, task, "failed")
