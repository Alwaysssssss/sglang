import asyncio
import fcntl
import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sglang.multimodal_gen.runtime.sam3 import api
from sglang.multimodal_gen.runtime.sam3.task_store import Sam3TaskStore


def app_client(root, submit):
    app = FastAPI()
    app.include_router(api.create_router(submit, root / "jobs", root / "tasks.sqlite3"))
    return TestClient(app)


def records(root):
    with closing(sqlite3.connect(root / "tasks.sqlite3")) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute("SELECT * FROM tasks ORDER BY seq")]


def wait_for(check):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if value := check():
            return value
        time.sleep(0.01)
    pytest.fail("SAM3 task timed out")


def video(root, task_id):
    source = root / "source.mp4"
    source.touch()
    return {
        "videoPath": str(source),
        "taskId": task_id,
        "mode": "concept",
        "prompt": {"text": "cat"},
    }


def test_video_concurrent_admission_progress_and_reopen(tmp_path):
    async def submit(job):
        out = Path(job["out"])
        (out / "progress").write_text("35")
        deadline = time.monotonic() + 15
        while not (out / "cancel").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Test worker never received cancellation")
            await asyncio.sleep(0.005)
        return {"artifacts": {}}

    req = video(tmp_path, "same")
    with app_client(tmp_path, submit) as client:
        with ThreadPoolExecutor(4) as workers:
            responses = list(
                workers.map(
                    lambda _: client.post("/videoMask", json=req).json(), range(4)
                )
            )
        assert sorted(r["code"] for r in responses) == [0, 2, 2, 2]
        wait_for(lambda: client.get("/videoMask/same").json()["progress"] == 35)
        assert client.delete("/videoMask/same").json()["status"] == "cancelling"
    with app_client(tmp_path, submit) as client:
        state = client.get("/videoMask/same").json()
        assert state == {
            "taskId": "same",
            "status": "cancelled",
            "progress": 100,
            "reason": "Task cancelled",
        }
        assert client.delete("/videoMask/same").json() == state
        assert client.post("/videoMask", json=req).status_code == 409
    assert len(records(tmp_path)) == 1


def test_image_history_and_redaction(tmp_path):
    async def submit(job):
        if job["legacy"]:
            return {"size": [2, 3], "code": 0, "counts": "output-mask"}
        raise RuntimeError("private storage credentials")

    legacy = {
        "kind": "imageMask",
        "maskType": "bbox",
        "bboxs": [0, 0, 1, 1],
        "pos_points": [],
        "neg_points": [],
        "imageBase64": "c2VjcmV0",
    }
    with app_client(tmp_path, submit) as client:
        ok = client.post("/imageMask", json=legacy)
        bad = client.post("/imageMask", json={**legacy, "imageBase64": "!bad"})
        extended = client.post(
            "/imageMask",
            json={
                "imagePath": str(tmp_path / "file"),
                "mode": "concept",
                "prompt": {"text": "cat"},
            },
        )
        assert client.post("/imageMask", json={}).status_code == 422
    rows = records(tmp_path)
    assert [r["run_id"] for r in rows] == [
        r.headers["x-request-id"] for r in (ok, bad, extended)
    ]
    assert [r["status"] for r in rows] == ["succeeded", "failed", "failed"]
    assert [r["slot_held"] for r in rows] == [0, 0, 0]
    assert (bad.json()["code"], extended.status_code) == (1, 400)
    assert json.loads(rows[0]["result_json"])["object_count"] == 1
    assert json.loads(rows[0]["request_json"])["imageBase64"]["encoded_bytes"] == 8
    assert all(
        s not in str(rows)
        for s in ("c2VjcmV0", "output-mask", "!bad", "private storage credentials")
    )


def test_legacy_bbox_accepts_single_nested_box(tmp_path):
    boxes = []

    async def submit(job):
        boxes.append(job["body"]["objects"][0]["box"])
        return {"code": 0, "msg": "", "size": [2, 3], "counts": "output-mask"}

    def request(bboxs):
        return {
            "kind": "imageMask",
            "maskType": "bbox",
            "bboxs": bboxs,
            "pos_points": [],
            "neg_points": [],
            "imageBase64": "c2VjcmV0",
        }

    with app_client(tmp_path, submit) as client:
        nested = client.post("/imageMask", json=request([[4, 5, 6, 7]]))
        malformed = client.post("/imageMask", json=request([[4, 5, 6]]))
    assert nested.json() == {
        "code": 0,
        "msg": "",
        "size": [2, 3],
        "counts": "output-mask",
    }
    assert malformed.json() == {
        "code": 1,
        "msg": "Invalid XYXY box",
        "size": [0, 0],
        "counts": "",
    }
    assert boxes == [[4, 5, 6, 7]]
    rows = records(tmp_path)
    assert [r["status"] for r in rows] == ["succeeded", "failed"]
    assert rows[1]["reason"] == "Invalid XYXY box"
    # The stored snapshot keeps the caller's original nested box.
    assert json.loads(rows[0]["request_json"])["bboxs"] == [[4, 5, 6, 7]]


def test_callback_holds_slot_and_legacy_history(tmp_path, monkeypatch):
    sending = threading.Event()
    release = threading.Event()
    calls = []
    received_cookies = []

    async def receiver(request):
        payload = json.loads(request.content)
        calls.append(payload)
        received_cookies.append(request.headers.get("cookie"))
        if payload["status"] == "succeeded":
            sending.set()
            while not release.is_set():
                await asyncio.sleep(0.005)
            return httpx.Response(
                503, headers={"Set-Cookie": "session=first-task; Path=/"}
            )
        return httpx.Response(200)

    factory = httpx.AsyncClient
    monkeypatch.setattr(
        api.httpx,
        "AsyncClient",
        lambda **kw: factory(transport=httpx.MockTransport(receiver), **kw),
    )
    # The legacy compatibility no-op exercises callbacks without object storage.
    req = {
        "kind": "noop",
        "taskId": "reused",
        "input": [{"frame": 0, "size": [4, 4], "counts": "private-rle"}],
        "scenes": [],
        "videoUrl": "clips/sample.mp4",
        "minioConfig": {"secret_key": "secret-example"},
        "callbackUrl": "https://user:pass@callback.test/update?t=token-example",
    }

    with app_client(tmp_path, None) as client:
        assert client.post("/videoMask", json=req).json()["code"] == 0
        try:
            assert sending.wait(timeout=10)
            assert client.get("/videoMask/reused").json()["status"] == "succeeded"
            assert client.post("/videoMask", json=req).json()["code"] == 2
        finally:
            release.set()
        wait_for(lambda: records(tmp_path)[0]["slot_held"] == 0)
        assert client.post("/videoMask", json=req).json()["code"] == 0
    rows = records(tmp_path)
    assert all(cookie is None for cookie in received_cookies)
    assert len(rows) == 2 and rows[0]["run_id"] != rows[1]["run_id"]
    assert all(
        r["callback_status"] == "failed" and r["status"] == "succeeded" for r in rows
    )
    assert all(
        s not in str(rows)
        for s in ("private-rle", "secret-example", "user:pass", "token-example")
    )
    assert [p["progress"] for p in calls if p["progress"] >= 99] == [99, 100, 99, 100]


def test_recover_active_runs_and_uncertain_callback(tmp_path):
    store = Sam3TaskStore(tmp_path / "tasks.sqlite3")
    out = tmp_path / "orphan"
    with store.owner(tmp_path):
        with (
            pytest.raises(RuntimeError, match="already in use"),
            Sam3TaskStore(store.path).owner(tmp_path),
        ):
            pass
        store.admit(out, "image", {}, False)
        out.mkdir()
        (out / "worker.lock").touch()
        (out / "inputs").mkdir()
        store.admit(tmp_path / "first", "video", {"taskId": "a"}, False, callback=True)
        store.finish("first", {"frames": 7, "artifacts": {}})
        store.sending("first")
    with store.owner(tmp_path):
        assert not out.exists()
        rows = records(tmp_path)
        assert (rows[0]["status"], rows[0]["progress"]) == ("failed", 100)
        assert (
            rows[1]["status"],
            rows[1]["callback_status"],
            rows[1]["slot_held"],
        ) == ("succeeded", "unknown", 0)
        assert json.loads(rows[1]["result_json"])["frames"] == 7
        store.admit(tmp_path / "second", "video", {"taskId": "b"}, False, callback=True)
        store.latest("b", cancel=True)
    with store.owner(tmp_path):
        last = records(tmp_path)[-1]
        assert (last["status"], last["reason"], last["callback_status"]) == (
            "cancelled",
            "Task cancelled",
            "not_sent",
        )
        store.admit(tmp_path / "third", "video", {"taskId": "c"}, False)
        store.latest("c", cancel=True)
        assert store.finish("third", {"frames": 123})["result_json"] is None
        assert store.progress("third", 75)["progress"] == 100


def test_legacy_request_snapshot_strips_url_secrets(tmp_path, monkeypatch):
    # Keep the legacy no-op from scheduling the built-in FlowCut callback.
    monkeypatch.setenv("SGLANG_SAM3_CALLBACK_TEMPLATE", "")

    async def submit(job):
        raise AssertionError("Legacy non-videoMask requests must not execute")

    req = {
        "kind": "sample",
        "taskId": "redacted",
        "videoUrl": "https://user:pass@storage.test/bucket/clip.mp4?token=token-example#frag",
        "input": [
            {
                "frame": 0,
                "size": [4, 4],
                "counts": "private-rle",
                "extra": "drop-me",
            }
        ],
        "scenes": [],
        "minioConfig": {
            "endpoint": "https://storage.test",
            "bucket_name": "bucket",
            "access_key": "access-example",
            "secret_key": "secret-example",
        },
    }
    with app_client(tmp_path, submit) as client:
        assert client.post("/videoMask", json=req).json() == {"code": 0, "msg": ""}
        wait_for(
            lambda: client.get("/videoMask/redacted").json()["status"] == "succeeded"
        )
    [row] = records(tmp_path)
    stored = json.loads(row["request_json"])
    assert stored["videoUrl"] == "https://storage.test/bucket/clip.mp4"
    assert stored["input"] == [
        {
            "frame": 0,
            "size": [4, 4],
            "counts": {
                "encoded_bytes": 11,
                "sha256": hashlib.sha256(b"private-rle").hexdigest(),
            },
        }
    ]
    assert stored["minioConfig"] == {"supplied": True}
    assert all(
        value not in row["request_json"]
        for value in (
            "user:pass",
            "token-example",
            "private-rle",
            "drop-me",
            "access-example",
            "secret-example",
        )
    )


def test_recovery_waits_for_worker_before_releasing_slot(tmp_path):
    out = tmp_path / "old-worker"
    store = Sam3TaskStore(tmp_path / "tasks.sqlite3")
    with store.owner(tmp_path):
        store.admit(out, "video", {"taskId": "orphan"}, False)
        out.mkdir()
        (out / "worker.lock").touch()

    def recover():
        with store.owner(tmp_path):
            return store.latest("orphan")["status"]

    with ThreadPoolExecutor(1) as pool:
        with (out / "worker.lock").open("rb") as worker:
            fcntl.flock(worker, fcntl.LOCK_SH)
            future = pool.submit(recover)
            wait_for(lambda: (out / "cancel").is_file())
            assert store.latest("orphan")["status"] == "running" and not future.done()
        assert future.result(timeout=10) == "failed"
    assert not out.exists()
