# SPDX-License-Identifier: Apache-2.0
"""Exercise V3 storage and callbacks using a loopback-only substitute inside Docker."""

import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import httpx

(case,) = Path("/data").glob("08_*")
objects = {
    "/bucket/task/input.mp4": case / "input/input.mp4",
    "/bucket/task/masks.json": case / "mask/mask.json",
    "/bucket/task/bbox.csv": case / "mask/bbox.csv",
}
updates = queue.Queue()


class Loopback(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        path = objects[urlsplit(self.path).path]
        self.send_response(200)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.end_headers()
        with path.open("rb") as file:
            shutil.copyfileobj(file, self.wfile)

    def do_POST(self):
        if self.path != "/callback":
            self.send_error(400)
            return
        updates.put(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.end_headers()

    def do_PUT(self):
        path = self.server.result
        path.write_bytes(self.rfile.read(int(self.headers["Content-Length"])))
        objects[urlsplit(self.path).path] = path
        self.send_response(200)
        self.send_header("ETag", '"local"')
        self.end_headers()


def probe(port, path):
    endpoint = f"127.0.0.1:{port}"
    with httpx.Client(
        base_url="http://127.0.0.1:7785", trust_env=False, timeout=240
    ) as api:
        for _ in range(600):
            try:
                if api.get("/healthz").json() == "OK":
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("Server did not become ready")
        payload = {
            "taskId": "local-test",
            "videoUrl": "task/input.mp4",
            "masks": "task/masks.json",
            "bboxs": "task/bbox.csv",
            "scenes": [[0, 121]],
            "seed": 0,
            "ref_frame_idx": 50,
            "ref_overlap_frames": 5,
            "mask_union": True,
            "overlap_frames": 7,
            "prompts": [(case / "prompt.txt").read_text().split("]", 1)[1].strip()],
            "callbackUrl": f"http://{endpoint}/callback",
            "minioConfig": {
                "endpoint": endpoint,
                "bucket_name": "bucket",
                "secure": False,
                "access_key": "localtest",
                "secret_key": "localtest",
                "region": "local",
            },
        }
        assert api.post("/generate", json={}).status_code == 422
        accepted = api.post("/generate", json=payload).json()
        print("submission", accepted)
        assert accepted["code"] == 0
        assert api.post("/generate", json=payload).json()["code"] == 2
        while True:
            data = updates.get(timeout=600)
            print(data)
            if data["status"] != "running":
                break
        assert data["status"] == "succeeded" and data["progress"] == 100
        key = json.loads(data["output"])["gen_video_url"]
        assert (
            key.startswith("task/input_result_") and objects["/bucket/" + key] == path
        )
        streams = json.loads(
            subprocess.check_output(
                [
                    "/app/ffmpeg-linux-x64/ffprobe",
                    "-v",
                    "error",
                    "-of",
                    "json",
                    "-show_streams",
                    path,
                ]
            )
        )["streams"]
        (video,) = [s for s in streams if s["codec_type"] == "video"]
        assert int(video["nb_frames"]) == 121
        assert any(s["codec_type"] == "audio" for s in streams)
        print("PASS video, audio, storage and callback")
        assert api.get("/kill").json() == 1
        assert api.post("/generate", json=payload).json()["code"] == 2
        assert api.get("/start").json() == 1
        print("PASS worker shutdown and restart")


if __name__ == "__main__":
    if os.getenv("ERASE_ARCHIVE"):
        raise SystemExit(
            "Run smoke.py with the service in online mode on --network none"
        )
    with (
        tempfile.TemporaryDirectory() as tmp,
        ThreadingHTTPServer(("127.0.0.1", 0), Loopback) as server,
    ):
        server.result = Path(tmp) / "result.mp4"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            probe(server.server_port, server.result)
        finally:
            server.shutdown()
