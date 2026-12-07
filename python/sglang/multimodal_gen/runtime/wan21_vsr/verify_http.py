"""Real HTTP acceptance driver; run beside the server inside its container.

The local fixture serves the original bytes and captures callbacks. It never
contacts external storage or callback services. Full cases retain all 121 frames.
"""

import argparse
import hashlib
import json
import select
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default="http://127.0.0.1:30000")
    p.add_argument(
        "--input",
        default="/workspace/vsr-source/test-data-v1/wechat_20260806_140526.mp4",
    )
    p.add_argument("--output", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument(
        "--cases",
        default="lifecycle,full",
        help="lifecycle,active_cancel,full,full_local,full_url (comma-separated)",
    )
    p.add_argument("--fixture-port", type=int, default=18991)
    p.add_argument("--oom-reserve-gib", type=int, default=0)
    p.add_argument("--expected-mode", choices=["none", "decode"])
    p.add_argument("--reference-dir", type=Path,
                   help="Previous same-mode HTTP downloads for per-request byte alignment")
    p.add_argument(
        "--metadata-dir",
        type=Path,
        required=True,
        help="Server's wan21-vsr output directory",
    )
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    original = Path(args.input)
    callbacks = []

    class Fixture(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/slow.mp4":
                time.sleep(5)
            source = original
            if self.path.startswith("/bucket/") and self.path != "/bucket/input.mp4":
                source = root / "mock_s3" / Path(self.path).name
            elif self.path not in ("/input.mp4", "/slow.mp4", "/bucket/input.mp4"):
                self.send_error(404)
                return
            if not source.exists():
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(source.stat().st_size))
            self.end_headers()
            try:
                with source.open("rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_HEAD(self):
            if self.path != "/bucket/input.mp4":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(original.stat().st_size))
            self.send_header("ETag", '"fixture"')
            self.end_headers()

        def do_PUT(self):
            target = root / "mock_s3" / Path(self.path).name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(self.rfile.read(int(self.headers["Content-Length"])))
            if target.name == "fail.mp4":
                self.send_error(403, "Controlled storage failure")
                return
            self.send_response(200)
            self.send_header("ETag", '"fixture"')
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self):
            value = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            callbacks.append(value)
            (root / "callbacks.json").write_text(json.dumps(callbacks, indent=2))
            self.send_response(500 if self.path == "/callback-fail" else 200)
            self.end_headers()

    fixture = ThreadingHTTPServer(("127.0.0.1", args.fixture_port), Fixture)
    threading.Thread(target=fixture.serve_forever, daemon=True).start()
    fixture_url = f"http://127.0.0.1:{args.fixture_port}"
    results = []
    submitted_at = {}

    def call(method, path, body=None):
        req = Request(
            args.server + path,
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(req, timeout=3600) as response:
                value = response.read()
                if "json" in response.headers.get("Content-Type", ""):
                    value = json.loads(value)
                return response.status, value
        except HTTPError as error:
            return error.code, error.read().decode()

    def save(case, passed, **detail):
        results.append(dict(case=case, passed=passed, **detail))
        (root / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(dict(case=case, passed=passed)), flush=True)

    def submit(case, **params):
        job = args.prefix + "_" + case
        submitted_at[job] = time.monotonic()
        _, response = call(
            "POST", "/v1/videos/restorations", dict(taskId=job, **params)
        )
        if response.get("code") != 0:
            raise RuntimeError(f"Submission failed: {response}")
        return job

    def wait(job):
        last = None
        while True:
            status, value = call("GET", f"/v1/videos/{job}")
            if status != 200:
                raise RuntimeError(value)
            _, progress = call("GET", f"/v1/videos/{job}/progress")
            with (root / "polls.jsonl").open("a") as f:
                f.write(
                    json.dumps(dict(job=job, value=value, progress=progress)) + "\n"
                )
            marker = (
                value["status"],
                progress.get("progress"),
            )
            if marker != last:
                print(job, marker, flush=True)
                last = marker
            if value["status"] in ("completed", "failed"):
                return value
            time.sleep(2)

    def finished(case, job, success):
        value = wait(job)
        passed = (value["status"] == "completed") == success
        if value["status"] == "completed":
            if value.get("url"):
                with urlopen(value["url"], timeout=30) as response:
                    status, content = response.status, response.read()
            else:
                status, content = call("GET", f"/v1/videos/{job}/content")
            value["submit_to_download_seconds"] = time.monotonic() - submitted_at[job]
            passed &= status == 200
            if status == 200:
                (root / f"{case}.mp4").write_bytes(content)
                media = json.loads(
                    subprocess.check_output(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-count_frames",
                            "-show_streams",
                            "-of",
                            "json",
                            str(root / f"{case}.mp4"),
                        ]
                    )
                )
                video = next(s for s in media["streams"] if s["codec_type"] == "video")
                full = case in ("full_local", "full_url")
                passed &= int(video["nb_read_frames"]) == (121 if full else 33)
                passed &= (video["width"], video["height"]) == (
                    (2508, 1440) if full else (576, 320)
                )
                passed &= any(s["codec_type"] == "audio" for s in media["streams"])
                metadata_path = args.metadata_dir / f"{job}.json"
                summary = json.loads(metadata_path.read_text())
                passed &= summary.get("frames_written") == (121 if full else 33)
                passed &= summary.get("output_size") == (
                    [1440, 2508] if full else [320, 576]
                )
                passed &= summary.get("source_size") == [496, 864]
                passed &= summary.get("source_fps") == summary.get("output_fps") == 24
                if args.expected_mode is not None:
                    passed &= summary.get("decode_mode") == args.expected_mode
                identity = summary.get("model_version") or {}
                passed &= (
                    identity.get("adapter_sha256")
                    == "0bd3670dbda776f2a389fa80c811930e71b9efcb9d27254976b795fd3435d96f"
                )
                # Model-specific details are verified from the local artifact;
                # the shared HTTP response keeps its original schema.
                passed &= "restoration" not in value and "input_sha256" not in value
                value["artifact_metadata"] = summary
                value["media"] = media
                digest = hashlib.sha256(content).hexdigest()
                value["download_sha256"] = digest
                if args.reference_dir:
                    expected = args.reference_dir / f"{case}.mp4"
                    value["reference_sha256"] = hashlib.sha256(expected.read_bytes()).hexdigest()
                    passed &= digest == value["reference_sha256"]
                if value.get("file_path"):
                    passed &= (
                        digest
                        == hashlib.sha256(
                            Path(value["file_path"]).read_bytes()
                        ).hexdigest()
                    )
        save(case, passed, job=value)
        return value

    try:
        status, _ = call("GET", "/health")
        save("health", status == 200)
        small = dict(
            video_input_path=str(original), target_size="320x576", max_frames=33
        )
        if "lifecycle" in args.cases.split(","):
            _, value = call(
                "POST", "/v1/videos/restorations", dict(**small, num_inference_steps=1)
            )
            save("unsupported_parameter", value.get("code") == 1, response=value)
            bad = submit("missing", video_input_path="/missing-wan21-input.mp4")
            finished("missing", bad, False)
            _, value = call(
                "POST", "/v1/videos/restorations", dict(taskId=bad, **small)
            )
            save("duplicate", value.get("code") == 1, response=value)
            bad_url = submit("download_failure", videoUrl=fixture_url + "/missing.mp4")
            finished("download_failure", bad_url, False)
            timed = submit(
                "download_timeout", videoUrl=fixture_url + "/slow.mp4", timeout=1
            )
            finished("download_timeout", timed, False)
            running = submit("cancel", **small)
            _, value = call(
                "POST",
                "/v1/videos/restorations",
                dict(taskId=args.prefix + "_busy", **small),
            )
            save("busy", value.get("code") == 2, response=value)
            time.sleep(2)
            call("DELETE", f"/v1/videos/{running}")
            finished("cancel", running, False)
            timed = submit("inference_timeout", **small, timeout=1)
            finished("inference_timeout", timed, False)
            recovery = submit(
                "recovery", **small, callbackUrl=fixture_url + "/callback"
            )
            finished("recovery", recovery, True)
            for _ in range(20):
                if any(v.get("id") == recovery for v in callbacks):
                    break
                time.sleep(0.2)
            save(
                "callback",
                any(
                    v.get("id") == recovery and v.get("status") == "completed"
                    for v in callbacks
                ),
            )
            storage = dict(
                endpoint=fixture_url,
                bucket_name="bucket",
                access_key="local-test",
                secret_key="local-test",
                secure=False,
            )
            stored = submit(
                "mock_storage",
                videoUrl="s3://bucket/input.mp4",
                minio_config=storage,
                target_size="320x576",
                max_frames=33,
            )
            finished("mock_storage", stored, True)
            failed_storage = submit(
                "storage_failure",
                **small,
                minio_config=storage,
                output_object_key="fail.mp4",
            )
            finished("storage_failure", failed_storage, False)
            bad_callback = submit(
                "callback_failure", **small, callbackUrl=fixture_url + "/callback-fail"
            )
            finished("callback_failure", bad_callback, True)
            for _ in range(40):
                _, value = call("GET", f"/v1/videos/{bad_callback}/progress")
                if value.get("callback_status") == "failed":
                    break
                time.sleep(0.2)
            save(
                "callback_failure_isolated",
                value.get("status") == "completed"
                and value.get("callback_status") == "failed",
                job=value,
            )
        selected = set(args.cases.split(","))
        if "active_cancel" in selected:
            running = submit("active_cancel", video_input_path=str(original),
                             target_size="576x1024", max_frames=62)
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                _, progress = call("GET", f"/v1/videos/{running}/progress")
                # The shared HTTP endpoint reports status and percent. Wan21
                # advances above 1% only after at least one DiT step completes.
                if progress.get("status") == "running" and 1 < progress.get("progress", 0) < 95:
                    save("active_cancel_before_delete", True, progress=progress)
                    break
                if progress.get("status") in ("completed", "failed"):
                    raise RuntimeError(f"Tiled request ended before active cancellation: {progress}")
                time.sleep(0.25)
            else:
                raise TimeoutError("Tiled request never reported a completed denoising step")
            status, response = call("DELETE", f"/v1/videos/{running}")
            save("active_cancel_response",
                 status == 200 and isinstance(response, dict) and response.get("status") == "failed"
                 and not (args.metadata_dir / f"{running}.mp4").exists(), response=response)
            finished("active_cancel", running, False)
        if selected & {"full", "full_local", "full_url"}:
            for case, params in (
                ("full_local", dict(video_input_path=str(original))),
                ("full_url", dict(videoUrl=fixture_url + "/input.mp4")),
            ):
                if "full" not in selected and case not in selected:
                    continue
                job = submit(case, **params)
                value = finished(case, job, True)
                if value["status"] == "failed":
                    recovery = submit(case + "_recovery", **small)
                    finished(case + "_recovery", recovery, True)
        if args.oom_reserve_gib:
            # Explicit resource fault on the server's isolated validation GPU.
            code = (
                "import sys,torch; "
                f"pad=torch.empty({args.oom_reserve_gib}*1024**3,dtype=torch.uint8,device='cuda'); "
                "torch.cuda.synchronize(); print('READY',flush=True); sys.stdin.read()"
            )
            with (root / "oom-reservation.log").open("w") as log:
                reserve = subprocess.Popen(
                    [sys.executable, "-c", code],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                )
                try:
                    ready = select.select([reserve.stdout], [], [], 120)[0]
                    if not ready or reserve.stdout.readline().strip() != b"READY":
                        raise RuntimeError("OOM reservation could not start")
                    job = submit("oom", video_input_path=str(original), max_frames=1)
                    value = finished("oom", job, False)
                    reason = str(value.get("error", value.get("reason", ""))).lower()
                    save("oom_reason", "out of memory" in reason, job=value)
                finally:
                    reserve.stdin.close()
                    try:
                        reserve.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        reserve.kill()
                        reserve.wait()
                    reserve.stdout.close()
            recovered = submit("after_oom", **small)
            finished("after_oom", recovered, True)
    finally:
        fixture.shutdown()
    return int(any(not item["passed"] for item in results))


if __name__ == "__main__":
    raise SystemExit(main())
