# SPDX-License-Identifier: Apache-2.0
"""Dispatch JSONL FaceSwap requests to independent HTTP workers.

python3 benchmark/faceswap/route_jobs.py --worker http://127.0.0.1:30000 \
    --worker http://127.0.0.1:30001 --wait 1200 requests.jsonl

Each input line is an ordinary /v1/videos/faceswaps payload. Each output line
contains the submission result and worker for later polling or cancellation.
Use one dispatcher per pool of equivalent workers with independent output roots.
"""

import argparse
import hashlib
import json
import math
import re
import sys
import time
import uuid
from urllib.parse import urlsplit

import requests


def _request(worker, path, payload=None):
    with requests.Session() as session:
        session.trust_env = False
        with session.request(
            "GET" if payload is None else "POST",
            worker + path,
            json=payload,
            timeout=2 if payload is None else 120,
            allow_redirects=False,
        ) as response:
            if response.status_code != 200:
                raise ValueError("Unexpected response status")
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            return body


def _portrait(payload):
    # This hint only ranks workers. Actual reuse still requires the model's
    # exact image, canvas, prompt and seed checks. Do not retain signed URLs.
    image = (
        payload.get("headImageUrl")
        or payload.get("head_image_url")
        or payload.get("head_image_path")
    )
    return hashlib.sha256(
        json.dumps([image, payload.get("seed", 42)]).encode()
    ).digest()


def _load(worker):
    try:
        status = _request(worker, "/health")
    except (requests.RequestException, ValueError):
        return None
    if status.get("status") != "ok":
        return None
    stages = status.get("pipeline")
    if isinstance(stages, dict):
        if stages.get("accepting") is True and all(
            isinstance(stages.get(k), bool) for k in ("model", "delivery")
        ):
            return stages["model"], stages["delivery"]
        return None
    # Legacy workers admit only a single request through upload completion.
    queue = status.get("queue")
    if isinstance(queue, dict) and not any(
        queue.get(k) for k in ("queued", "dispatching", "running", "cancelling")
    ):
        return False, False
    return None


class Router:
    """One submitting client, with soft affinity to the last accepted portrait."""

    def __init__(self, workers):
        self.workers = list(dict.fromkeys(w.rstrip("/") for w in workers))
        if not self.workers:
            raise ValueError("No workers")
        for worker in self.workers:
            parsed = urlsplit(worker)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username is not None
                or parsed.path
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("Expected worker HTTP origins")
        self.last = {}
        self.submitted = {}

    def submit(self, payload, wait=0):
        if not isinstance(payload, dict) or wait < 0 or not math.isfinite(wait):
            raise ValueError("Expected a request object and finite nonnegative wait")
        payload = dict(payload)
        if "taskId" in payload and "task_id" in payload:
            return dict(
                code=1, id=None, worker=None, message="Duplicate taskId fields."
            )
        job_id = (
            payload.pop("taskId", None)
            if "taskId" in payload
            else payload.pop("task_id", None)
        )
        if job_id is None:
            job_id = uuid.uuid4().hex
        if not isinstance(job_id, str) or not re.fullmatch(
            r"[a-zA-Z0-9_-]{1,128}", job_id
        ):
            return dict(code=1, id=None, worker=None, message="Invalid taskId.")
        if job_id in self.submitted:
            return dict(
                code=1,
                id=job_id,
                worker=self.submitted[job_id],
                message="Already submitted. Check this worker.",
            )
        payload["taskId"] = job_id
        key = _portrait(payload)
        deadline = time.monotonic() + wait
        while True:
            candidates = []
            for worker in self.workers:
                load = _load(worker)
                if load is not None:
                    model, delivery = load
                    candidates.append(
                        (model, self.last.get(worker) != key, delivery, worker)
                    )
            for *_, worker in sorted(candidates):
                try:
                    reply = _request(worker, "/v1/videos/faceswaps", payload)
                    if reply.get("code") not in (0, 1, 2) or (
                        reply["code"] == 0 and reply.get("id") != job_id
                    ):
                        raise ValueError("Invalid submission reply")
                except (requests.RequestException, ValueError):
                    # The server might already have admitted the request. Never
                    # submit a second copy to a different worker on uncertainty.
                    self.submitted[job_id] = worker
                    return dict(
                        code=1,
                        id=job_id,
                        worker=worker,
                        message="Submission uncertain. Check this worker before retrying.",
                    )
                if reply["code"] == 2:
                    continue
                if reply["code"] == 0:
                    self.last[worker] = key
                    self.submitted[job_id] = worker
                # Never echo payloads, signed URLs or arbitrary server errors.
                return dict(
                    code=reply["code"],
                    id=job_id,
                    worker=worker,
                    message="Task submitted"
                    if reply["code"] == 0
                    else "Worker rejected request.",
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return dict(
                    code=2, id=job_id, worker=None, message="No worker available."
                )
            time.sleep(min(1, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="append", required=True)
    parser.add_argument(
        "--wait", type=float, default=0, help="Seconds to wait per admission"
    )
    parser.add_argument(
        "jobs", type=argparse.FileType("r"), nargs="?", default=sys.stdin
    )
    args = parser.parse_args()
    router = Router(args.worker)
    failed = False
    for line in args.jobs:
        if line.strip():
            result = router.submit(json.loads(line), args.wait)
            print(json.dumps(result), flush=True)
            failed |= result["code"] != 0
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
