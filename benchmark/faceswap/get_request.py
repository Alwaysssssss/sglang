#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read the normalized, redacted request for an admitted FaceSwap task."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path


def read_request(path, task_id):
    uri = path.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as db:
        row = db.execute(
            "SELECT request_json FROM tasks WHERE task_id=?", (task_id,)
        ).fetchone()
    if row is None:
        raise ValueError(f"Task not found: {task_id}")
    return json.loads(row[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_id")
    parser.add_argument("--db", type=Path, help="Default: OUT_ROOT/queue.sqlite3")
    location = parser.add_mutually_exclusive_group()
    location.add_argument(
        "--container", help="Read inside a running FaceSwap container"
    )
    location.add_argument(
        "--local", action="store_true", help="Read directly on the host (default)"
    )
    parser.add_argument(
        "--redact",
        action="store_true",
        help="Credentials are always redacted before storage",
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="Write a new file with permissions 0600"
    )
    args = parser.parse_args()
    try:
        if args.container:
            command = [
                "docker",
                "exec",
                args.container,
                "/opt/conda/bin/python",
                "/sglang/benchmark/faceswap/get_request.py",
                "--local",
            ]
            if args.db:
                command.extend(["--db", str(args.db)])
            result = subprocess.run(
                [*command, "--", args.task_id],
                capture_output=True,
                check=False,
                text=True,
                timeout=30,
            )
            if result.returncode:
                raise ValueError(result.stderr.strip() or "Cannot read request")
            data = json.loads(result.stdout)
        else:
            default = Path(__file__).resolve().parents[2] / "outputs/faceswap"
            path = (
                args.db or Path(os.environ.get("OUT_ROOT", default)) / "queue.sqlite3"
            )
            data = read_request(path, args.task_id)
        text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as output:
                output.write(text)
        else:
            sys.stdout.write(text)
    except (OSError, sqlite3.Error, ValueError, subprocess.TimeoutExpired) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
