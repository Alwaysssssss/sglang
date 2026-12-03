"""Standard-library configuration and state helpers for the Docker evaluator."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path

from common import default_repo, load_cases

DEFAULT_PROFILE = Path(__file__).with_name("profiles") / "docker_35.json"
DEFAULTS = {
    "schema_version": 1,
    "name": "sam3_infra_v1",
    "manifest": "../cases_v1.json",
    "plan": "../plan_v1.json",
    "output_root": "resources/sam3/benchmarks/standard",
    "checkpoint": "resources/sam3/checkpoints/sam3.pt",
    "assets_root": "resources/sam3/assets",
    "gpu_candidates": [6, 7],
    "docker": {
        "image": "sglang-sam3:local",
        "port": 30000,
        "shm_size": "12g",
        "startup_timeout": 300,
        "client_python": "python",
        "environment": {},
        "service_args": [
            "--model-path",
            "/checkpoints/sam3.pt",
            "--num-gpus",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            "{port}",
        ],
    },
    "protocol": {
        "warmup": 1,
        "image_repeats": 10,
        "video_repeats": 3,
        "timeout": 1800,
        "poll_interval": 0.05,
        "validation": "structure",
        "keep_artifacts": "first",
        "fail_fast": True,
        "expected_runtime": {
            "compile": False,
            "threads": 8,
            "seed": 0,
            "offload_video_to_cpu": True,
        },
    },
    "visualization": "full",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    """Progress is readable even if the evaluator is interrupted mid-write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def fingerprint(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def merge(base, update, location="profile"):
    result = copy.deepcopy(base)
    for key, value in update.items():
        if key not in result:
            raise ValueError(f"Unknown {location} field: {key}")
        if isinstance(result[key], dict) and key not in {
            "environment",
            "expected_runtime",
        }:
            if not isinstance(value, dict):
                raise ValueError(f"{location}.{key} must be an object")
            result[key] = merge(result[key], value, location + "." + key)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_profile(path=DEFAULT_PROFILE, repo=None):
    path = Path(path).resolve(strict=True)
    result = merge(DEFAULTS, read(path))
    if result["schema_version"] != 1:
        raise ValueError("Unsupported profile schema_version")
    repo = Path(repo or default_repo()).resolve(strict=True)
    result["repo_root"] = str(repo)
    for key in ("manifest", "plan"):
        result[key] = str((path.parent / result[key]).resolve(strict=True))
    for key in ("output_root", "checkpoint", "assets_root"):
        result[key] = str((repo / result[key]).resolve())
    result["profile_file"] = str(path)
    validate(result)
    return result


def validate(profile):
    gpu = profile["gpu_candidates"]
    if (
        not isinstance(gpu, list)
        or not gpu
        or len(set(gpu)) != len(gpu)
        or any(type(x) is not int or x not in (6, 7) for x in gpu)
    ):
        raise ValueError("gpu_candidates must be a nonempty subset of [6, 7]")
    protocol = profile["protocol"]
    for key in ("image_repeats", "video_repeats"):
        if type(protocol[key]) is not int or protocol[key] < 1:
            raise ValueError(f"protocol.{key} must be a positive integer")
    if type(protocol["warmup"]) is not int or protocol["warmup"] < 0:
        raise ValueError("protocol.warmup must be nonnegative")
    if protocol["timeout"] <= 0 or protocol["poll_interval"] <= 0:
        raise ValueError("Timeout and polling interval must be positive")
    if not all(math.isfinite(protocol[key]) for key in ("timeout", "poll_interval")):
        raise ValueError("Timeout and polling interval must be finite")
    if not isinstance(protocol["expected_runtime"], dict):
        raise ValueError("expected_runtime must be an object")
    if protocol["validation"] not in ("structure", "prompt"):
        raise ValueError("validation must be structure or prompt")
    if protocol["keep_artifacts"] not in ("first", "all"):
        raise ValueError("keep_artifacts must be first or all")
    if profile["visualization"] not in ("full", "none"):
        raise ValueError("visualization must be full or none")
    docker = profile["docker"]
    if type(docker["port"]) is not int or not 1 <= docker["port"] <= 65535:
        raise ValueError("docker.port must be between 1 and 65535")
    if docker["startup_timeout"] <= 0:
        raise ValueError("docker.startup_timeout must be positive")
    if not math.isfinite(docker["startup_timeout"]):
        raise ValueError("docker.startup_timeout must be finite")
    if not isinstance(docker["service_args"], list) or not all(
        isinstance(x, str) for x in docker["service_args"]
    ):
        raise ValueError("docker.service_args must be a string array")
    if not isinstance(docker["environment"], dict) or not all(
        isinstance(k, str) and isinstance(v, str)
        for k, v in docker["environment"].items()
    ):
        raise ValueError("docker.environment must contain string values")


def select_cases(profile, *, case_ids=None, tasks=None, samples=None, media=None):
    available = load_cases(profile["manifest"])
    plan = read(profile["plan"])
    selected = list(case_ids or plan["case_ids"])
    if case_ids and (tasks or samples or media):
        raise ValueError("Select explicit --case IDs or task/sample/media filters")
    if len(set(selected)) != len(selected) or not set(selected) <= available.keys():
        raise ValueError("Plan contains duplicate or unknown case IDs")
    for field, values in (("task", tasks), ("sample", samples)):
        if values and not set(values) <= {item[field] for item in available.values()}:
            raise ValueError(f"Unknown {field}: {values}")
    selected = [
        cid
        for cid in selected
        if (not tasks or available[cid]["task"] in tasks)
        and (not samples or available[cid]["sample"] in samples)
        and (not media or available[cid]["media"] == media)
    ]
    if not selected:
        raise ValueError("The selection contains no cases")
    if any(available[cid]["request"]["outputs"] != ["rle"] for cid in selected):
        raise ValueError("Standard evaluation uses RLE-only cases")
    for cid in selected:
        safe_label(cid)
    return {cid: available[cid] for cid in selected}


def safe_label(label):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label):
        raise ValueError(
            "label must start with a letter/digit and use letters, digits, . _ -"
        )
    return label
