"""Configuration, provenance and artifact checks shared by the benchmark CLIs."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path):
    path = Path(path).resolve(strict=True)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def default_repo():
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists() and (parent / "python").is_dir():
            return parent
    return Path.cwd()


def load_cases(manifest=None):
    # The no-argument default is retained for the historical NPZ direct runner.
    # HTTP entry points explicitly select cases_v1.json for the new RLE profile.
    document = read_json(manifest or Path(__file__).with_name("cases.json"))
    if document.get("profile") == "infra_v1_rle":
        if __package__:
            from .profile_v1 import validate_profile
        else:
            from profile_v1 import validate_profile
        validate_profile(document)
    items = document["cases"]
    cases = {item["id"]: item for item in items}
    if len(cases) != len(items):
        raise ValueError("Duplicate case IDs")
    return cases


def case_fingerprint(case):
    # Media bytes are identified separately. Absolute paths and task UUIDs must
    # not make otherwise identical cases incomparable across deployments.
    canonical = {key: case[key] for key in ("id", "media", "request")}
    request = copy.deepcopy(canonical["request"])
    for key in ("imagePath", "videoPath", "taskId"):
        request.pop(key, None)
    for obj in request.get("objects", []):
        for key in ("mask_path", "maskUrl"):
            obj.pop(key, None)
    canonical["request"] = request
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def source_record(repo):
    def git(*args):
        return (
            subprocess.check_output(
                ["git", "-C", str(repo), *args], stderr=subprocess.STDOUT
            )
            .decode("utf-8", errors="replace")
            .strip()
        )

    record = {"repo_root": str(repo)}
    try:
        record.update(
            commit=git("rev-parse", "HEAD"),
            branch=git("branch", "--show-current"),
            dirty=bool(git("status", "--porcelain")),
        )
        diff = subprocess.check_output(["git", "-C", str(repo), "diff", "HEAD", "--"])
        record["diff_sha256"] = hashlib.sha256(diff).hexdigest()
    except (OSError, subprocess.CalledProcessError) as error:
        record["error"] = str(error)
    root = repo / "python/sglang/multimodal_gen/runtime/sam3"
    digest = hashlib.sha256()
    count = 0
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".json"}:
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(bytes.fromhex(sha256(path)))
            count += 1
    record.update(sam3_tree_sha256=digest.hexdigest(), sam3_source_files=count)
    return record


def client_environment():
    return {"python": sys.version, "platform": platform.platform()}


def inspect_media(path, media):
    if media == "image":
        from PIL import Image

        with Image.open(path) as image:
            return {"width": image.width, "height": image.height}
    import cv2

    reader = cv2.VideoCapture(str(path))
    try:
        if not reader.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        return {
            "width": int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "frames": int(reader.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": float(reader.get(cv2.CAP_PROP_FPS)),
        }
    finally:
        reader.release()


def check_media(actual, expected):
    for name, value in expected.items():
        if name not in actual or abs(actual[name] - value) > 0.001:
            raise ValueError(f"Input {name}: expected {value}, got {actual.get(name)}")


def expected_frames(case):
    if case["media"] == "image":
        return [0]
    scenes = case["request"].get("scenes") or [[0, case["expected_input"]["frames"]]]
    return [frame for start, end in scenes for frame in range(start, end)]


def inspect_artifact(path, case):
    """Validate each output without retaining the full video in host memory."""
    if Path(path).suffix.lower() == ".json":
        if __package__:
            from .rle_io import inspect_rle
        else:
            from rle_io import inspect_rle
        return inspect_rle(path, case, expected_frames(case))
    import numpy as np

    frames, counts, object_ids = [], [], set()
    expected_ids = (
        sorted({obj["id"] for obj in case["request"].get("objects", [])})
        if case["request"]["mode"] == "instance"
        else None
    )

    def inspect(frame, source):
        with np.load(source, allow_pickle=False) as arrays:
            masks = arrays["masks"]
            ids = arrays["ids"]
            boxes = arrays["boxes_xyxy_pixels"]
            scores = arrays["scores"]
            shape = (
                len(ids),
                case["expected_input"]["height"],
                case["expected_input"]["width"],
            )
            if masks.shape != shape or masks.dtype != np.bool_:
                raise ValueError(f"Invalid mask shape or dtype at frame {frame}")
            if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
                raise ValueError(f"Invalid object IDs at frame {frame}")
            if boxes.shape != (len(ids), 4) or scores.shape != (len(ids),):
                raise ValueError(f"Invalid boxes or scores at frame {frame}")
            if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
                raise ValueError(f"Non-finite output at frame {frame}")
            if frame == 0 and case.get("expect_nonempty_initial_masks", False):
                if not len(ids) or not masks.any(axis=(1, 2)).all():
                    raise ValueError(
                        "This positive-target case requires nonempty masks on frame zero"
                    )
            if expected_ids is not None:
                returned_ids = set(map(int, ids))
                if not returned_ids <= set(expected_ids):
                    raise ValueError(f"Unexpected instance IDs at frame {frame}: {ids}")
                # Targets can leave later video frames. The initialization frame
                # must still contain all requested IDs; subsequent visibility is
                # recorded and checked against a saved baseline by compare.py.
                if frame == 0 and sorted(returned_ids) != expected_ids:
                    raise ValueError(f"Missing initialized IDs at frame zero: {ids}")
            object_ids.update(map(int, ids))
            frames.append(frame)
            counts.append(len(ids))

    if case["media"] == "image":
        inspect(0, path)
    else:
        with ZipFile(path) as archive:
            for name in archive.namelist():
                if name != f"{int(Path(name).stem):08d}.npz":
                    raise ValueError(f"Unexpected video archive member: {name}")
                inspect(int(Path(name).stem), io.BytesIO(archive.read(name)))
    if frames != expected_frames(case):
        raise ValueError("Output frame sequence differs from the requested scenes")
    return {
        "frames": len(frames),
        "object_ids": sorted(object_ids),
        "objects_per_frame_min": min(counts),
        "objects_per_frame_max": max(counts),
        "objects_per_frame_mean": sum(counts) / len(counts),
        "object_count_per_frame": counts,
    }


def parse_path_maps(values):
    """Explicit server=client prefixes for Docker mounts; no copying is timed."""
    mappings = []
    for value in values:
        server, separator, client = value.partition("=")
        if (
            not separator
            or not Path(server).is_absolute()
            or not Path(client).is_absolute()
        ):
            raise ValueError("Use absolute SERVER_PREFIX=CLIENT_PREFIX path maps")
        mappings.append((Path(server), Path(client).resolve()))
    return mappings


def server_to_client(path, mappings):
    path = Path(path)
    for server, client in sorted(
        mappings, key=lambda pair: len(pair[0].parts), reverse=True
    ):
        if path.is_relative_to(server):
            return client / path.relative_to(server)
    return path


def client_to_server(path, mappings):
    path = Path(path).resolve()
    for server, client in sorted(
        mappings, key=lambda pair: len(pair[1].parts), reverse=True
    ):
        if path.is_relative_to(client):
            return server / path.relative_to(client)
    return path
