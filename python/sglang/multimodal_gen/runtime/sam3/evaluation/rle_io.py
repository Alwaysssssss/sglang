"""CPU-only readers and semantic checks for SAM3 image/video RLE artifacts."""

from __future__ import annotations

import json
from pathlib import Path


def read_document(path):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(document, dict) and "objects" in document:
        return "image", [(0, document["size"], document["objects"])]
    if isinstance(document, list) and document:
        return "video", [
            (item["frame"], item["size"], item["counts"]) for item in document
        ]
    raise ValueError("Expected image RLE response or a nonempty video RLE frame array")


def decode_frame(frame, size, objects, media):
    import numpy as np
    from pycocotools import mask as coco

    if type(frame) is not int or frame < 0:
        raise ValueError("Invalid absolute frame index")
    if len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("Invalid RLE dimensions")
    ids, masks, boxes, scores = [], [], [], []
    for obj in objects:
        oid = obj["id"] if media == "image" else obj["object_id"]
        if type(oid) is not int or oid in ids:
            raise ValueError("Object IDs must be distinct integers")
        encoded = (
            obj["mask"] if media == "image" else {"size": size, "counts": obj["mask"]}
        )
        if encoded["size"] != size or not isinstance(encoded["counts"], str):
            raise ValueError("RLE size/counts do not match the frame")
        mask = coco.decode({"size": size, "counts": encoded["counts"].encode("ascii")})
        if mask.shape != tuple(size):
            raise ValueError("Decoded mask dimensions differ")
        ids.append(oid)
        masks.append(mask.astype(bool))
        boxes.append(obj["bbox"])
        scores.append(obj["score"])
    count = len(ids)
    arrays = {
        "ids": np.asarray(ids, dtype=np.int64),
        "masks": np.stack(masks) if count else np.empty((0, *size), dtype=bool),
        "boxes_xyxy_pixels": np.asarray(boxes, dtype=np.float64).reshape(count, 4),
        "scores": np.asarray(scores, dtype=np.float64),
    }
    if (
        not np.isfinite(arrays["boxes_xyxy_pixels"]).all()
        or not np.isfinite(arrays["scores"]).all()
    ):
        raise ValueError("Non-finite boxes or scores")
    return arrays


def iter_frames(path, selected=None):
    # Compressed JSON is retained; dense masks are decoded one frame at a time.
    media, records = read_document(path)
    seen = set()
    previous = -1
    for frame, size, objects in records:
        if frame in seen or frame <= previous:
            raise ValueError("RLE frames must be distinct and increasing")
        seen.add(frame)
        previous = frame
        if selected is None or frame in selected:
            yield frame, decode_frame(frame, size, objects, media)


def check_audit(arrays, case):
    """Check reviewed frame-zero anchors; this is not a ground-truth score."""
    audit = case.get("prompt_audit")
    if not audit:
        return
    ids = arrays["ids"].tolist()
    masks = arrays["masks"]
    bx, by = map(int, audit["background_point"])
    if masks[:, by, bx].any():
        raise ValueError("Initial mask covers the reviewed background anchor")
    targets = audit["objects"]
    if case["request"]["mode"] == "concept":
        x, y = map(int, targets[0]["positive_point"])
        if not masks[:, y, x].any():
            raise ValueError("Concept result misses the reviewed primary target anchor")
        return
    for index, oid in enumerate(ids):
        own = next(obj for obj in targets if obj["id"] == oid)
        x, y = map(int, own["positive_point"])
        if not masks[index, y, x]:
            raise ValueError(f"Object {oid} misses its reviewed foreground anchor")
        for other in targets:
            if other["id"] != oid:
                x, y = map(int, other["positive_point"])
                if masks[index, y, x]:
                    raise ValueError(
                        f"Object {oid} also covers another target's anchor"
                    )


def inspect_rle(path, case, expected):
    import numpy as np

    frames, counts, all_ids = [], [], set()
    initial_checks = False
    expected_ids = {obj["id"] for obj in case["request"].get("objects", [])}
    height, width = (case["expected_input"][key] for key in ("height", "width"))
    for frame, arrays in iter_frames(path):
        ids, masks = arrays["ids"], arrays["masks"]
        if masks.shape[1:] != (height, width):
            raise ValueError(f"Wrong mask dimensions at frame {frame}")
        if case["request"]["mode"] == "instance":
            if not set(ids.tolist()) <= expected_ids:
                raise ValueError(f"Unexpected instance ID at frame {frame}")
            if frame == 0 and set(ids.tolist()) != expected_ids:
                raise ValueError("Missing initialized instance IDs on frame zero")
        if frame == 0:
            if case.get("expect_nonempty_initial_masks") and (
                not len(ids) or not np.any(masks, axis=(1, 2)).all()
            ):
                raise ValueError("Initial masks must be nonempty")
            check_audit(arrays, case)
            initial_checks = True
        frames.append(frame)
        counts.append(len(ids))
        all_ids.update(map(int, ids))
    if frames != expected:
        raise ValueError("RLE frame sequence differs from the selected interval")
    return {
        "frames": len(frames),
        "object_ids": sorted(all_ids),
        "objects_per_frame_min": min(counts),
        "objects_per_frame_max": max(counts),
        "objects_per_frame_mean": sum(counts) / len(counts),
        "object_count_per_frame": counts,
        "prompt_anchor_checks": (
            "passed" if initial_checks and case.get("prompt_audit") else "not_requested"
        ),
    }
