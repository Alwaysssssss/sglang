"""Compare SAM3 RLE or historical NPZ outputs, preserving frame/object identity.

The comparison uses NumPy and the standard library only. It deliberately does
not sort objects by ID or match objects by mask overlap: an ID or order change
is a comparison failure, even if the masks could otherwise be rearranged.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np

if __package__:
    from .rle_io import decode_frame, read_document
else:
    from rle_io import decode_frame, read_document

ARRAY_KEYS = ("masks", "ids", "boxes_xyxy_pixels", "scores")
FRAME_NAME = re.compile(r"[0-9]{8}\.npz\Z")
SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")


def _load_arrays(source: Any, label: str) -> dict[str, np.ndarray]:
    """Read and validate one frame, with pickle deserialization disabled."""
    with np.load(source, allow_pickle=False) as archive:
        missing = set(ARRAY_KEYS) - set(archive.files)
        if missing:
            raise ValueError(f"{label}: missing NPZ fields {sorted(missing)}")
        arrays = {key: archive[key] for key in ARRAY_KEYS}
    ids = arrays["ids"]
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError(f"{label}: ids must be a one-dimensional integer array")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{label}: duplicate object IDs")
    count = len(ids)
    masks = arrays["masks"]
    if masks.ndim != 3 or masks.shape[0] != count:
        raise ValueError(f"{label}: masks must have shape (objects, height, width)")
    if min(masks.shape[1:]) <= 0:
        raise ValueError(f"{label}: mask height and width must be positive")
    if masks.dtype.kind not in "buif" or not np.isin(masks, (0, 1)).all():
        raise ValueError(f"{label}: masks must contain only binary values")
    for key, shape in (("scores", (count,)), ("boxes_xyxy_pixels", (count, 4))):
        values = arrays[key]
        if values.shape != shape or values.dtype.kind not in "iuf":
            raise ValueError(f"{label}: {key} must be a numeric array of shape {shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"{label}: {key} contains non-finite values")
    arrays["masks"] = masks.astype(bool, copy=False)
    return arrays


def compare_arrays(
    reference: dict[str, np.ndarray], candidate: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Compare validated arrays in their original object order."""
    expected_ids = [int(value) for value in reference["ids"]]
    actual_ids = [int(value) for value in candidate["ids"]]
    report: dict[str, Any] = {
        "reference_object_ids": expected_ids,
        "candidate_object_ids": actual_ids,
        "object_ids_equal": expected_ids == actual_ids,
        "mask_shapes_equal": reference["masks"].shape == candidate["masks"].shape,
        "reference_mask_shape": list(reference["masks"].shape),
        "candidate_mask_shape": list(candidate["masks"].shape),
        "errors": [],
    }
    if not report["object_ids_equal"]:
        report["errors"].append(
            "Object IDs or their order differ; no automatic remapping was applied"
        )
    if not report["mask_shapes_equal"]:
        report["errors"].append("Mask array shapes differ")
    if report["errors"]:
        return report

    masks, other = reference["masks"], candidate["masks"]
    intersection = np.logical_and(masks, other).sum(axis=(1, 2), dtype=np.int64)
    union = np.logical_or(masks, other).sum(axis=(1, 2), dtype=np.int64)
    iou = np.divide(
        intersection,
        union,
        out=np.ones(len(expected_ids), dtype=np.float64),
        where=union != 0,
    )
    different = np.not_equal(masks, other).sum(axis=(1, 2), dtype=np.int64)
    boxes = np.abs(
        reference["boxes_xyxy_pixels"].astype(np.float64)
        - candidate["boxes_xyxy_pixels"].astype(np.float64)
    )
    scores = np.abs(
        reference["scores"].astype(np.float64) - candidate["scores"].astype(np.float64)
    )
    report.update(
        objects=len(expected_ids),
        min_iou=float(iou.min(initial=1.0)),
        different_pixels=int(different.sum()),
        max_box_delta_px=float(boxes.max(initial=0.0)),
        max_score_delta=float(scores.max(initial=0.0)),
        per_object=[
            {
                "id": object_id,
                "iou": float(iou[index]),
                "different_pixels": int(different[index]),
                "max_box_delta_px": float(boxes[index].max(initial=0.0)),
                "score_delta": float(scores[index]),
            }
            for index, object_id in enumerate(expected_ids)
        ],
    )
    return report


def _video_members(archive: ZipFile, label: str) -> list[str]:
    names = archive.namelist()
    if not names:
        raise ValueError(f"{label}: empty video archive")
    if len(set(names)) != len(names):
        raise ValueError(f"{label}: duplicate ZIP members")
    if any(FRAME_NAME.fullmatch(name) is None for name in names):
        raise ValueError(
            f"{label}: expected only eight-digit absolute-frame NPZ members"
        )
    return names


def compare_artifacts(reference: Path, candidate: Path) -> dict[str, Any]:
    """Compare one image NPZ or two video ZIPs, retaining archive frame order."""
    reference, candidate = Path(reference), Path(candidate)
    if reference.suffix.lower() != candidate.suffix.lower():
        raise ValueError(
            "Artifact types differ: expected two NPZ files or two ZIP files"
        )
    if reference.suffix.lower() == ".json":
        media, expected = read_document(reference)
        other_media, actual = read_document(candidate)
        if media != other_media:
            raise ValueError("RLE media types differ")
        expected_ids = [row[0] for row in expected]
        actual_ids = [row[0] for row in actual]
        if len(set(expected_ids)) != len(expected_ids) or len(set(actual_ids)) != len(
            actual_ids
        ):
            raise ValueError("Duplicate RLE frame indices")
        actual_map = {frame: (size, objects) for frame, size, objects in actual}
        rows = []
        for frame, size, objects in expected:
            if frame not in actual_map:
                continue
            other_size, other_objects = actual_map[frame]
            row = compare_arrays(
                decode_frame(frame, size, objects, media),
                decode_frame(frame, other_size, other_objects, media),
            )
            row["frame_index"] = frame
            rows.append(row)
        return {
            "media": media,
            "frame_ids_equal": expected_ids == actual_ids,
            "reference_frame_ids": expected_ids,
            "candidate_frame_ids": actual_ids,
            "missing_frame_ids": [f for f in expected_ids if f not in set(actual_ids)],
            "unexpected_frame_ids": [
                f for f in actual_ids if f not in set(expected_ids)
            ],
            "frames": rows,
            "errors": (
                []
                if expected_ids == actual_ids
                else ["Absolute RLE frame indices/order differ"]
            ),
        }
    if reference.suffix.lower() == ".npz":
        row = compare_arrays(
            _load_arrays(reference, str(reference)),
            _load_arrays(candidate, str(candidate)),
        )
        row["frame_index"] = None
        return {
            "media": "image",
            "frame_ids_equal": True,
            "frames": [row],
            "errors": [],
        }
    if reference.suffix.lower() != ".zip":
        raise ValueError("Unsupported artifact type; expected .npz or .zip")

    with ZipFile(reference) as expected, ZipFile(candidate) as actual:
        expected_names = _video_members(expected, str(reference))
        actual_names = _video_members(actual, str(candidate))
        expected_frames = [int(Path(name).stem) for name in expected_names]
        actual_frames = [int(Path(name).stem) for name in actual_names]
        frames_equal = expected_names == actual_names
        errors = (
            [] if frames_equal else ["Absolute frame IDs or archive frame order differ"]
        )
        rows = []
        actual_set = set(actual_names)
        for name in expected_names:
            if name not in actual_set:
                continue
            row = compare_arrays(
                _load_arrays(io.BytesIO(expected.read(name)), f"{reference}!{name}"),
                _load_arrays(io.BytesIO(actual.read(name)), f"{candidate}!{name}"),
            )
            row["frame_index"] = int(Path(name).stem)
            rows.append(row)
    return {
        "media": "video",
        "frame_ids_equal": frames_equal,
        "reference_frame_ids": expected_frames,
        "candidate_frame_ids": actual_frames,
        "missing_frame_ids": [
            frame for frame in expected_frames if frame not in set(actual_frames)
        ],
        "unexpected_frame_ids": [
            frame for frame in actual_frames if frame not in set(expected_frames)
        ],
        "frames": rows,
        "errors": errors,
    }


def _thresholds(
    min_iou: float,
    max_box_delta: float,
    max_score_delta: float,
    max_different_pixels: int | None,
) -> dict[str, Any]:
    if not math.isfinite(min_iou) or not 0 <= min_iou <= 1:
        raise ValueError("min_iou must be finite and between zero and one")
    for name, value in (
        ("max_box_delta", max_box_delta),
        ("max_score_delta", max_score_delta),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if max_different_pixels is not None and max_different_pixels < 0:
        raise ValueError("max_different_pixels must be non-negative")
    return {
        "min_iou": min_iou,
        "max_box_delta_px": max_box_delta,
        "max_score_delta": max_score_delta,
        "max_different_pixels": max_different_pixels,
    }


def _summarize(report: dict[str, Any], thresholds: dict[str, Any]) -> None:
    rows = report["frames"]
    valid = [row for row in rows if not row["errors"]]
    metrics = {
        "frames_compared": len(valid),
        "object_observations": sum(row["objects"] for row in valid),
        "min_iou": min((row["min_iou"] for row in valid), default=1.0),
        "different_pixels": sum(row["different_pixels"] for row in valid),
        "max_box_delta_px": max(
            (row["max_box_delta_px"] for row in valid), default=0.0
        ),
        "max_score_delta": max((row["max_score_delta"] for row in valid), default=0.0),
    }
    failures = []
    if metrics["min_iou"] < thresholds["min_iou"]:
        failures.append("Mask IoU is below min_iou")
    if metrics["max_box_delta_px"] > thresholds["max_box_delta_px"]:
        failures.append("Box delta exceeds max_box_delta_px")
    if metrics["max_score_delta"] > thresholds["max_score_delta"]:
        failures.append("Score delta exceeds max_score_delta")
    limit = thresholds["max_different_pixels"]
    if limit is not None and metrics["different_pixels"] > limit:
        failures.append("Different-pixel count exceeds max_different_pixels")
    report["metrics"] = metrics
    report["thresholds"] = thresholds
    report["threshold_failures"] = failures
    report["passed"] = not report["errors"] and len(valid) == len(rows) and not failures


def _resolve_input(path: Path) -> tuple[Path, dict[str, Any] | None]:
    """Locate a run's copied artifact or accept an explicit NPZ/ZIP file."""
    if path.is_file():
        if path.suffix.lower() not in (".json", ".npz", ".zip"):
            raise ValueError(f"{path}: expected a run directory or an NPZ/ZIP artifact")
        return path, None
    if not path.is_dir():
        raise ValueError(f"{path}: input does not exist")
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{path}: run directory is missing manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError(f"{manifest_path}: expected manifest schema_version 1")
    artifacts = manifest.get("artifacts")
    artifact_name = (
        (artifacts.get("rle") or artifacts.get("npz"))
        if isinstance(artifacts, dict)
        else None
    )
    if not isinstance(artifact_name, str) or not artifact_name:
        raise ValueError(
            f"{manifest_path}: artifacts.npz must name the copied artifact"
        )
    relative = Path(artifact_name)
    if relative.is_absolute():
        raise ValueError(
            f"{manifest_path}: artifacts.npz must be relative to the run directory"
        )
    artifact = (path / relative).resolve()
    if not artifact.is_relative_to(path.resolve()):
        raise ValueError(f"{manifest_path}: artifacts.npz escapes the run directory")
    if not artifact.is_file():
        raise ValueError(f"{manifest_path}: artifact does not exist: {artifact_name}")
    return artifact, manifest


def _provenance_fields(manifest: dict[str, Any], label: str) -> dict[str, Any]:
    for section in ("input", "checkpoint"):
        if not isinstance(manifest.get(section), dict):
            raise ValueError(f"{label}: missing provenance section {section}")
    fields = {
        "case_id": manifest.get("case_id"),
        "case_sha256": manifest.get("case_sha256"),
        "input.sha256": manifest.get("input", {}).get("sha256"),
        "checkpoint.sha256": manifest.get("checkpoint", {}).get("sha256"),
    }
    for name, value in fields.items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"{label}: missing provenance field {name}")
        if name.endswith("sha256"):
            if SHA256.fullmatch(value) is None:
                raise ValueError(f"{label}: {name} must be a SHA-256 hex digest")
            fields[name] = value.lower()
    if "seed_masks" in manifest:
        seeds = manifest["seed_masks"]
        if not isinstance(seeds, list):
            raise ValueError(f"{label}: seed_masks must be a list of file records")
        hashes = []
        for index, seed in enumerate(seeds):
            value = seed.get("sha256") if isinstance(seed, dict) else None
            if not isinstance(value, str) or SHA256.fullmatch(value) is None:
                raise ValueError(
                    f"{label}: seed_masks[{index}].sha256 must be a SHA-256 hex digest"
                )
            hashes.append(value.lower())
        # Keep prompt order and compare content identity, not machine paths.
        fields["seed_masks.sha256"] = hashes
    return fields


def compare_paths(
    reference: Path,
    candidate: Path,
    *,
    min_iou: float = 1.0,
    max_box_delta: float = 0.0,
    max_score_delta: float = 0.0,
    max_different_pixels: int | None = None,
) -> dict[str, Any]:
    """Compare runs with matching case, asset, checkpoint, and seed-mask hashes.

    Two direct artifact files are also supported, with provenance explicitly
    marked as unchecked. Source commits may differ: comparing such revisions
    is the purpose of this tool. Manifest hashes describe the recorded run and
    are not recalculated from paths on the machine running this comparison.
    """
    reference, candidate = Path(reference), Path(candidate)
    thresholds = _thresholds(
        min_iou, max_box_delta, max_score_delta, max_different_pixels
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "reference": str(reference),
        "candidate": str(candidate),
        "thresholds": thresholds,
        "passed": False,
        "errors": [],
    }
    try:
        expected_path, expected_manifest = _resolve_input(reference)
        actual_path, actual_manifest = _resolve_input(candidate)
        report["artifacts"] = {
            "reference": str(expected_path),
            "candidate": str(actual_path),
        }
        if (expected_manifest is None) != (actual_manifest is None):
            raise ValueError(
                "Compare two run directories or two direct artifacts, not one of each"
            )
        report["provenance_checked"] = expected_manifest is not None
        if expected_manifest is not None and actual_manifest is not None:
            report["comparison_scope"] = "run"
            expected_fields = _provenance_fields(expected_manifest, str(reference))
            actual_fields = _provenance_fields(actual_manifest, str(candidate))
            differences = {
                key: {
                    "reference": expected_fields.get(key),
                    "candidate": actual_fields.get(key),
                }
                for key in sorted(expected_fields.keys() | actual_fields.keys())
                if expected_fields.get(key) != actual_fields.get(key)
            }
            report["provenance"] = {
                "reference": expected_fields,
                "candidate": actual_fields,
                "differences": differences,
            }
            if differences:
                report["status"] = "incomparable"
                report["errors"].append(
                    "Run case, input, or checkpoint identity differs"
                )
                return report
        else:
            report["comparison_scope"] = "artifacts_only"
        report.update(compare_artifacts(expected_path, actual_path))
        _summarize(report, thresholds)
        report["status"] = "passed" if report["passed"] else "failed"
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError) as error:
        report["status"] = "error"
        report["errors"].append(str(error))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, help="Also save the JSON report to this file"
    )
    parser.add_argument("--min-iou", type=float, default=1.0)
    parser.add_argument(
        "--max-box-delta",
        type=float,
        default=0.0,
        help="Maximum box coordinate delta in pixels",
    )
    parser.add_argument("--max-score-delta", type=float, default=0.0)
    parser.add_argument(
        "--max-different-pixels",
        type=int,
        help="Maximum total number of different mask pixels",
    )
    args = parser.parse_args(argv)
    try:
        report = compare_paths(
            args.reference,
            args.candidate,
            min_iou=args.min_iou,
            max_box_delta=args.max_box_delta,
            max_score_delta=args.max_score_delta,
            max_different_pixels=args.max_different_pixels,
        )
    except ValueError as error:
        parser.error(str(error))
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        except OSError as error:
            parser.error(f"Could not write comparison report: {error}")
    print(text)
    if report["status"] == "error":
        return 2
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
