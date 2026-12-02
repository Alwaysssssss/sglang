"""Encode a numeric JPEG sequence once, then freeze the MP4 as benchmark input."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from uuid import uuid4

if __package__:
    from .common import file_record, sha256, utc_now, write_json
else:
    from common import file_record, sha256, utc_now, write_json


def prepare(frame_dir, output, fps, expected_count=None):
    import cv2

    frame_dir, output = frame_dir.resolve(strict=True), output.resolve()
    metadata_path = output.with_suffix(".conversion.json")
    if output.exists() or metadata_path.exists():
        raise FileExistsError(
            "Output or conversion manifest already exists; use a new output path"
        )
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be positive and finite")
    files = list(frame_dir.glob("*.jpg"))
    if not files or any(not path.stem.isdigit() for path in files):
        raise ValueError("Expected numeric JPEG names, starting at zero")
    files.sort(key=lambda path: int(path.stem))
    if [int(path.stem) for path in files] != list(range(len(files))):
        raise ValueError("Frame indices must be contiguous from zero")
    if expected_count is not None and len(files) != expected_count:
        raise ValueError(f"Expected {expected_count} frames, found {len(files)}")
    first = cv2.imread(str(files[0]))
    if first is None:
        raise ValueError(f"Cannot decode {files[0]}")
    height, width = first.shape[:2]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + f".partial-{uuid4().hex}.mp4")
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    frames = []
    try:
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not open the MPEG-4 encoder")
        for index, path in enumerate(files):
            image = first if index == 0 else cv2.imread(str(path))
            if image is None or image.shape != (height, width, 3):
                raise ValueError(f"Invalid frame or changed dimensions: {path}")
            writer.write(image)
            frames.append({"index": index, "name": path.name, "sha256": sha256(path)})
        writer.release()
        # A CPU decode verifies the written stream, not just container metadata.
        reader = cv2.VideoCapture(str(temporary))
        decoded = 0
        try:
            actual_fps = reader.get(cv2.CAP_PROP_FPS)
            while True:
                ok, image = reader.read()
                if not ok:
                    break
                if image.shape != (height, width, 3):
                    raise ValueError("Encoded video dimensions changed")
                decoded += 1
        finally:
            reader.release()
        if decoded != len(files) or abs(actual_fps - fps) > 0.001:
            raise ValueError(
                f"Encoded video verification failed: {decoded} frames, {actual_fps} FPS"
            )
        temporary.rename(output)
        manifest = {
            "schema_version": 1,
            "created_at": utc_now(),
            "source_directory": str(frame_dir),
            "fps": fps,
            "fps_basis": "Benchmark convention matching bedroom.mp4; original sequence FPS unavailable",
            "frames": len(files),
            "width": width,
            "height": height,
            "duration_seconds": len(files) / fps,
            "encoder": {
                "library": "opencv",
                "version": cv2.__version__,
                "fourcc": "mp4v",
            },
            "encoding_note": "Lossy MPEG-4 encoding; use this frozen MP4 for all baseline and candidate runs",
            "source_frames": frames,
            "source_sequence_sha256": hashlib.sha256(
                "\n".join(
                    f"{item['index']}:{item['sha256']}" for item in frames
                ).encode()
            ).hexdigest(),
            "output": file_record(output),
            "verified_decoded_frames": decoded,
        }
        write_json(metadata_path, manifest)
        return manifest
    finally:
        writer.release()
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fps", required=True, type=float)
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    result = prepare(args.frames, args.output, args.fps, args.expected_count)
    print(
        f"Created {result['output']['path']}: {result['frames']} frames, {result['fps']} FPS, {result['width']}x{result['height']}"
    )
    print(f"SHA256: {result['output']['sha256']}")


if __name__ == "__main__":
    main()
