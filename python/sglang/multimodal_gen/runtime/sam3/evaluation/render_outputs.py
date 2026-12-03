"""Render a saved RLE run into one original-size PNG or a complete MP4.

No model calls, mask edits, object matching, or quality review are performed.
Run after measurement; CPU rendering and encoding are outside benchmark timing.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
from pathlib import Path

from common import read_json
from rle_io import iter_frames


def render_run(run, output, source=None):
    from PIL import Image

    run, output = Path(run), Path(output)
    manifest = read_json(run / "manifest.json")
    source = Path(source or manifest["input"]["path"])
    artifact = run / manifest["artifacts"]["rle"]
    output.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location(
        "_sam3_original_output_renderer",
        Path(__file__).resolve().parents[1] / "artifacts.py",
    )
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)

    def overlay(image, arrays):
        return renderer.overlay_rgb(
            image,
            {
                "ids": arrays["ids"],
                "masks": arrays["masks"],
                "boxes": arrays["boxes_xyxy_pixels"],
                "scores": arrays["scores"],
            },
        )

    media = read_json(run / "case.json")["media"]
    if media == "image":
        _, arrays = next(iter_frames(artifact))
        with Image.open(source) as image:
            rendered = overlay(image.convert("RGB"), arrays)
        target = output / "overlay.png"
        rendered.save(target)
        return target

    import cv2

    cv2.setNumThreads(1)
    meta = manifest["input"]["metadata"]
    target = output / "overlay.mp4"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{meta['width']}x{meta['height']}",
        "-framerate",
        str(meta["fps"]),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    reader = cv2.VideoCapture(str(source))
    next_frame = 0
    with (output / "encode.log").open("w") as log:
        encoder = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=log,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        try:
            for frame, arrays in iter_frames(artifact):
                if next_frame != frame:
                    reader.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, pixels = reader.read()
                if not ok:
                    raise RuntimeError(f"Cannot read source video frame {frame}")
                next_frame = frame + 1
                image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
                encoder.stdin.write(overlay(image, arrays).tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(f"FFmpeg failed; see {output / 'encode.log'}")
        except BaseException:
            encoder.kill()
            encoder.wait()
            raise
        finally:
            reader.release()
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--source", type=Path, help="Same source media at another location"
    )
    args = parser.parse_args()
    print(render_run(args.run, args.output, args.source))


if __name__ == "__main__":
    main()
