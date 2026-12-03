"""Render a saved RLE run after timing; this command never runs the model."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

if __package__:
    from .common import default_repo, read_json, sha256, write_json
    from .rle_io import iter_frames, read_document
else:
    from common import default_repo, read_json, sha256, write_json
    from rle_io import iter_frames, read_document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--source", type=Path, help="Same media bytes at another location"
    )
    parser.add_argument("--frames", nargs="+", type=int)
    args = parser.parse_args()
    from PIL import Image, ImageDraw

    run = args.run.resolve(strict=True)
    manifest = read_json(run / "manifest.json")
    if manifest.get("status") not in {"completed", "preflight_passed"}:
        raise ValueError("Preview requires a completed run")
    artifact = (run / manifest["artifacts"]["rle"]).resolve(strict=True)
    if (
        not artifact.is_relative_to(run)
        or sha256(artifact) != manifest["artifact_sha256"]
    ):
        raise ValueError("Saved RLE artifact changed")
    source = (args.source or Path(manifest["input"]["path"])).resolve(strict=True)
    if sha256(source) != manifest["input"]["sha256"]:
        raise ValueError("Preview source differs from the benchmark input")
    media, records = read_document(artifact)
    ids = [row[0] for row in records]
    selected = set(args.frames or [ids[0], ids[len(ids) // 2], ids[-1]])
    if not selected <= set(ids):
        raise ValueError("Requested preview frame is absent from the RLE")
    output = (
        args.output or default_repo() / "resources/sam3/benchmarks/previews" / run.name
    )
    output.mkdir(parents=True, exist_ok=False)
    # Share only the pure renderer; importing this file does not import SGLang.
    spec = importlib.util.spec_from_file_location(
        "_sam3_preview_renderer", Path(__file__).resolve().parents[1] / "artifacts.py"
    )
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    reader = None
    panels = []
    try:
        if media == "video":
            import cv2

            reader = cv2.VideoCapture(str(source))
            if not reader.isOpened():
                raise ValueError("Cannot open source video")
        for frame, arrays in iter_frames(artifact, selected):
            if media == "image":
                with Image.open(source) as opened:
                    image = opened.convert("RGB")
            else:
                reader.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, pixels = reader.read()
                if not ok:
                    raise ValueError(f"Cannot read source frame {frame}")
                image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
            result = {
                "ids": arrays["ids"],
                "masks": arrays["masks"],
                "boxes": arrays["boxes_xyxy_pixels"],
                "scores": arrays["scores"],
            }
            rendered = renderer.overlay_rgb(image, result)
            rendered.save(output / f"frame_{frame:08d}.png")
            panel = rendered.copy()
            panel.thumbnail((960, 720))
            ImageDraw.Draw(panel).text(
                (8, 8),
                f"frame {frame}",
                fill="white",
                stroke_width=2,
                stroke_fill="black",
            )
            panels.append(panel)
    finally:
        if reader is not None:
            reader.release()
    sheet = Image.new(
        "RGB", (sum(p.width for p in panels), max(p.height for p in panels))
    )
    x = 0
    for panel in panels:
        sheet.paste(panel, (x, 0))
        x += panel.width
    sheet.save(output / "preview.png")
    write_json(
        output / "preview.json",
        {
            "source_run": str(run),
            "frames": sorted(selected),
            "timing": "outside_benchmark",
            "source": str(source),
        },
    )
    print(output / "preview.png")


if __name__ == "__main__":
    main()
