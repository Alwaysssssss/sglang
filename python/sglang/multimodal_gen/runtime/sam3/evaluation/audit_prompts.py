"""Draw reviewed prompts on images/video frame zero, using CPU only."""

from __future__ import annotations

import argparse
from pathlib import Path

if __package__:
    from .common import (
        check_media,
        default_repo,
        file_record,
        inspect_media,
        load_cases,
        read_json,
        write_json,
    )
else:
    from common import (
        check_media,
        default_repo,
        file_record,
        inspect_media,
        load_cases,
        read_json,
        write_json,
    )


def draw_prompts(image, sample):
    from PIL import ImageDraw

    image = image.convert("RGB").copy()
    draw = ImageDraw.Draw(image)
    for obj, color in zip(sample["objects"], ((30, 155, 255), (255, 160, 30))):
        draw.rectangle(obj["box"], outline=color, width=3)
        x0, y0, _, _ = obj["box"]
        draw.text(
            (x0 + 4, y0 + 4),
            f"ID {obj['id']}: {obj['name']}",
            fill=color,
            stroke_width=1,
            stroke_fill="black",
        )
    x, y = sample["objects"][0]["positive_point"]
    draw.ellipse(
        (x - 6, y - 6, x + 6, y + 6), fill=(0, 255, 50), outline="black", width=2
    )
    draw.text(
        (x + 9, y), "FG 1", fill=(0, 255, 50), stroke_width=1, stroke_fill="black"
    )
    x, y = sample["background_point"]
    draw.line((x - 7, y - 7, x + 7, y + 7), fill=(255, 35, 35), width=3)
    draw.line((x - 7, y + 7, x + 7, y - 7), fill=(255, 35, 35), width=3)
    draw.text(
        (x + 9, y), "BG 0", fill=(255, 35, 35), stroke_width=1, stroke_fill="black"
    )
    draw.rectangle((0, 0, min(image.width, 800), 25), fill="black")
    draw.text(
        (6, 6),
        f"{sample['id']} | blue=primary, orange=second object | original pixel coordinates",
        fill="white",
    )
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name("cases_v1.json")
    )
    parser.add_argument("--repo-root", type=Path, default=default_repo())
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    from PIL import Image

    load_cases(args.manifest)
    document = read_json(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "profile": document["profile"],
        "review_scope": "source images and video frame zero",
        "model_output_review": "pending_first_model_run",
        "samples": [],
    }
    for sample in document["samples"]:
        source = args.repo_root / "resources/sam3/assets" / sample["asset"]
        check_media(inspect_media(source, sample["media"]), sample["expected_input"])
        if sample["media"] == "image":
            with Image.open(source) as opened:
                image = opened.convert("RGB")
        else:
            import cv2

            reader = cv2.VideoCapture(str(source))
            try:
                ok, frame = reader.read()
                if not ok:
                    raise ValueError(f"Cannot read frame zero: {source}")
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            finally:
                reader.release()
        target = args.output / f"{sample['id']}_prompts.png"
        if target.exists():
            raise FileExistsError(target)
        draw_prompts(image, sample).save(target)
        report["samples"].append(
            {**sample, "input": file_record(source), "preview": str(target)}
        )
    write_json(args.output / "prompt_audit.json", report)
    print(args.output / "prompt_audit.json")


if __name__ == "__main__":
    main()
