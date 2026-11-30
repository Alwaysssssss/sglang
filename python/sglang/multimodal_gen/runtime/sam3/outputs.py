"""Serialize native SAM3 masks without resizing or thresholding them again."""

import csv
import io
import json
from contextlib import ExitStack
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pycocotools import mask as coco

from .artifacts import overlay_rgb, save_arrays, validate_result


def decode_mask(encoded):
    # Validate compressed runs before passing caller data to the native decoder.
    height, width = encoded["size"]
    counts = encoded["counts"]
    runs = []
    index = total = 0
    while index < len(counts):
        value = shift = 0
        while True:
            if index == len(counts) or shift > 60:
                raise ValueError("Invalid RLE run")
            c = ord(counts[index]) - 48
            index += 1
            if not 0 <= c <= 63:
                raise ValueError("Invalid RLE character")
            value |= (c & 31) << shift
            shift += 5
            if not c & 32:
                if c & 16:
                    value -= 1 << shift
                break
        if len(runs) > 2:
            value += runs[-2]
        total += value
        if value < 0 or total > height * width:
            raise ValueError("Invalid RLE length")
        runs.append(value)
    if total != height * width or min(height, width) <= 0:
        raise ValueError("Invalid RLE dimensions")
    return coco.decode(
        {"size": [height, width], "counts": counts.encode("ascii")}
    ).astype(bool)


def encode_mask(mask):
    encoded = coco.encode(np.asfortranarray(mask, dtype=np.uint8))
    return {"size": encoded["size"], "counts": encoded["counts"].decode("ascii")}


def image_output(image, result, outputs, out, legacy):
    validate_result(result, image.height, image.width)
    if legacy:
        return {"code": 0, "msg": "", **encode_mask(result["masks"][0])}
    objects = []
    files = {}
    for oid, score, box, mask in zip(
        result["ids"], result["scores"], result["boxes"], result["masks"]
    ):
        obj = {"id": int(oid), "bbox": box.tolist(), "score": float(score)}
        if "rle" in outputs:
            obj["mask"] = encode_mask(mask)
        if "png" in outputs:
            name = f"mask_{int(oid)}"
            path = out / f"{name}.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(path)
            files[name] = str(path)
        objects.append(obj)
    if "npz" in outputs:
        path = out / "masks.npz"
        save_arrays(path, result)
        files["npz"] = str(path)
    if "overlay" in outputs:
        path = out / "overlay.png"
        overlay_rgb(image, result).save(path)
        files["overlay"] = str(path)
    return {"size": [image.height, image.width], "objects": objects, "artifacts": files}


class VideoOutput:
    def __init__(self, out, outputs, source, info, legacy):
        self.stack = ExitStack()
        self.files = {}
        self.count = 0
        self.info = info
        self.legacy = legacy
        self.rle = self.csv = self.archive = self.writer = None
        self.capture = None
        self.next_index = 0
        try:
            if "rle" in outputs:
                path = out / "masks.json"
                self.rle = self.stack.enter_context(path.open("w", encoding="utf-8"))
                self.rle.write("[")
                self.files["masks"] = str(path)
            if "csv" in outputs:
                path = out / "bbox.csv"
                stream = self.stack.enter_context(
                    path.open("w", encoding="utf-8-sig", newline="")
                )
                self.csv = csv.writer(stream)
                self.csv.writerow(
                    ["frame", "bboxes"]
                    if legacy
                    else ["frame", "object_id", "bbox", "score"]
                )
                self.files["bboxs"] = str(path)
            if "npz" in outputs:
                path = out / "frames.zip"
                self.archive = self.stack.enter_context(ZipFile(path, "w"))
                self.files["npz"] = str(path)
            if "overlay" in outputs:
                import cv2

                path = out / "overlay.mp4"
                self.capture = cv2.VideoCapture(source)
                self.stack.callback(self.capture.release)
                self.writer = cv2.VideoWriter(
                    str(path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    info["fps"],
                    (info["width"], info["height"]),
                )
                self.stack.callback(self.writer.release)
                if not self.capture.isOpened() or not self.writer.isOpened():
                    raise RuntimeError("Could not open overlay video")
                self.files["overlay"] = str(path)
        except BaseException:
            self.stack.close()
            raise

    def write(self, frame, result):
        height, width = self.info["height"], self.info["width"]
        validate_result(result, height, width)
        entries, boxes = [], []
        for oid, box, score, mask in zip(
            result["ids"], result["boxes"], result["scores"], result["masks"]
        ):
            if self.rle or self.legacy:
                encoded = encode_mask(mask)
                entry = {"object_id": int(oid), "mask": encoded["counts"]}
                if self.legacy:
                    x, y, w, h = map(int, coco.toBbox(encoded))
                    boxes.append([x, y, x + w, y + h])
                else:
                    entry.update(bbox=box.tolist(), score=float(score))
                entries.append(entry)
            if self.csv and not self.legacy:
                self.csv.writerow(
                    [frame, int(oid), json.dumps(box.tolist()), float(score)]
                )
        if self.csv and self.legacy:
            self.csv.writerow([frame, json.dumps(boxes)])
        if self.rle:
            if self.count:
                self.rle.write(",")
            json.dump(
                {"frame": frame, "size": [height, width], "counts": entries}, self.rle
            )
        if self.archive:
            data = io.BytesIO()
            save_arrays(data, result)
            self.archive.writestr(f"{frame:08d}.npz", data.getvalue())
        if self.writer is not None:
            import cv2

            if self.next_index != frame:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, pixels = self.capture.read()
            if not ok:
                raise RuntimeError(f"Could not read source frame {frame}")
            image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
            rendered = np.array(overlay_rgb(image, result))
            self.writer.write(cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
            self.next_index = frame + 1
        self.count += 1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.rle and exc is None:
                self.rle.write("]")
        finally:
            self.stack.close()
