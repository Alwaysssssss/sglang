# SPDX-License-Identifier: Apache-2.0
"""Prepare and validate the source, guide and reference for a FaceSwap request."""

import hashlib
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from itertools import chain, islice
from pathlib import Path

from .frames import BUCKETS, MAX_FRAMES, frame_buckets, reflect_frames


def _version(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _digest(path, version, limit):
    if version[2] > limit:
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _check_version(path, expected, label):
    if _version(path) != expected:
        raise RuntimeError(f"{label} changed during FaceSwap preparation")


@dataclass(frozen=True)
class _Video:
    key: tuple
    metadata: str
    source: bytes
    guide: bytes


def _png(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


@dataclass(frozen=True)
class _Head:
    digest: bytes | None
    size: tuple[int, int]
    source: bytes
    padded: bytes


def _check_video(prep, path, count, rate, size):
    n, avg, w, h = prep.probe_frames(str(path))
    if n != count or (h, w) != tuple(size) or Fraction(avg) != Fraction(rate):
        raise RuntimeError(f"{path}: invalid video {n} frames {w}x{h} @ {avg}")


def _write_video(pool, prep, folder, video, frames, rate, *, shared=False):
    """Use the image's transforms and encoders with ordered, independent work."""
    import numpy as np

    height, width = video["size"]
    if frames.shape[1:3] != (height, width):
        # Keep the image's PIL resampler and crop rounding, including edge cases.
        def resize(chunk):
            return prep.prepare_guide_frames(chunk, height, width)

        parts = np.array_split(frames, min(len(frames), 8))
        frames = np.concatenate(list(pool.map(resize, parts)))

    if shared:
        from .media import encode_frames

        frames = np.ascontiguousarray(frames)
    else:
        encode_frames = prep.encode_frames

    def write(name, fps, passthrough, count):
        path = str(folder / name)
        if passthrough:
            shutil.copyfile(video["source"]["video"], path)
        else:
            encode_frames(reflect_frames(frames, count), path, fps)
        _check_video(prep, path, count, fps, video["size"])

    # Only the legacy encoder builds a separate bytes object per stream.
    (bucket,) = frame_buckets(video["num_frames"])
    guide = None
    if shared or frames.nbytes <= (256 << 20) or video["gt_passthrough"]:
        guide = pool.submit(write, "guide.mp4", prep.FPS, False, bucket)
    write("input.mp4", rate, video["gt_passthrough"], video["num_frames"])
    if guide is not None:
        guide.result()
    else:
        write("guide.mp4", prep.FPS, False, bucket)


def _prepare_head(path, digest, size, prep, cached=None):
    from PIL import Image, ImageOps

    # Copies of a head can live in different source-video directories.
    size = tuple(size)
    if cached is not None and cached.digest == digest and cached.size == size:
        with Image.open(BytesIO(cached.padded)) as image:
            return cached, image.convert("RGB"), True
    with Image.open(path) as image:
        source = ImageOps.exif_transpose(image).convert("RGB")
    height, width = size
    padded = prep.pad_to_canvas(source, width, height)
    return _Head(digest, size, _png(source), _png(padded)), padded, False


def _job_folder(request, pair, args):
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", pair["pair_id"])
        or pair["video"] != str(request.video)
        or pair[args.head_field] != str(request.head)
        or request.video.resolve(strict=True) != request.video
        or request.head.resolve(strict=True) != request.head
        or args.num_frames != "auto"
        or pair.get("ref_image")
    ):
        raise ValueError("Expected a validated FaceSwap video and head pair")

    folder = Path(args.out_dir).absolute() / pair["pair_id"]
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected a fresh FaceSwap job directory")
    for name in ("input.mp4", "guide.mp4", "head.png", "inputs", "chunks", "pair.json"):
        target = folder / name
        if target.is_symlink() or target.exists():
            raise FileExistsError(target)
    return folder


def _video_metadata(pair, args, prep, stream, rate, h, w):
    n = pair["num_frames"]
    width, height = prep.fit_canvas(w, h, *args.box)
    same_size = (w, h) == (width, height)
    passthrough = False
    if same_size:
        # PyAV has already rotated the frames to display orientation.
        # A coded landscape stream may now have a portrait canvas.
        passthrough = (
            int(stream["nb_read_frames"]),
            stream["width"],
            stream["height"],
        ) == (n, width, height)
    return {
        "size": [height, width],
        "num_frames": n,
        "fps": str(rate),
        "gt_passthrough": passthrough,
        "source": {
            "video": pair["video"],
            "width": w,
            "height": h,
            "fps": str(rate),
            "frames": [0, n],
            "crop_box_xyxy": prep.guide_crop_box(w, h, width, height),
        },
    }


def _chunks(folder, n):
    for index, bucket in enumerate(frame_buckets(n)):
        start = index * MAX_FRAMES
        root = folder / "chunks" / f"{index:05d}" if n > MAX_FRAMES else folder
        yield {
            "start": start,
            "valid_frames": min(n - start, MAX_FRAMES),
            "num_frames": bucket,
            "guide_video_path": str(root / "guide.mp4"),
            "save_result_path": str(root / "headswap_24fps.mp4"),
        }


def _prepare_long_video(folder, pair, args, prep, stream):
    """Decode in order once. Hold at most one resized H3 chunk and a small decode batch."""
    import av
    import numpy as np

    from .media import encode_frames, rgb_writer

    with av.open(pair["video"]) as container, ThreadPoolExecutor(max_workers=8) as pool:
        track = container.streams.video[0]
        track.thread_type = "AUTO"
        rate = track.average_rate or track.guessed_rate
        decoder = container.decode(track)
        first = next(decoder)
        turns = round(first.rotation / 90.0) % 4
        h, w = first.height, first.width
        if turns % 2:
            h, w = w, h
        video = _video_metadata(pair, args, prep, stream, rate, h, w)
        height, width = video["size"]

        def transform(frame):
            rgb = frame.to_ndarray(format="rgb24")
            if turns:
                rgb = np.rot90(rgb, k=-turns)
            return prep.prepare_guide_frames(rgb[None], height, width)[0]

        source = folder / "input.mp4"
        if video["gt_passthrough"]:
            shutil.copyfile(pair["video"], source)
            writer = nullcontext()
        else:
            writer = rgb_writer(source, rate, video["size"])
        frames = chain((first,), decoder)
        buffer = np.empty((MAX_FRAMES, height, width, 3), dtype=np.uint8)
        with writer as pipe:
            for chunk in _chunks(folder, video["num_frames"]):
                n = chunk["valid_frames"]
                for start in range(0, n, 8):
                    count = min(8, n - start)
                    batch = list(islice(frames, count))
                    if len(batch) != count:
                        raise RuntimeError(
                            "Source video ended before the requested frame count"
                        )
                    for offset, rgb in enumerate(pool.map(transform, batch), start):
                        buffer[offset] = rgb
                if pipe is not None:
                    pipe.write(memoryview(buffer[:n]).cast("B"))
                path = Path(chunk["guide_video_path"])
                path.parent.mkdir(parents=True)
                bucket = chunk["num_frames"]
                encode_frames(reflect_frames(buffer[:n], bucket), path, prep.FPS)
                _check_video(prep, path, bucket, prep.FPS, video["size"])
    _check_video(prep, source, video["num_frames"], rate, video["size"])
    return video


def _publish(folder, pair, args, prep, video, head, details):
    inputs = folder / "inputs"
    inputs.mkdir()
    head_src = pair[args.head_field]
    padded_path = inputs / "head_ref_padded.png"
    with (folder / "head.png").open("xb") as stream:
        stream.write(head.source)
    with padded_path.open("xb") as stream:
        stream.write(head.padded)
    prompt = inputs / "prompt.txt"
    (inputs / "face_details.txt").write_text(details, encoding="utf-8")
    prompt.write_text(prep.build_headswap_prompt(details), encoding="utf-8")
    n = video["num_frames"]
    row = {
        "pair_id": pair["pair_id"],
        "head_field": args.head_field,
        "head_image": str(Path(head_src).absolute()),
        "image_path": str(padded_path),
        "guide_video_path": str(folder / "guide.mp4") if n <= MAX_FRAMES else None,
        "input_video_path": str(folder / "input.mp4"),
        "prompt_path": str(prompt),
        **video,
        "face_details": details,
        "save_result_path": str(folder / "headswap_24fps.mp4")
        if n <= MAX_FRAMES
        else None,
    }
    if n not in BUCKETS:
        row["chunks"] = list(_chunks(folder, n))
    for path, data in ((inputs / "inputs.json", row), (folder / "pair.json", pair)):
        with path.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False)
    return row


def _prepare_new(
    request, pair, args, folder, prep, describer, *, parallel, digest=None, cached=None
):
    pair["num_frames"], stream = request.probe_source()
    n = pair["num_frames"]
    if n > MAX_FRAMES:
        video = _prepare_long_video(folder, pair, args, prep, stream)
        head, padded, hit = _prepare_head(
            request.head, digest, video["size"], prep, cached
        )
        return video, head, hit, describer(padded, args.seed)

    frames, rate = prep.decode_first_frames(pair["video"], n)
    video = _video_metadata(pair, args, prep, stream, rate, *frames.shape[1:3])
    head_args = (request.head, digest, video["size"], prep, cached)
    # One coordinator and at most eight resize workers. Keep the GPU on the
    # caller and join all writers before publishing either metadata file.
    with ThreadPoolExecutor(max_workers=9) as pool:
        if parallel:
            writer = pool.submit(
                _write_video, pool, prep, folder, video, frames, rate, shared=True
            )
            del frames  # Only the writer needs to keep the decoded video alive.
            head, padded, hit = _prepare_head(*head_args)
            details = describer(padded, args.seed)
            writer.result()
        else:
            image = pool.submit(_prepare_head, *head_args)
            _write_video(pool, prep, folder, video, frames, rate)
            del frames
            head, padded, hit = image.result()
            details = describer(padded, args.seed)
    return video, head, hit, details


def prepare_parallel(request, pair, args, describer, *, parallel=True):
    """Optionally overlap CPU video work with the caller's face description."""
    import batch_headswap_prepare as prep

    folder = _job_folder(request, pair, args)
    video_version, head_version = _version(request.video), _version(request.head)
    video, head, _, details = _prepare_new(
        request, pair, args, folder, prep, describer, parallel=parallel
    )
    _check_version(request.video, video_version, "Source video")
    _check_version(request.head, head_version, "Reference image")
    return _publish(folder, pair, args, prep, video, head, details)


class VideoPreparationCache:
    """Keep immutable compressed bytes. Every job receives its own writable files."""

    def __init__(self, max_bytes=128 << 20):
        self.max_bytes = max_bytes
        self._entry = self._head = None
        self.hit = self.head_hit = False

    def _remember_head(self, head):
        remaining = self.max_bytes
        if self._entry is not None:
            remaining -= len(self._entry.source) + len(self._entry.guide)
        self._head = None
        if head.digest is not None and len(head.source) + len(head.padded) <= remaining:
            self._head = head

    def precompute_head(self, path, width, height):
        import batch_headswap_prepare as prep

        version = _version(path)
        digest = _digest(path, version, self.max_bytes)
        head, padded, _ = _prepare_head(path, digest, (height, width), prep, self._head)
        _check_version(path, version, "Reference image")
        self._remember_head(head)
        return padded

    def prepare(self, request, pair, args, describer, *, parallel=False):
        import batch_headswap_prepare as prep

        self.hit = self.head_hit = False
        folder = _job_folder(request, pair, args)
        video_version = _version(request.video)
        head_version = _version(request.head)
        source = _digest(request.video, video_version, self.max_bytes)
        digest = _digest(request.head, head_version, self.max_bytes)
        key = (
            request.video,
            video_version,
            source,
            request.num_frames,
            request.frame_strategy,
            tuple(args.box),
            prep.CANVAS_MULTIPLE,
            prep.FPS,
        )
        _check_version(request.video, video_version, "Source video")
        _check_version(request.head, head_version, "Reference image")
        hit = self._entry is not None and key == self._entry.key
        if hit:
            video = json.loads(self._entry.metadata)
            pair["num_frames"] = video["num_frames"]
            for name, data in (
                ("input.mp4", self._entry.source),
                ("guide.mp4", self._entry.guide),
            ):
                with (folder / name).open("xb") as stream:
                    stream.write(data)
            head, padded, head_hit = _prepare_head(
                request.head, digest, video["size"], prep, self._head
            )
            details = describer(padded, args.seed)
        else:
            self._entry = None
            video, head, head_hit, details = _prepare_new(
                request,
                pair,
                args,
                folder,
                prep,
                describer,
                parallel=parallel,
                digest=digest,
                cached=self._head,
            )
        _check_version(request.video, video_version, "Source video")
        _check_version(request.head, head_version, "Reference image")
        row = _publish(folder, pair, args, prep, video, head, details)

        if not hit and source is not None and video["num_frames"] <= MAX_FRAMES:
            original, guide = folder / "input.mp4", folder / "guide.mp4"
            if original.stat().st_size + guide.stat().st_size <= self.max_bytes:
                self._entry = _Video(
                    key, json.dumps(video), original.read_bytes(), guide.read_bytes()
                )
        self._remember_head(head)
        self.hit, self.head_hit = hit, head_hit
        return row
