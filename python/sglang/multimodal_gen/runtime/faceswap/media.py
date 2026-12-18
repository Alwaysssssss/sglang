# SPDX-License-Identifier: Apache-2.0
"""Single-job media work with the release image's H.264 and preview settings."""

import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from .delivery import encode_result
from .frames import frame_buckets

VIDEO_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".m4v": "video/x-m4v",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".webm": "video/webm",
}

_X264 = ["-c:v", "libx264", "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv420p"]


def result_fields(path):
    """Use the restored output geometry and rate, not the internal H3 guide."""
    info = json.loads(path.with_name("meta.json").read_text(encoding="utf-8"))[
        "headswap"
    ]
    width, height = info["result_wh"]
    seconds = info["num_frames"] / Fraction(info["fps"])
    return {"size": f"{width}x{height}", "seconds": f"{float(seconds):g}"}


@contextmanager
def rgb_writer(path, rate, size):
    """Keep a single encoder open for the real input frames across chunks."""
    h, w = size
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(rate), "-i", "-", *_X264, str(path),
    ]  # fmt: skip
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        with process.stdin as pipe:
            yield pipe
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, cmd)


def encode_frames(frames, path, rate):
    """Share a contiguous RGB buffer between read-only input and guide writers."""
    import numpy as np

    with rgb_writer(path, rate, frames.shape[1:3]) as pipe:
        pipe.write(memoryview(np.ascontiguousarray(frames)).cast("B"))


def _model_inputs(post, out, row):
    """Check every full model output before allowing FFmpeg to remove the tail."""
    chunks = row.get("chunks", [row])
    if [chunk["num_frames"] for chunk in chunks] != frame_buckets(row["num_frames"]):
        raise RuntimeError("Unexpected H3 chunk frame counts")
    paths = []
    for chunk in chunks:
        path = Path(chunk["save_result_path"])
        _, n, w, h = post.probe(str(path))
        if n != chunk["num_frames"] or [h, w] != row["size"]:
            raise RuntimeError(f"{path}: H3 video geometry or frame counts differ")
        paths.append(path)
    if len(paths) == 1:
        return ["-i", str(paths[0])]
    # Only internally generated relative chunk paths go in this list.
    playlist = out / "chunks.ffconcat"
    playlist.write_text(
        "".join(f"file {p.relative_to(out).as_posix()}\n" for p in paths)
    )
    return ["-f", "concat", "-i", str(playlist)]


def parallel_post(job):
    """Join H3 chunks, trim any padding and retime in a single video encode."""
    import batch_headswap_post as post

    out, row = job.out, job.row
    result = out / job.request.result_name
    preview = out / "preview.jpg"
    frames = row["num_frames"]
    start = perf_counter()
    with (out / "post.log").open("w") as log, ThreadPoolExecutor(max_workers=1) as pool:
        source = pool.submit(post.probe, str(out / "input.mp4"))
        inputs = _model_inputs(post, out, row)
        rate, n, w, h = source.result()
        if n != frames or [h, w] != row["size"]:
            raise RuntimeError("Input and H3 video geometry or frame counts differ")
        if job.request.preserve_audio is not None:
            # r_frame_rate can describe the container time base for VFR input.
            # H3 prepared the guide using the actual average rate.
            rate = row["fps"]
        probed = perf_counter()
        # Only the last chunk can have padding. Input-side -r assigns consecutive
        # timestamps even if H3's audio durations differ at chunk boundaries.
        with tempfile.TemporaryDirectory(dir=out, prefix=".encode-") as directory:
            work = Path(directory)
            video, w, h = encode_result(job, inputs, work, log, rate, _X264)
            encoded = perf_counter()
            checked = pool.submit(post.probe, str(video))
            # The release preview helper expects a fixed set of filenames.
            for name in ("input.mp4", "head.png", "ref.png"):
                if (out / name).exists():
                    (work / name).symlink_to((out / name).absolute())
            if video.name != "result.mp4":
                (work / "result.mp4").symlink_to(video.name)
            post.make_preview(str(work), row, frames, str(preview))
            final_rate, *geometry = checked.result()
            if (
                geometry != [n, w, h]
                or Fraction(final_rate) != Fraction(rate)
                or not preview.stat().st_size
            ):
                raise RuntimeError("Invalid retimed video or missing FaceSwap preview")
            video.replace(result)
            print(
                f"{row['pair_id']}: {result.name} {w}x{h} @ {rate}, {n} frames",
                file=log,
            )

    meta = json.loads((out / "pair.json").read_text(encoding="utf-8"))
    meta["headswap"] = {
        **{key: value for key, value in row.items() if key != "pair_id"},
        "result": str(result.absolute()),
        "result_wh": [w, h],
        "fps": rate,
        "config_json": str(out / "config.json"),
        "seed": job.request.seed,
    }
    (out / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "input_probes_s": probed - start,
        "retime_s": encoded - probed,
        "preview_and_check_s": perf_counter() - encoded,
    }
