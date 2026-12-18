# SPDX-License-Identifier: Apache-2.0
"""Encode real H3 frames once, then copy the source audio onto that timeline."""

import json
import re
import subprocess
from fractions import Fraction

_ENCODERS = {
    "h264": "libx264",
    "hevc": "libx265",
    "prores": "prores_ks",
    "mpeg4": "mpeg4",
    "mjpeg": "mjpeg",
    "vp8": "libvpx",
    "vp9": "libvpx-vp9",
    "av1": "libaom-av1",
    "ffv1": "ffv1",
}
_PRORES = {"proxy": 0, "lt": 1, "standard": 2, "hq": 3, "4444": 4, "xq": 5}


class MediaError(ValueError):
    """Safe to expose in a task response."""


def _streams(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
        capture_output=True,
        check=True,
        timeout=120,
    )
    streams = json.loads(result.stdout)["streams"]
    video = next((s for s in streams if s["codec_type"] == "video"), None)
    if not video or min(video["width"], video["height"]) < 16:
        raise MediaError("Expected a video stream at least 16x16")
    return video, [s["codec_name"] for s in streams if s["codec_type"] == "audio"]


def validate_source(request, check=None):
    """Reject incompatible media before occupying the GPU. Scan PTS in bounded space."""
    video, audio = _streams(request.video)
    if request.source_format and video["codec_name"] not in _ENCODERS:
        raise MediaError("Unsupported source codec. Select outputFormat=mp4.")
    try:
        fps = Fraction(video["avg_frame_rate"])
        if fps <= 0:
            raise ValueError
    except (KeyError, ValueError, ZeroDivisionError):
        raise MediaError("Missing or invalid average frame rate") from None
    if not request.preserve_audio or not audio:
        return
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0",
        str(request.video),
    ]  # fmt: skip
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        count = 0
        try:
            for line in proc.stdout:
                if check is not None:
                    check()
                value = line.partition(",")[0].strip()
                if not value:
                    continue
                if value == "N/A":
                    raise MediaError("Cannot preserve audio without timestamps")
                # FFprobe can emit additional rows for frame side data.
                if not re.fullmatch(r"-?\d+(\.\d+)?", value):
                    continue
                timestamp = Fraction(value)
                if not count:
                    start = timestamp
                if abs(timestamp - start - count / fps) > Fraction(1, 1000):
                    raise MediaError(
                        "Convert VFR video to constant frame rate or disable preserveAudio"
                    )
                count += 1
            if proc.wait() or not count:
                raise MediaError("Cannot read source timestamps")
        finally:
            if proc.poll() is None:
                proc.kill()


def _profile(video, width, height):
    codec = video["codec_name"]
    encoder = _ENCODERS[codec]
    options = ["-c:v", encoder]
    pix_fmt = video.get("pix_fmt", "yuv420p")
    if codec in ("h264", "hevc") and (width % 2 or height % 2):
        pix_fmt = "yuv444p"
    options += ["-pix_fmt", pix_fmt]
    if codec == "prores":
        profile = _PRORES.get(video.get("profile", "").lower(), 2)
        options += ["-profile:v", str(profile)]
    else:
        if codec in ("h264", "hevc"):
            options += ["-preset", "fast"]
        if int(video.get("bit_rate", 0)) > 0:
            options += ["-b:v", video["bit_rate"]]
        elif codec in ("h264", "hevc"):
            options += ["-crf", "10"]
    for field, flag in (
        ("color_range", "-color_range"),
        ("color_space", "-colorspace"),
        ("color_primaries", "-color_primaries"),
        ("color_transfer", "-color_trc"),
    ):
        if video.get(field) not in (None, "unknown", "reserved"):
            options += [flag, video[field]]
    order = video.get("field_order")
    if order in ("tt", "tb", "bt", "bb"):
        options += ["-flags", "+ilme+ildct", "-field_order", order]
    return options


def _restore(source, video, path, rate):
    """Scale into the guide crop. Retain any original pixels outside the crop."""
    w, h = source["width"], source["height"]
    x, y, right, bottom = source["crop_box_xyxy"]
    sar = video.get("sample_aspect_ratio", "")
    aspect = "setsar=1"
    if re.fullmatch(r"[1-9]\d*:[1-9]\d*", sar):
        a, b = sar.split(":")
        if (w, h) == (video["height"], video["width"]) and w != h:
            a, b = b, a
        aspect = f"setsar={a}/{b}:max=65535"
    # Newer FFmpeg releases also read primaries and transfer from AVFrame.
    # Set the frame properties after scaling/overlay as well as codec options.
    tags = []
    for field, param in (
        ("color_primaries", "color_primaries"),
        ("color_transfer", "color_trc"),
        ("color_space", "colorspace"),
    ):
        value = video.get(field)
        if value not in (None, "unknown", "reserved"):
            tags.append(f"{param}={value}")
    if tags:
        aspect += ",setparams=" + ":".join(tags)
    scale = f"scale={right - x}:{bottom - y}:flags=lanczos"
    if (x, y, right, bottom) == (0, 0, w, h):
        return ["-map", "0:v:0", "-vf", f"{scale},{aspect}"]
    graph = (
        f"[0:v:0]{scale},setpts=PTS-STARTPTS[edit];"
        "[1:v:0]setpts=PTS-STARTPTS[base];"
        f"[base][edit]overlay={x}:{y}:format=yuv444:shortest=1,{aspect}[out]"
    )
    return ["-r", rate, "-i", str(path), "-filter_complex", graph, "-map", "[out]"]


def encode_result(job, inputs, work, log, rate, fallback):
    """Write under a private directory. The caller checks count and preview before publication."""
    req, row = job.request, job.row
    n = row["num_frames"]
    h, w = row["size"]
    mapping = ["-map", "0:v:0"]
    options = fallback
    tracks = []
    if req.preserve_audio is not None:
        video, tracks = _streams(req.video)
        if req.source_format:
            source = row["source"]
            w, h = source["width"], source["height"]
            mapping = _restore(source, video, req.video, rate)
            options = _profile(video, w, h)
    output = work / req.result_name
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-v", "error", "-r", rate, *inputs,
        *mapping, "-frames:v", str(n), "-an", *options, str(output),
    ]  # fmt: skip
    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    if tracks and req.preserve_audio:
        # -frames:v on the mux command would cut audio early on codecs with
        # B-frames. Copy every track after the video has been trimmed instead.
        merged = work / ("muxed" + output.suffix)
        duration = n / Fraction(rate)
        mux = [
            "ffmpeg", "-nostdin", "-v", "error", "-copyts", "-i", str(output),
            "-itsoffset", str(-float(video.get("start_time", 0))), "-i", str(req.video),
            "-map", "0:v:0", "-map", "1:a", "-c", "copy",
            "-t", str(float(duration)), "-avoid_negative_ts", "disabled", str(merged),
        ]  # fmt: skip
        subprocess.run(mux, check=True, stdout=log, stderr=subprocess.STDOUT)
        if _streams(merged)[1] != tracks:
            raise MediaError("Source audio tracks could not be preserved")
        merged.replace(output)
    return output, w, h
