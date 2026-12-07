"""Streaming video read/write over ffmpeg, for chunked long-video inference.

Copied from VideoEdit-diffusers/utils/video_io_ffmpeg.py. Local change: the readers
decode YUV -> RGB with the source's colour matrix (`_scale_matrix`, the same one the
writer's `cmd_scale` uses), so a read -> write round trip is matrix-consistent even
when the caller fills in the colour tags of an untagged source (infer_sr_ar.py).
Also: rotation read from the display-matrix side data (ffmpeg >= 5 no longer exposes a
``rotate`` tag), a packet count when ``nb_frames`` is missing (mkv, some transcodes),
``SequentialReader(pad_tail=...)``, and :func:`remux_like_source` (stream copy, for an
output that is already encoded at its final rate).

Trimmed from ``utils/video_info_ffmpeg.py`` / ``utils/video_stream_writer_ffmpeg.py``
down to what inference needs, with their out-of-tree dependencies (``VideoData``,
``VideoInfo``, ``bench.time_bench``, ``common.global_values``) and the hard-coded
``/opt/conda/bin/ffmpeg`` path dropped.

Reading is frame-exact: ranges are selected with ``-vf trim=start_frame=..`` plus
``-vsync 0``, i.e. by absolute frame number with no timestamp seek, so a VFR or
open-GOP source cannot silently shift the video/mask pairing by a frame. Verified
bit-identical to the ``cv2.VideoCapture`` sequential read this replaces.

Two read strategies share one interface:

* :class:`SequentialReader` keeps one decoder process alive and walks forward — one
  decode pass for the whole clip. Used for clips whose chunks advance forward.
* :class:`RandomReader` re-decodes per request. Used for backward-running clips
  (their chunks descend, so a forward pipe cannot serve them).

:func:`open_reader` picks between them from the planned chunk order.
"""

from __future__ import annotations

from collections import deque
from fractions import Fraction
import glob
from itertools import islice
import json
import math
import os
import re
import subprocess
import uuid
from typing import Iterable, Sequence

import ffmpeg
import numpy as np

from .output_format import VIDEO_SUFFIXES
from .control import read_pipe, write_pipe, wait_process, run_process, probe as probe_metadata


# ──────────────────────────────────────────────────────────────────────────────
# Probing
# ──────────────────────────────────────────────────────────────────────────────

#: Pixel formats carrying more than 8 bits per component, per ``VideoInfo.is_high_bit``.
_HIGH_BIT_MARKERS = ("10le", "10be", "12le", "12be", "14le", "14be", "16le", "16be", "p010")


def probe_video(path: str, *, frame_limit=None) -> dict:
    """ffprobe metadata for the first video stream.

    Ported from ``VideoInfoFfmpeg.get_video_meta_info`` / ``init``, returning the same
    fields as a flat dict (there is no ``VideoInfo`` base class here). ``nb_frames`` is
    missing from some muxers' output, so it falls back to duration*fps exactly as the
    original did.

    ``codec_profile`` and ``source_field_order`` keep their raw ffprobe values;
    :func:`encode_profile` interprets them, mirroring ``construct_profile``'s use of a
    second ``ffmpeg.probe`` on the reference file.
    """
    probe = probe_metadata(path)
    streams = [s for s in probe["streams"] if s["codec_type"] == "video"]
    if not streams:
        raise ValueError(f"[VideoIO] No video stream in {path}")
    s = streams[0]

    fps = float(Fraction(s["avg_frame_rate"]))
    if not fps:
        raise ValueError(f"[VideoIO] Could not determine fps for {path}")

    try:
        duration = float(s["duration"])
    except KeyError:
        duration = float(probe["format"]["duration"])
    try:
        num_frame = int(s["nb_frames"])
    except (KeyError, ValueError):  # mkv / some transcoders omit nb_frames: count, don't guess
        # A preview needs one extra packet/frame to distinguish a truncated
        # source (cut its audio) from an exact-length source (copy full audio).
        num_frame = None
        if frame_limit is not None and frame_limit > 0:
            limit = frame_limit + 1
            result = run_process([
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-read_intervals", f"%+#{limit}", "-count_frames", "-count_packets",
                "-show_entries", "stream=nb_read_packets,nb_read_frames", "-of", "json", path,
            ])
            if result.returncode == 0:
                stream = (json.loads(result.stdout).get("streams") or [{}])[0]
                if all(str(stream.get(k, "")).isdigit() and int(stream[k]) >= limit
                       for k in ("nb_read_packets", "nb_read_frames")):
                    num_frame = limit
        if num_frame is None:
            num_frame = count_packets(path)

    if "bit_rate" in s:
        bit_rate = int(s["bit_rate"])
    elif "bit_rate" in probe["format"]:
        bit_rate = int(probe["format"]["bit_rate"])
    else:
        bit_rate = 500000000

    def tag(name: str) -> str | None:
        # ffprobe reports an unset tag as "unknown"; leave it None so the encoder does
        # not write a bogus one. ("reserved" is remapped to bt709 in encode_profile,
        # as the original writer did.)
        value = s.get(name)
        return None if value in (None, "unknown") else value

    pix_fmt = s["pix_fmt"]
    is_high_bit = any(marker in pix_fmt for marker in _HIGH_BIT_MARKERS)

    # Display rotation. Frames are always decoded in *coded* orientation
    # (``-noautorotate``, see _BaseReader), so the tag must travel to the output
    # separately for it to display the same way (see finalize_video).
    # ``display_rotation``: counter-clockwise degrees as in ffprobe's display-matrix side
    # data (and ffmpeg's -display_rotation); ``rotate``: the legacy clockwise tag value.
    display_rotation = None
    for sd in s.get("side_data_list", []):
        if "rotation" in sd:
            display_rotation = float(sd["rotation"])
    if display_rotation is None:
        try:
            display_rotation = -float(s.get("tags", {}).get("rotate", 0))
        except ValueError:
            display_rotation = 0.0
    rotate = int(round(-display_rotation)) % 360

    audio_codecs = [
        x.get("codec_name", "unknown") for x in probe["streams"] if x["codec_type"] == "audio"
    ]
    return dict(
        path=path,
        num_frame=num_frame,
        duration=duration,
        fps=fps,
        width=s["width"],
        height=s["height"],
        channel=1 if pix_fmt in ["gray"] else 3,
        codec_name=s["codec_name"],
        codec_profile=s.get("profile"),
        codec_level=s.get("level"),
        pix_fmt=pix_fmt,
        is_high_bit=is_high_bit,
        bit_rate=bit_rate,
        color_space=tag("color_space"),
        color_transfer=tag("color_transfer"),
        color_primaries=tag("color_primaries"),
        source_field_order=s.get("field_order"),
        sample_aspect_ratio=s.get("sample_aspect_ratio"),
        display_aspect_ratio=s.get("display_aspect_ratio"),
        time_base=s.get("time_base"),
        rotate=rotate,
        display_rotation=display_rotation,
        has_audio=bool(audio_codecs),
        audio_streams=len(audio_codecs),
        audio_codecs=audio_codecs,
    )


def count_packets(path: str) -> int:
    """Video packets of the first video stream (demux only, no decode: fast)."""
    out = run_process(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "json", path])
    try:
        return int(json.loads(out.stdout)["streams"][0]["nb_read_packets"])
    except (ValueError, KeyError, IndexError):
        raise RuntimeError(f"[VideoIO] could not count frames of {path}: {out.stderr}") from None


# ──────────────────────────────────────────────────────────────────────────────
# Reading
# ──────────────────────────────────────────────────────────────────────────────

def _even_axes(pix_fmt: str) -> tuple[bool, bool]:
    """Whether `pix_fmt`'s chroma subsampling needs an even (width, height)."""
    need_w = any(t in pix_fmt for t in ("420", "422", "411", "nv12", "nv21", "p010"))
    need_h = any(t in pix_fmt for t in ("420", "nv12", "nv21", "p010"))
    return need_w, need_h


_PLANAR_YUV = re.compile(r"(yuva?|yuvj)(420|422|444)p(\d+)?(le)?")
_CHROMA_SHIFT = {"420": (2, 2), "422": (2, 1), "444": (1, 1)}


# swscale flags for every YUV <-> RGB conversion (readers and writers). None keeps
# ffmpeg's defaults, whose rounding and chroma up/down-sampling darken a 10-bit 4:2:2
# source by ~1.7/255 on read and again on write. Set via infer.py --accurate_yuv.
SWS_FLAGS: str | None = None
ACCURATE_SWS_FLAGS = "accurate_rnd+full_chroma_int+full_chroma_inp"


def _scale_matrix(color_space: str | None) -> str | None:
    """ffprobe ``color_space`` -> the scale filter's ``in/out_color_matrix`` name."""
    if not color_space:
        return None
    for key, name in (("bt601", "bt601"), ("bt470", "bt470"), ("bt2020", "bt2020")):
        if key in color_space:
            return name
    return color_space


def _decode_scale_opts(meta: dict) -> dict:
    """Options of the explicit YUV -> RGB ``scale`` filter of the readers."""
    opts = {"flags": SWS_FLAGS} if SWS_FLAGS else {}
    matrix = _scale_matrix(meta.get("color_space"))
    if matrix:
        opts["in_color_matrix"] = matrix
    return opts


def _sws_opts() -> dict:
    return {"sws_flags": SWS_FLAGS} if SWS_FLAGS else {}


def raw_frame_bytes(pix_fmt: str, width: int, height: int) -> int | None:
    """Bytes per rawvideo frame in planar YUV `pix_fmt`, or None if not supported."""
    m = _PLANAR_YUV.fullmatch(pix_fmt or "")
    if m is None:
        return None
    family, sub, depth, _ = m.groups()
    sample = 2 if depth and int(depth) > 8 else 1
    sw, sh = _CHROMA_SHIFT[sub]
    luma = width * height
    chroma = math.ceil(width / sw) * math.ceil(height / sh)
    planes = luma * (2 if family == "yuva" else 1) + 2 * chroma
    return planes * sample


class _BaseReader:
    """Shared frame bookkeeping. Frames are returned as RGB uint8 [n,H,W,3].

    With ``pix_fmt`` set to the file's own planar YUV format, frames come back
    undecoded as raw bytes [n, frame_bytes] instead; :func:`merge_clips` uses that to
    move frames between files of one format without a lossy YUV -> RGB -> YUV trip.

    Decoding uses ``-noautorotate``. With ffmpeg's default autorotation a rotated
    source decodes to W/H-swapped frames that have the *same byte count* as the probed
    (coded) size, so reshaping them to the probed size silently scrambles every frame
    instead of failing. Coded orientation keeps frames and probe consistent; the
    rotation is restored on the output as a tag.

    RGB (never ``gray``, even for mask videos): ffmpeg's ``gray`` hands back the Y
    plane directly, which differs from the ``BGR -> RGB -> PIL convert("L")`` path the
    rest of the pipeline uses by up to 2/255. That is invisible in the middle of a
    mask but can flip a pixel sitting exactly on the binarisation threshold, so mask
    callers convert from RGB themselves and stay bit-identical to the old behaviour.
    """

    def __init__(self, meta: dict, pix_fmt: str = "rgb24"):
        self.meta = meta
        self.path = meta["path"]
        self.num_frame = meta["num_frame"]
        self.fps = meta["fps"]
        self.width = meta["width"]
        self.height = meta["height"]
        self.pix_fmt = pix_fmt
        if pix_fmt == "rgb24":
            self._frame_bytes = self.width * self.height * 3
        else:
            self._frame_bytes = raw_frame_bytes(pix_fmt, self.width, self.height)
            if self._frame_bytes is None:
                raise ValueError(f"[VideoIO] unsupported raw pix_fmt {pix_fmt}")

    def _check_range(self, lo: int, hi: int) -> None:
        if not (0 <= lo < hi <= self.num_frame):
            raise ValueError(
                f"[VideoIO] range [{lo},{hi}) out of bounds for {self.path} "
                f"({self.num_frame} frames)"
            )

    def _reshape(self, raw: bytes | bytearray, want: int) -> np.ndarray:
        if len(raw) != want * self._frame_bytes:
            raise RuntimeError(
                f"[VideoIO] short read from {self.path}: wanted {want} frames "
                f"({want * self._frame_bytes} bytes), got {len(raw)} bytes"
            )
        frames = np.frombuffer(raw, np.uint8)
        if not frames.flags.writeable:
            frames = frames.copy()
        if self.pix_fmt != "rgb24":
            return frames.reshape(want, self._frame_bytes)
        return frames.reshape(want, self.height, self.width, 3)

    def read_range(self, lo: int, hi: int) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class RandomReader(_BaseReader):
    """Decode an arbitrary frame range on demand.

    Each call re-decodes from the start of the file, so cost is O(hi) per call. Only
    used where a forward pipe cannot be: backward-running clips.
    """

    def read_range(self, lo: int, hi: int) -> np.ndarray:
        self._check_range(lo, hi)
        proc = (
            ffmpeg.input(self.path, noautorotate=None)
            .filter("trim", start_frame=lo, end_frame=hi)
            # A filter graph goes through -filter_complex, whose auto-inserted converter
            # ignores output-side -sws_flags: convert in an explicit scale instead.
            .filter("scale", **_decode_scale_opts(self.meta))
            .output("pipe:", format="rawvideo", pix_fmt=self.pix_fmt, vsync=0, loglevel="error")
            .run_async(pipe_stdout=True, pipe_stderr=True)
        )
        raw, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"[VideoIO] ffmpeg failed on {self.path}: {err.decode(errors='replace')}")
        return self._reshape(raw, hi - lo)


class SequentialReader(_BaseReader):
    """One decoder process walking the file forward.

    ``read_range`` must be called with non-decreasing ``lo``; frames between the
    cursor and ``lo`` are decoded and discarded. Total decode cost for a whole clip
    is one pass regardless of how many chunks ask for frames.

    Consecutive inference windows overlap, so requests step *backwards* by up to
    ``overlap`` frames. ``lookback`` keeps that many already-decoded frames buffered
    so such a request is served from memory instead of forcing a re-decode.
    """

    def __init__(self, meta: dict, lookback: int = 0, pix_fmt: str = "rgb24", pad_tail: int = 0):
        """``pad_tail``: when the decoder ends up to this many frames before the probed
        count (``nb_frames`` counts samples an edit list hides, say), repeat its last
        frame instead of failing; :attr:`decoded` then holds the real count."""
        super().__init__(meta, pix_fmt)
        self._pad_tail = max(0, pad_tail)
        self.decoded: int | None = None   # set once the decoder hit EOF early
        self._proc: subprocess.Popen | None = None
        self._cursor = 0
        self._lookback = max(0, lookback)
        # Frames [cursor - len(tail), cursor), kept to serve overlapping requests.
        self._tail: deque[np.ndarray] = deque(maxlen=self._lookback)

    def _start(self) -> None:
        stream = ffmpeg.input(self.path, noautorotate=None)
        if self.pix_fmt == "rgb24":
            # explicit converter: output-side -sws_flags / matrix do not reach the
            # auto-inserted one (see RandomReader)
            stream = stream.filter("scale", **_decode_scale_opts(self.meta))
        self._proc = (
            stream
            .output("pipe:", format="rawvideo", pix_fmt=self.pix_fmt, vsync=0, loglevel="error",
                    **_sws_opts())
            .run_async(pipe_stdout=True, pipe_stderr=True)
        )
        self._cursor = 0

    def _read_exact(self, nbytes: int) -> bytearray:
        assert self._proc is not None
        buf = bytearray()
        while len(buf) < nbytes:
            block = read_pipe(self._proc.stdout, nbytes - len(buf))
            if not block:
                break
            buf.extend(block)
        return buf

    def _buffered_start(self) -> int:
        """Lowest frame index still available from the lookback buffer."""
        return self._cursor - len(self._tail)

    def read_range(self, lo: int, hi: int) -> np.ndarray:
        self._check_range(lo, hi)
        if self._proc is None:
            self._start()

        if lo < self._buffered_start():
            raise RuntimeError(
                f"[VideoIO] SequentialReader on {self.path} cannot rewind to {lo} "
                f"(buffered from {self._buffered_start()}, lookback={self._lookback}); "
                f"use RandomReader for this clip"
            )

        # Part of the request may already be buffered from the previous window's overlap.
        from_buffer = None
        if lo < self._cursor:
            offset = lo - self._buffered_start()
            from_buffer = np.stack(tuple(islice(self._tail, offset, offset + hi - lo)))
            lo = min(hi, self._cursor)

        fresh = None
        contiguous = True          # fresh frames start right at the old cursor
        if lo < hi:
            if lo > self._cursor:
                self._read_exact((lo - self._cursor) * self._frame_bytes)
                self._cursor = lo
                contiguous = False
            raw = self._read_exact((hi - lo) * self._frame_bytes)
            got = len(raw) // self._frame_bytes
            if got < hi - lo and self._pad_tail and lo + got >= self.num_frame - self._pad_tail \
                    and (got > 0 or self._tail or from_buffer is not None):
                if self.decoded is None:
                    self.decoded = lo + got
                    print(f"[VideoIO] {self.path}: decoder ended at frame {self.decoded} of "
                          f"{self.num_frame} probed; repeating the last frame")
                fresh = self._reshape(raw[:got * self._frame_bytes], got) if got else None
                last = (fresh[-1:] if got else from_buffer[-1:] if from_buffer is not None
                        else self._tail[-1][None])
                pad = np.repeat(last, hi - lo - got, axis=0)
                fresh = pad if fresh is None else np.concatenate([fresh, pad], axis=0)
            else:
                fresh = self._reshape(raw, hi - lo)
            self._cursor = hi

        if fresh is None:
            out = from_buffer
        elif from_buffer is None:
            out = fresh
        else:
            out = np.concatenate([from_buffer, fresh], axis=0)

        # Copy each retained frame once. Returned arrays can be mutated independently.
        if self._lookback > 0 and fresh is not None:
            if not contiguous:
                self._tail.clear()
            self._tail.extend(frame.copy() for frame in fresh[-self._lookback:])
        return out

    def close(self) -> None:
        self._tail.clear()
        if self._proc is None:
            return
        proc, self._proc = self._proc, None
        try:
            proc.stdout.close()
        except Exception:
            pass
        proc.kill()
        proc.wait()


def open_reader(path: str, ranges: Sequence[tuple[int, int]] | None = None) -> _BaseReader:
    """Reader for `path`, sequential when `ranges` only ever moves forward.

    Pass the chunk ranges the caller intends to request, in request order. A forward
    clip gets the single-pass :class:`SequentialReader`, sized with exactly the
    lookback its overlapping windows need; a backward clip (or an unknown order)
    falls back to :class:`RandomReader`.
    """
    meta = probe_video(path)
    if ranges is None:
        return RandomReader(meta)

    ranges = list(ranges)
    lookback = 0
    cursor = 0
    for lo, hi in ranges:
        if lo < cursor:
            lookback = max(lookback, cursor - lo)
        cursor = max(cursor, hi)
    if all(a[0] <= b[0] for a, b in zip(ranges, ranges[1:])):
        return SequentialReader(meta, lookback=lookback)
    return RandomReader(meta)


# ──────────────────────────────────────────────────────────────────────────────
# Writing
# ──────────────────────────────────────────────────────────────────────────────

def _ffmpeg_major_version() -> int:
    """Major ffmpeg version, or -1 if it cannot be determined.

    Ported from ``VideoStreamWriterFfmpeg.get_ffmpeg_version``.
    """
    try:
        result = subprocess.run(["ffmpeg", "-version"], stdout=subprocess.PIPE, text=True)
        match = re.search(r"ffmpeg version (\d+)\.", result.stdout)
        if match:
            return int(match.group(1))
    except Exception:
        pass
    return -1


def _field_order_compatible(profile: dict) -> dict:
    """ffmpeg >= 7 dropped ``-top``; express it as the ``setfield`` filter instead.

    Ported from ``VideoStreamWriterFfmpeg.field_order_compatible``.
    """
    if _ffmpeg_major_version() >= 7:
        if "top" in profile.get("field_order_kwargs", {}):
            if profile["field_order_kwargs"]["top"] == 1:
                del profile["field_order_kwargs"]["top"]
                profile["setfield"] = "tff"
            elif profile["field_order_kwargs"]["top"] == 0:
                del profile["field_order_kwargs"]["top"]
                profile["setfield"] = "bff"
            else:
                raise ValueError(
                    f'unknown -top={profile["field_order_kwargs"]["top"]} '
                    f"for early ffmpeg version to -vf"
                )
    return profile


_DEFAULT_ENCODE_ARGS = {
    "format": "rawvideo",
    "pix_fmt": "yuv420p",
    "rgb_fmt": "rgb24",
    "fps": 30,
    "vcodec": "libx264",
    "bit_rate": 10000000,
    "field_order": "progressive",
    "field_order_kwargs": {},
}

_PRORES_PROFILE_VALUE = {
    "unknown": "3",
    "proxy": "0",
    "lt": "1",
    "standard": "2",
    "hq": "3",
    "4444": "4",
    "4444 xq": "5",
}


# ffprobe codec profile name -> encoder -profile:v value. The source's pixel format
# already fixes the chroma/bit-depth half of this; the rest (Baseline: no B-frames,
# CAVLC; Main vs High: 8x8 transform, …) is only reproduced by asking for it.
_H264_PROFILE = {
    "baseline": "baseline", "constrained baseline": "baseline",
    "main": "main", "extended": "main",
    "high": "high", "progressive high": "high", "constrained high": "high",
    "high 10": "high10", "high 10 intra": "high10",
    "high 4:2:2": "high422", "high 4:2:2 intra": "high422",
    "high 4:4:4 predictive": "high444", "high 4:4:4 intra": "high444",
}
_HEVC_PROFILE = {
    "main": "main", "main 10": "main10", "main still picture": "mainstillpicture",
}


def _codec_opts(meta: dict, vcodec: str) -> dict:
    """``-profile:v`` / ``-level`` reproducing the source's codec profile and level."""
    name = (meta.get("codec_profile") or "").lower()
    opts = {}
    if vcodec in ("h264", "libx264"):
        if name in _H264_PROFILE:
            opts["profile:v"] = _H264_PROFILE[name]
        level = meta.get("codec_level")
        if isinstance(level, int) and level > 0:
            # ffprobe reports level_idc (41 = 4.1); x264 takes the dotted form.
            opts["level"] = f"{level // 10}.{level % 10}"
    elif vcodec in ("hevc", "libx265") and name in _HEVC_PROFILE:
        opts["profile:v"] = _HEVC_PROFILE[name]
    return opts


def _lossless_opts(vcodec: str) -> dict | None:
    """Encoder options for mathematically lossless output, or None if there is no such mode."""
    if vcodec in ("h264", "libx264"):
        # qp 0, not crf 0: CRF 0 is only lossless in 8-bit x264.
        return {"qp": 0}
    if vcodec in ("hevc", "libx265"):
        return {"x265-params": "lossless=1"}
    return None


def encode_profile(meta: dict, lossless: bool = False, **overrides) -> dict:
    """Encoder settings that reproduce the source video's format.

    Ported from ``VideoStreamWriterFfmpeg.construct_profile``, with the reference
    file's metadata supplied as ``meta`` (a :func:`probe_video` result) instead of
    being probed again. Keyword ``overrides`` take precedence, as ``args`` did there.

    Everything that defines the *format* comes from the source: codec, pixel format
    (which carries chroma subsampling, bit depth, and — via ``yuvj*`` — full range),
    colour matrix/transfer/primaries, bitrate, field order. Writing a ``yuvj444p``
    source as the usual ``yuv420p`` would both throw away chroma resolution and
    reinterpret the levels as limited-range, shifting every pixel.

    ``lossless`` is for intermediates and changes only the *rate control*: they keep
    the source's container (``profile["ext"]``), codec, pixel format and colour tags,
    and are encoded lossless where the codec has such a mode (x264 / x265). A codec
    without one (ProRes, DNxHD, ...) is written at the source's own settings, and
    :func:`finalize_video` then stream-copies it instead of adding a second generation.
    """
    profile = dict(meta)
    profile.update(overrides)
    profile.setdefault("ext", container_ext(meta["path"]) if meta.get("path") else ".mp4")

    if "cmd_scale" not in profile:
        if profile.get("color_space", None) is not None:
            color_matrix = _scale_matrix(profile["color_space"])
            profile["cmd_scale"] = {
                "in_color_matrix": f"{color_matrix}",
                "out_color_matrix": f"{color_matrix}",
            }

    if "cmd" not in profile:
        cmd = {}
        if profile.get("color_space", None) is not None:
            cmd["colorspace"] = profile["color_space"]
        if profile.get("color_transfer", None) is not None:
            cmd["color_trc"] = profile["color_transfer"]
        if profile.get("color_primaries", None) is not None:
            cmd["color_primaries"] = profile["color_primaries"]
        profile["cmd"] = cmd
    # "reserved" is ffprobe's placeholder for an unset tag; map it to bt709 rather
    # than handing it to the encoder, as the original construct_profile did.
    for key in ("color_trc", "color_primaries", "colorspace"):
        if profile["cmd"].get(key) == "reserved":
            profile["cmd"][key] = "bt709"

    if "vcodec" not in profile:
        vcodec = profile.get("codec_name", "libx264")
        if vcodec.lower() == "prores":
            vcodec = "prores_ks"
        profile["vcodec"] = vcodec
    if "ffmpeg_profile_value" not in profile:
        profile["ffmpeg_profile_value"] = _PRORES_PROFILE_VALUE.get(
            (profile.get("codec_profile") or "unknown").lower(), "3"
        )

    if "field_order" not in profile:
        field_order = profile.get("source_field_order")
        if field_order in ["top", "top_field_first", "tb", "tt", "tff"]:
            profile["field_order"] = "top_field_first"
        elif field_order in ["bottom", "bottom_field_first", "bb", "bt", "bff"]:
            profile["field_order"] = "bottom_field_first"
        elif field_order == "progressive":
            profile["field_order"] = "progressive"
        elif field_order == "interlaced":
            profile["field_order"] = "interlaced"
        elif field_order is None:
            profile["field_order"] = "progressive"

    if "field_order_kwargs" not in profile and "field_order" in profile:
        profile["field_order_kwargs"] = {}
        if profile["field_order"] in ["top_field_first", "bottom_field_first", "interlaced"]:
            profile["field_order_kwargs"]["flags"] = "+ildct+ilme"
            if profile["field_order"] == "top_field_first":
                profile["field_order_kwargs"]["top"] = 1
            elif profile["field_order"] == "bottom_field_first":
                profile["field_order_kwargs"]["top"] = 0
        elif profile["field_order"] == "progressive":
            pass
        else:
            print(f"Warning: Unrecognized scan type {profile['field_order']}. "
                  f"Defaulting to progressive processing.")
        profile = _field_order_compatible(profile)

    for key, value in _DEFAULT_ENCODE_ARGS.items():
        if key not in profile:
            profile[key] = value

    # Frames are fed in as 8-bit RGB regardless of the source's bit depth — the model
    # and paste-back are 8-bit throughout — so `rgb_fmt` stays rgb24 and the encoder
    # up-converts to the source's `pix_fmt` (e.g. yuv422p10le), keeping the container
    # format intact.
    profile["rgb_fmt"] = "rgb24"

    # A lossless x264 stream needs the High 4:4:4 Predictive profile whatever the
    # source used, so the source's profile/level only apply to lossy encodes.
    lossless_opts = _lossless_opts(profile["vcodec"]) if lossless else None
    if lossless_opts is not None:
        profile["bit_rate"] = None
        profile["crf"] = None
        profile["codec_opts"] = lossless_opts
    else:
        if "codec_opts" not in profile:
            profile["codec_opts"] = _codec_opts(meta, profile["vcodec"])
        if not profile.get("bit_rate"):
            profile["bit_rate"] = None
            profile["crf"] = 12
    return profile


def _profile_filters(profile: dict) -> dict:
    """Video filters that make an encode carry the profile's format properties.

    Split out of the ported ``VideoStreamWriterFfmpeg.__init__`` so the streaming
    writer and :func:`finalize_video` apply exactly the same chain.
    """
    addition_filter = {}
    if "cmd_scale" in profile:
        addition_filter["scale"] = dict(profile["cmd_scale"])
        if SWS_FLAGS:
            addition_filter["scale"]["flags"] = SWS_FLAGS
    if "setfield" in profile:
        addition_filter["setfield"] = profile["setfield"]

    setparams = {}
    if profile.get("color_space", None) is not None:
        setparams["colorspace"] = profile["color_space"]
    if profile.get("color_transfer", None) is not None:
        setparams["color_trc"] = profile["color_transfer"]
    if profile.get("color_primaries", None) is not None:
        setparams["color_primaries"] = profile["color_primaries"]
    if setparams:
        addition_filter["setparams"] = setparams

    # The original writer had sample_aspect_ratio commented out of `cmd`. Tag it
    # instead: leaving it unset only *displays* the same for square pixels, and for an
    # anamorphic source it would show at the wrong aspect. Tagging also keeps
    # ffprobe's SAR/DAR fields on the output equal to the source's.
    sar = profile.get("sample_aspect_ratio")
    if sar and sar != "0:1":  # 0:1 is ffprobe's "unknown"
        addition_filter["setsar"] = sar.replace(":", "/")
    return addition_filter


class VideoWriterFfmpeg:
    """Stream RGB uint8 frames into an encoder process.

    Ported from ``VideoStreamWriterFfmpeg.__init__``, taking a ``profile`` from
    :func:`encode_profile` in place of a ``refer_file``. The colour properties are
    tagged on the frames via ``setparams`` *and* passed as output options: as the
    original writer's comment notes, output options alone do not always make the muxer
    emit them, and a downstream reader then guesses bt601 and shifts the colours.

    ``input_pix_fmt`` other than rgb24 takes raw frames already in the profile's
    ``pix_fmt`` (from a reader opened with that ``pix_fmt``), passed through without
    colour conversion. RGB frames whose size the pixel format cannot hold (odd width
    for 4:2:2, odd width/height for 4:2:0) are padded by one edge-replicated pixel.
    """

    def __init__(
        self,
        path: str,
        width: int,
        height: int,
        fps: float,
        profile: dict | None = None,
        loglevel: str = "error",
        input_pix_fmt: str = "rgb24",
    ):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.width = width
        self.height = height
        self.frames_written = 0
        profile = dict(profile or _DEFAULT_ENCODE_ARGS)
        for key, value in _DEFAULT_ENCODE_ARGS.items():
            profile.setdefault(key, value)

        addition_filter = _profile_filters(profile)
        self.input_pix_fmt = input_pix_fmt
        self._raw_bytes = None
        if input_pix_fmt == "rgb24":
            need_w, need_h = _even_axes(profile.get("pix_fmt", "yuv420p"))
            self._pad = (int(need_h and height % 2 == 1), int(need_w and width % 2 == 1))
        else:
            # Already in the target format: the RGB -> YUV matrix conversion does not apply.
            addition_filter.pop("scale", None)
            self._raw_bytes = raw_frame_bytes(input_pix_fmt, width, height)
            self._pad = (0, 0)

        addtion_cmd = {}
        if profile.get("vcodec") == "prores_ks":
            addtion_cmd["profile:v"] = profile["ffmpeg_profile_value"]
        addtion_cmd.update(profile.get("codec_opts", {}))

        stream = ffmpeg.input(
            "pipe:",
            format=profile.get("format", "rawvideo"),
            pix_fmt=input_pix_fmt,
            s=f"{int(width) + self._pad[1]}x{int(height) + self._pad[0]}",
            r=fps,
        )
        for name, value in addition_filter.items():
            if isinstance(value, dict):
                stream = stream.filter(name, **value)
            else:
                stream = stream.filter(name, value)

        if profile.get("bit_rate"):
            quality = {"video_bitrate": profile["bit_rate"]}
        elif profile.get("crf") is not None:
            quality = {"crf": profile["crf"]}
        else:  # lossless: set through codec_opts
            quality = {}
        self._proc = (
            stream.output(
                path,
                vcodec=profile.get("vcodec", "libx264"),
                pix_fmt=profile.get("pix_fmt", "yuv420p"),
                loglevel=loglevel,
                r=fps,
                **quality,
                **addtion_cmd,
                **profile["cmd"],
                **profile["field_order_kwargs"],
            )
            .overwrite_output()
            .run_async(pipe_stdin=True)
        )
        os.set_blocking(self._proc.stdin.fileno(), False)
        # A 2K RGB frame is over 10 MiB. A larger pipe reduces wakeups while
        # feeding it to FFmpeg. Some kernels or containers limit pipe growth.
        if (self._raw_bytes or width * height * 3) >= 1024 * 1024:
            try:
                from fcntl import F_SETPIPE_SZ, fcntl

                fcntl(self._proc.stdin.fileno(), F_SETPIPE_SZ, 1024 * 1024)
            except (ImportError, OSError):
                pass

    def write(self, frame: np.ndarray) -> None:
        if self._raw_bytes is not None:
            if frame.size != self._raw_bytes:
                raise ValueError(
                    f"[VideoIO] raw frame of {frame.size} bytes does not match writer "
                    f"({self._raw_bytes} bytes of {self.input_pix_fmt}) for {self.path}"
                )
        elif frame.shape[:2] != (self.height, self.width):
            raise ValueError(
                f"[VideoIO] frame {frame.shape[:2]} does not match writer "
                f"{(self.height, self.width)} for {self.path}"
            )
        elif any(self._pad):
            frame = np.pad(frame, ((0, self._pad[0]), (0, self._pad[1]), (0, 0)), mode="edge")
        write_pipe(self._proc.stdin, np.ascontiguousarray(frame, dtype=np.uint8))
        self.frames_written += 1

    def close(self) -> None:
        if self._proc is None:
            return
        proc, self._proc = self._proc, None
        proc.stdin.close()
        wait_process(proc)
        if proc.returncode != 0:
            raise RuntimeError(f"[VideoIO] encoder failed for {self.path} (rc={proc.returncode})")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ──────────────────────────────────────────────────────────────────────────────
# Merging clip files
# ──────────────────────────────────────────────────────────────────────────────

def copy_video(src: str, dst: str) -> None:
    """Remux `src` to `dst` without re-encoding."""
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    (
        ffmpeg.input(src)
        .output(dst, c="copy", loglevel="error")
        .overwrite_output()
        .run()
    )


def merge_clips(
    parts: Iterable[tuple[str, bool]],
    out_path: str,
    fps: float,
    profile: dict | None = None,
    block: int = 16,
) -> int:
    """Concatenate clip files into one output in global time order.

    ``parts`` is ``(path, reverse)`` pairs already ordered by the global index of
    their first output frame; ``reverse=True`` means that file was written in
    inference order and runs backwards in time.

    Reversed parts are read back-to-front in blocks of ``block`` frames and flipped
    in memory, rather than with ffmpeg's ``reverse`` filter — that filter buffers
    every decoded frame of the stream at once, which for a long clip is exactly the
    memory this whole path exists to avoid.

    Returns the number of frames written.
    """
    parts = list(parts)
    if not parts:
        raise ValueError("[VideoIO] merge_clips got no parts")

    metas = [probe_video(p) for p, _ in parts]
    width, height = metas[0]["width"], metas[0]["height"]
    for meta in metas[1:]:
        if (meta["width"], meta["height"]) != (width, height):
            raise ValueError(
                f"[VideoIO] clip size mismatch: {metas[0]['path']} is {width}x{height}, "
                f"{meta['path']} is {meta['width']}x{meta['height']}"
            )

    # Parts already in the output's pixel format (intermediates of one source) move
    # as raw YUV: an RGB round trip would re-subsample 4:2:0 / 4:2:2 chroma on every merge.
    pix_fmt = (profile or {}).get("pix_fmt")
    native = (raw_frame_bytes(pix_fmt, width, height) is not None
              and all(meta["pix_fmt"] == pix_fmt for meta in metas))
    io_fmt = pix_fmt if native else "rgb24"

    written = 0
    with VideoWriterFfmpeg(out_path, width, height, fps, profile=profile,
                           input_pix_fmt=io_fmt) as writer:
        for (path, reverse), meta in zip(parts, metas):
            total = meta["num_frame"]
            if reverse:
                # Descending blocks, each flipped: global-ascending output, bounded memory.
                reader = RandomReader(meta, pix_fmt=io_fmt)
                hi = total
                while hi > 0:
                    lo = max(0, hi - block)
                    for frame in reader.read_range(lo, hi)[::-1]:
                        writer.write(frame)
                        written += 1
                    hi = lo
            else:
                reader = SequentialReader(meta, pix_fmt=io_fmt)
                lo = 0
                while lo < total:
                    hi = min(total, lo + block)
                    for frame in reader.read_range(lo, hi):
                        writer.write(frame)
                        written += 1
                    lo = hi
            reader.close()
    return written


# ──────────────────────────────────────────────────────────────────────────────
# Final encode: match the source's format, bitrate, audio and metadata
# ──────────────────────────────────────────────────────────────────────────────

# Encoders whose two-pass mode is driven by ffmpeg's own -pass/-passlogfile.
_PASS_CODECS = frozenset({"h264", "libx264", "mpeg4"})
# x265 takes its two-pass settings through -x265-params instead.
_X265_CODECS = frozenset({"hevc", "libx265"})


# The mp4 family (ISO BMFF / QuickTime), where a track timescale can be set.
_ISOBMFF_EXTS = (".mp4", ".mov", ".m4v")


def _encoder_codec(vcodec: str) -> str:
    """ffprobe's codec_name for what encoder `vcodec` produces."""
    return {"libx264": "h264", "libx265": "hevc", "prores_ks": "prores"}.get(vcodec, vcodec)


def container_ext(source_path: str) -> str:
    """Output file extension matching `source_path`'s container (``.mp4`` if unknown)."""
    ext = os.path.splitext(source_path)[1].lower()
    return ext if ext in VIDEO_SUFFIXES else ".mp4"


def _filter_graph(addition_filter: dict) -> str:
    """Render :func:`_profile_filters` output as an ``-vf`` string."""
    parts = []
    for name, value in addition_filter.items():
        if isinstance(value, dict):
            parts.append(f"{name}=" + ":".join(f"{k}={v}" for k, v in value.items()))
        else:
            parts.append(f"{name}={value}")
    return ",".join(parts)


def finalize_video(
    src: str,
    out_path: str,
    profile: dict,
    source_meta: dict,
    start_frame: int = 0,
    audio: bool = True,
    bitrate_scale: float = 1.0,
    work_dir: str | None = None,
) -> int:
    """Encode `src` (an intermediate from :func:`encode_profile` ``lossless=True``) into the source video's format.

    What is aligned with the source, and how:

    * **Format** — codec, pixel format, colour matrix/tags, SAR, field order: the same
      :func:`encode_profile` filters and options the streaming writer uses.
    * **Bitrate** — two-pass encode at the source's bitrate with ``qcomp=1.0``. A single
      ABR pass lands 7-34% under target on 80-500 frame clips; plain two-pass overshoots
      short clips by up to 14% (x264 front-loads bits onto the first frames). With
      ``qcomp=1.0`` every tested clip came within +/-3.5%.
    * **Audio** — the source's audio streams, stream-copied (no re-encode), trimmed to
      the frames this output covers when that is not the whole video.
    * **Metadata** — global tags and the video stream's tags (handler, language, …)
      from the source, and its track timescale, so ``time_base`` matches.
    * **Rotation** — frames are decoded unrotated, so the source's display rotation is
      written back as a tag. ffmpeg 4.4 drops ``rotate`` on any re-encode and inverts
      its sign on write, so it is applied in a final stream-copy remux as ``360 - R``.

    The container follows `out_path`'s extension; pass one from :func:`container_ext`
    so it matches the source (``.mov`` stays ``.mov``).

    Not reproducible: the container's ``encoder`` tag, which the muxer always sets to
    its own libavformat version.

    ``bitrate_scale`` scales the target bitrate for outputs at a different resolution
    (the crop-only stream), keeping bits per pixel equal to the source's.

    A codec without a lossless mode (ProRes, ...) has its intermediate written in the
    final format already (see :func:`encode_profile`); its video is stream-copied here
    rather than encoded a second time. Audio, metadata and rotation are handled the same.

    Returns the output's frame count.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    work_dir = work_dir or os.path.dirname(os.path.abspath(out_path))
    fps = source_meta["fps"]

    video_opts = []
    filters = _profile_filters(profile)
    # Chroma-subsampled formats need even dimensions (4:2:0 both, 4:2:2 width). A
    # crop-only output can be odd-sized; pad by one edge-replicated pixel rather than
    # fail. Full-frame outputs are the source's own size, which already satisfies this.
    src_meta = probe_video(src)
    pix = profile.get("pix_fmt", "yuv420p")
    vcodec = profile.get("vcodec", "libx264")
    copy = (_lossless_opts(vcodec) is None and src_meta["pix_fmt"] == pix
            and _encoder_codec(vcodec) == src_meta["codec_name"])
    need_w, need_h = _even_axes(pix)
    pad_w = need_w and src_meta["width"] % 2 == 1
    pad_h = need_h and src_meta["height"] % 2 == 1
    if pad_w or pad_h:
        print(f"[VideoIO] {os.path.basename(out_path)}: {src_meta['width']}x{src_meta['height']} "
              f"is odd for {pix}; padding to even")
        filters = {"fillborders_pad": None, **filters}
    vf = _filter_graph(filters)
    if pad_w or pad_h:
        pad = (f"pad=w=iw+{int(pad_w)}:h=ih+{int(pad_h)}:x=0:y=0,"
               f"fillborders=right={int(pad_w)}:bottom={int(pad_h)}:mode=smear")
        vf = vf.replace("fillborders_pad=None", pad)
    if vf:
        video_opts += ["-vf", vf]
    video_opts += ["-c:v", vcodec, "-pix_fmt", profile.get("pix_fmt", "yuv420p")]
    for key, value in {**profile.get("cmd", {}), **profile.get("field_order_kwargs", {})}.items():
        video_opts += [f"-{key}", str(value)]
    if vcodec == "prores_ks":
        video_opts += ["-profile:v", str(profile["ffmpeg_profile_value"])]
    for key, value in profile.get("codec_opts", {}).items():
        video_opts += [f"-{key}", str(value)]

    passlog = os.path.join(work_dir, f".ffpass_{uuid.uuid4().hex}")
    bitrate = profile.get("bit_rate")
    passes: list[list[str]]
    if copy:  # the intermediate already is the final stream; filters were applied on write
        video_opts = ["-c:v", "copy"]
        passes = [[]]
    elif bitrate:
        bitrate = max(1, int(bitrate * bitrate_scale))
        rate = ["-b:v", str(bitrate)]
        if vcodec in _PASS_CODECS:
            rate += ["-qcomp", "1.0"]
            passes = [rate + ["-pass", "1", "-passlogfile", passlog],
                      rate + ["-pass", "2", "-passlogfile", passlog]]
        elif vcodec in _X265_CODECS:
            passes = [rate + ["-x265-params", f"pass=1:stats={passlog}.log:qcomp=1.0"],
                      rate + ["-x265-params", f"pass=2:stats={passlog}.log:qcomp=1.0"]]
        else:
            passes = [rate]
    else:
        passes = [["-crf", str(profile.get("crf", 12))]]

    rotated = bool(source_meta.get("rotate"))
    encoded = (os.path.join(work_dir, f".enc_{uuid.uuid4().hex}{os.path.splitext(out_path)[1]}")
               if rotated else out_path)

    mux_opts = []
    time_base = source_meta.get("time_base") or ""
    if "/" in time_base and os.path.splitext(out_path)[1].lower() in _ISOBMFF_EXTS:
        mux_opts += ["-video_track_timescale", time_base.split("/")[1]]

    # Audio and metadata come from the source. Audio is stream-copied; when this output
    # covers only part of the video the audio is first cut to match, with the seek on
    # the *output* side — an input-side -ss with stream copy makes ffmpeg 4.4 keep every
    # earlier packet (hidden behind an edit list), doubling the audio stream's size.
    n_frames = src_meta["num_frame"]
    partial = start_frame > 0 or n_frames < source_meta["num_frame"]
    want_audio = audio and source_meta.get("has_audio")
    audio_src = source_meta["path"]
    cut_audio = None
    if want_audio and partial:
        cut_audio = os.path.join(work_dir, f".audio_{uuid.uuid4().hex}.mka")

    ff = ["ffmpeg", "-v", "error", "-y"]
    try:
        if cut_audio:
            cmd = ff + ["-i", source_meta["path"], "-map", "0:a", "-c", "copy",
                        "-ss", f"{start_frame / fps:.6f}", "-t", f"{n_frames / fps:.6f}",
                        cut_audio]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"[VideoIO] audio cut failed:\n{result.stderr}")
            audio_src = cut_audio
        for i, rate in enumerate(passes):
            last = i == len(passes) - 1
            if not last:  # analysis pass: video only, output discarded
                cmd = ff + ["-noautorotate", "-i", src, "-map", "0:v:0", *video_opts, *rate,
                            "-an", "-f", "mp4", os.devnull]
            else:
                # Inputs: 0 = frames, 1 = source (metadata), 2 = audio (source or cut).
                cmd = ff + ["-noautorotate", "-i", src, "-i", source_meta["path"]]
                if want_audio:
                    cmd += ["-i", audio_src]
                cmd += ["-map", "0:v:0"]
                if want_audio:
                    cmd += ["-map", "2:a", "-c:a", "copy"]
                    for j in range(source_meta.get("audio_streams", 1)):
                        cmd += [f"-map_metadata:s:a:{j}", f"1:s:a:{j}"]
                cmd += ["-map_metadata", "1", "-map_metadata:s:v:0", "1:s:v:0",
                        *video_opts, *rate, *mux_opts, encoded]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(
                    f"[VideoIO] final encode failed for {out_path}:\n{result.stderr}"
                )
        if rotated:
            # ffmpeg 4.4 reads back the negation of the angle it is given.
            write_angle = (360 - source_meta["rotate"]) % 360
            cmd = ff + ["-i", encoded, "-map", "0", "-c", "copy",
                        "-metadata:s:v:0", f"rotate={write_angle}", *mux_opts, out_path]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"[VideoIO] rotation remux failed:\n{result.stderr}")
    finally:
        for leftover in glob.glob(passlog + "*"):
            os.remove(leftover)
        if rotated and os.path.exists(encoded):
            os.remove(encoded)
        if cut_audio and os.path.exists(cut_audio):
            os.remove(cut_audio)
    return probe_video(out_path)["num_frame"]


def finalize_clips(
    parts: Sequence[tuple[str, bool]],
    out_path: str,
    source_meta: dict,
    start_frame: int,
    bitrate_scale: float = 1.0,
    work_dir: str | None = None,
) -> int:
    """Merge lossless clip intermediates and encode them into the source's format.

    ``parts`` are ``(path, reverse)`` in global time order (see :func:`merge_clips`).
    A single forward part is encoded directly; otherwise the parts are first joined
    into one lossless file, so the final output still goes through exactly one lossy
    encode. ``start_frame`` is the global index of the first output frame, used to
    cut the source's audio to match.
    """
    work_dir = work_dir or os.path.dirname(os.path.abspath(out_path))
    profile = encode_profile(source_meta)
    if len(parts) == 1 and not parts[0][1]:
        return finalize_video(parts[0][0], out_path, profile, source_meta,
                              start_frame=start_frame, bitrate_scale=bitrate_scale,
                              work_dir=work_dir)
    inter_profile = encode_profile(source_meta, lossless=True)
    joined = os.path.join(work_dir, f".join_{uuid.uuid4().hex}{inter_profile['ext']}")
    try:
        merge_clips(parts, joined, source_meta["fps"], profile=inter_profile)
        return finalize_video(joined, out_path, profile, source_meta,
                              start_frame=start_frame, bitrate_scale=bitrate_scale,
                              work_dir=work_dir)
    finally:
        if os.path.exists(joined):
            os.remove(joined)


def save_video_like_source(
    frames: Iterable,
    out_path: str,
    source_path: str,
    start_frame: int = 0,
    match_bitrate_per_pixel: bool = True,
    audio: bool = True,
    display_oriented: bool = False,
) -> int:
    """Write in-memory frames as a video matching `source_path`'s format and metadata.

    For callers holding a whole result in memory (the batch scripts). Frames go to a
    lossless intermediate first, then through :func:`finalize_video`, so the output
    gets the same format / bitrate / audio / metadata treatment as ``infer.py``'s.

    Frames may be PIL images or HxWx3 uint8 arrays (HxW grayscale is expanded). When
    their size differs from the source (a crop-only video), the bitrate is scaled by
    the pixel-count ratio if ``match_bitrate_per_pixel``, keeping bits per pixel equal.

    ``display_oriented``: set when the frames were decoded with autorotation — as
    ``cv2.VideoCapture`` does by default. They are turned back to the source's coded
    orientation before encoding, since the output carries the source's rotation tag
    again and would otherwise be rotated twice.
    """
    source_meta = probe_video(source_path)
    work_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(work_dir, exist_ok=True)
    inter_profile = encode_profile(source_meta, lossless=True)
    tmp = os.path.join(work_dir, f".lossless_{uuid.uuid4().hex}{inter_profile['ext']}")
    # np.rot90 by rotate/90 quarter-turns undoes autorotation (checked for 90/180/270).
    unrotate = (source_meta["rotate"] // 90) % 4 if display_oriented else 0
    writer = None
    try:
        for frame in frames:
            arr = np.asarray(frame)
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, None], 3, axis=2)
            elif arr.shape[2] == 4:
                arr = arr[:, :, :3]
            if unrotate:
                arr = np.ascontiguousarray(np.rot90(arr, unrotate))
            if writer is None:
                writer = VideoWriterFfmpeg(
                    tmp, arr.shape[1], arr.shape[0], source_meta["fps"], profile=inter_profile,
                )
            writer.write(arr)
        if writer is None:
            raise ValueError(f"[VideoIO] no frames to write to {out_path}")
        writer.close()
        scale = 1.0
        if match_bitrate_per_pixel:
            scale = (writer.width * writer.height) / float(
                source_meta["width"] * source_meta["height"])
        return finalize_video(tmp, out_path, encode_profile(source_meta), source_meta,
                              start_frame=start_frame, audio=audio,
                              bitrate_scale=scale, work_dir=work_dir)
    finally:
        if writer is not None:
            writer.close()
        if os.path.exists(tmp):
            os.remove(tmp)


def save_lossless_video(frames: Iterable, out_path: str, fps: float) -> int:
    """Write frames losslessly (x264 qp 0, 4:4:4) with an exact frame count.

    For pipeline *inputs* such as rendered mask videos, where fidelity matters more
    than matching a source: a lossy encode can move pixels across the mask
    binarisation threshold. RGB round-trip error is at most 2/255 (matrix rounding),
    and binary 0/255 masks come back exact.
    """
    profile = encode_profile({"codec_name": "h264", "pix_fmt": "yuv444p"}, lossless=True)
    writer = None
    try:
        for frame in frames:
            arr = np.asarray(frame)
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, None], 3, axis=2)
            elif arr.shape[2] == 4:
                arr = arr[:, :, :3]
            if writer is None:
                writer = VideoWriterFfmpeg(out_path, arr.shape[1], arr.shape[0], fps,
                                           profile=profile)
            writer.write(arr)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise ValueError(f"[VideoIO] no frames to write to {out_path}")
    return writer.frames_written



# ──────────────────────────────────────────────────────────────────────────────
# Stream-copy finish: source audio / metadata / rotation on an already-final encode
# ──────────────────────────────────────────────────────────────────────────────

# audio codecs stream-copied into .mp4 / .m4v (anything else becomes AAC)
_MP4_AUDIO = frozenset({"aac", "mp3", "ac3", "eac3", "alac", "opus", "flac"})


def _audio_codecs(path: str) -> list[str]:
    return [x["codec_name"] for x in probe_metadata(path)["streams"] if x["codec_type"] == "audio"]


def remux_like_source(
    video_path: str,
    out_path: str,
    source_meta: dict,
    n_frames: int | None = None,
    fps: float | None = None,
    audio: bool = True,
) -> None:
    """`video_path` (its video stream already at the final codec / rate) -> `out_path`
    with the source's audio, global + stream metadata, track timescale and display
    rotation. The final mux copies the already encoded video stream.

    Audio covers the output's frames: ``n_frames`` of the source from frame 0, cut on the
    output side as finalize_video does. It is stream-copied where possible, with a
    container-compatible audio encoder as fallback. Not
    added when ``fps`` (the output's) differs from the source's: the timing would not match.
    """
    src_fps = float(source_meta["fps"])
    want_audio = audio and source_meta.get("has_audio")
    if want_audio and fps is not None and abs(fps - src_fps) > 1e-3 * src_fps:
        print(f"[VideoIO] {os.path.basename(out_path)}: output fps {fps:g} != source "
              f"{src_fps:g}; audio not added")
        want_audio = False
    n_frames = source_meta["num_frame"] if n_frames is None else n_frames
    partial = n_frames < source_meta["num_frame"]

    out_ext = os.path.splitext(out_path)[1].lower()
    mux_opts = []
    time_base = source_meta.get("time_base") or ""
    # only an mp4 / mov timescale carries over (mkv's 1/1000 would jitter 29.97 fps)
    if ("/" in time_base and out_ext in _ISOBMFF_EXTS
            and container_ext(source_meta["path"]) in _ISOBMFF_EXTS):
        mux_opts += ["-video_track_timescale", time_base.split("/")[1]]

    in_opts = []
    rotation = source_meta.get("display_rotation") or 0.0
    if rotation:
        if _ffmpeg_major_version() >= 6:   # -display_rotation: input option, ffmpeg >= 6
            in_opts += ["-display_rotation:v:0", f"{rotation:g}"]
        else:                               # ffmpeg 4.4 reads back the negated angle
            mux_opts += ["-metadata:s:v:0", f"rotate={(360 - source_meta['rotate']) % 360}"]

    def run(audio_codec):
        # inputs: 0 = video, 1 = source (metadata + audio)
        cmd = ["ffmpeg", "-v", "error", "-y", *in_opts, "-i", video_path, "-i", source_meta["path"],
               "-map", "0:v:0"]
        if audio_codec:
            cmd += ["-map", "1:a", "-c:a", audio_codec]
            if audio_codec != "copy":
                cmd += ["-b:a", "320k"]
            for j in range(source_meta.get("audio_streams", 1)):
                cmd += [f"-map_metadata:s:a:{j}", f"1:s:a:{j}"]
            if partial:
                cmd += ["-t", f"{n_frames / src_fps:.6f}"]
        cmd += ["-c:v", "copy", "-map_metadata", "1", "-map_metadata:s:v:0", "1:s:v:0",
                # the source's own rotate tag / encoder string must not ride along
                "-metadata:s:v:0", "rotate=", "-metadata:s:v:0", "encoder=",
                *mux_opts, out_path]
        return run_process(cmd)

    fallback_audio = {
        ".webm": "libopus", ".wmv": "wmav2", ".mpg": "mp2", ".mpeg": "mp2",
    }.get(out_ext, "aac")
    audio_codec = None
    if want_audio:
        audio_codec = "copy"
        if out_ext in (".mp4", ".m4v"):
            codecs = source_meta.get("audio_codecs")
            if codecs is None:
                codecs = _audio_codecs(source_meta["path"])
            # ffmpeg muxes e.g. PCM into .mp4, but most players cannot play it.
            if any(c not in _MP4_AUDIO for c in codecs):
                audio_codec = fallback_audio
    result = run(audio_codec)
    if result.returncode != 0 and audio_codec == "copy":
        print(f"[VideoIO] {os.path.basename(out_path)}: audio stream copy failed, re-encoding with {fallback_audio}")
        result = run(fallback_audio)
    if result.returncode != 0:
        raise RuntimeError(f"[VideoIO] remux failed for {out_path}:\n{result.stderr}")
