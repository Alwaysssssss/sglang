"""视频显示时间轴；整数 PTS 是编解码和恢复校验的权威数据。"""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math


@dataclass
class VideoTimeline:
    pts: list[int]
    duration_ticks: list[int]
    time_base: Fraction
    origin: Fraction = Fraction(0)

    def __post_init__(self):
        self.time_base = Fraction(self.time_base)
        self.origin = Fraction(self.origin)
        if not self.pts or len(self.pts) != len(self.duration_ticks):
            raise ValueError("invalid_video_timeline")
        if self.time_base <= 0 or any(d <= 0 for d in self.duration_ticks):
            raise ValueError("invalid_video_duration")
        if any(b <= a for a, b in zip(self.pts, self.pts[1:])):
            raise ValueError("non_monotonic_video_pts")

    @property
    def times(self):
        return [float(p * self.time_base - self.origin) for p in self.pts]

    @property
    def durations(self):
        return [float(d * self.time_base) for d in self.duration_ticks]

    @property
    def end(self):
        return float((self.pts[-1] + self.duration_ticks[-1]) * self.time_base - self.origin)

    def range(self, start, end):
        times = self.times
        return bisect_left(times, float(start)), bisect_left(times, float(end))

    def to_dict(self):
        return {"version": 2, "pts": self.pts, "duration_ticks": self.duration_ticks,
                "time_base": str(self.time_base), "origin": str(self.origin)}

    @classmethod
    def from_dict(cls, value):
        if value.get("version") != 2:
            raise ValueError("incompatible_timeline")
        return cls(value["pts"], value["duration_ticks"], Fraction(value["time_base"]),
                   Fraction(value["origin"]))

    @property
    def signature(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


def validate_fps(fps, source_rate):
    if fps is None or fps == 0:
        return None
    if isinstance(fps, bool) or not math.isfinite(float(fps)) or fps < 0:
        raise ValueError("invalid_fps")
    try:
        rate = Fraction(source_rate)
    except (ValueError, TypeError, ZeroDivisionError):
        raise ValueError("source_fps_unavailable") from None
    target = Fraction(str(fps))
    if rate <= 0:
        raise ValueError("source_fps_unavailable")
    if target > rate:
        raise ValueError("fps_exceeds_source")
    return target


def read_video(path):
    import av

    frames, pts, durations = [], [], []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        tb = Fraction(stream.time_base)
        starts = [Fraction(s.start_time) * s.time_base for s in container.streams
                  if s.type in ("audio", "video") and s.start_time is not None]
        origin = min(starts) if starts else None
        packet_durations = {}
        for packet in container.demux(stream):
            if packet.pts is not None and packet.duration:
                packet_durations[int(packet.pts * packet.time_base / tb)] = int(packet.duration * packet.time_base / tb)
            for frame in packet.decode():
                if frame.pts is None:
                    raise ValueError("missing_video_pts")
                timestamp = Fraction(frame.pts) * frame.time_base / tb
                if timestamp.denominator != 1:
                    raise ValueError("inexact_video_pts")
                frames.append(frame.to_ndarray(format="bgr24"))
                pts.append(int(timestamp))
        durations = [packet_durations.get(p, 0) for p in pts]
        if not pts:
            raise ValueError("no_video_frames")
        if origin is None:
            origin = pts[0] * tb
        # 中间帧显示到下一帧；末帧优先使用解码 duration，再使用流结束时间。
        durations[:-1] = [b - a for a, b in zip(pts, pts[1:])]
        if stream.duration is not None:
            stream_tail = int((stream.start_time or 0) + stream.duration - pts[-1])
            if stream_tail > 0:
                durations[-1] = stream_tail
        if durations[-1] <= 0:
            raise ValueError("missing_final_frame_duration")
    return frames, VideoTimeline(pts, durations, tb, origin)


def encode_video(frames, path, timeline):
    import av
    import numpy as np
    from pathlib import Path

    if len(frames) != len(timeline.pts):
        raise ValueError("frame_timeline_length_mismatch")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # 将公共时间原点表示成整数 tick，避免视频/音频分别归零丢失偏移。
    tb = Fraction(1, math.lcm(timeline.time_base.denominator, timeline.origin.denominator))
    timestamps = [int((p * timeline.time_base - timeline.origin) / tb) for p in timeline.pts]
    ticks = [int(d * timeline.time_base / tb) for d in timeline.duration_ticks]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264")
        stream.time_base = tb
        stream.codec_context.time_base = tb
        stream.codec_context.max_b_frames = 0
        stream.pix_fmt = "yuv420p"
        first = np.asarray(frames[0])
        stream.width = first.shape[1] + first.shape[1] % 2
        stream.height = first.shape[0] + first.shape[0] % 2
        duration_by_pts = dict(zip(timestamps, ticks))

        def mux(packets):
            for packet in packets:
                if packet.pts is not None:
                    key = int(packet.pts * packet.time_base / tb)
                    duration = duration_by_pts[key]
                    packet.duration = int(duration * tb / packet.time_base)
                container.mux(packet)

        for image, pts, duration in zip(frames, timestamps, ticks):
            array = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)
            array = np.pad(array, ((0, array.shape[0] % 2), (0, array.shape[1] % 2), (0, 0)), mode="edge")
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts, frame.time_base = pts, tb
            mux(stream.encode(frame))
        mux(stream.encode())
