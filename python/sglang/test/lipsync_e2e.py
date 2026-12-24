#!/usr/bin/env python3
"""通过运行中的 X-Dub 服务测试讲话人检测、轨迹传递和唇形同步。"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def call(base_url, route, timeout, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(
        base_url.rstrip("/") + route,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    print(f"{request.get_method()} {route}", flush=True)
    started = time.monotonic()
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as exc:
        detail = exc.read(2000).decode(errors="replace")
        raise RuntimeError(f"{route} 返回 HTTP {exc.code}，{detail}") from exc
    print(f"  耗时 {time.monotonic() - started:.1f} 秒", flush=True)
    return result


def check_video(output_path, detection, frame_limit):
    path = Path(output_path)
    if not path.is_file():
        raise ValueError(f"本机无法读取服务返回的输出文件 {path}")
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_frames",
            "-show_streams",
            "-show_entries",
            "stream=codec_type,time_base:frame=media_type,pts,nb_samples",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if probe.returncode or probe.stderr.strip():
        raise ValueError(f"ffprobe 读取 {path} 失败，{probe.stderr.strip()}")
    media = json.loads(probe.stdout)
    frames = media.get("frames", [])
    video_pts = [frame["pts"] for frame in frames if frame["media_type"] == "video"]
    audio_samples = sum(
        int(frame["nb_samples"]) for frame in frames if frame["media_type"] == "audio"
    )
    if audio_samples == 0:
        raise ValueError(f"{path} 缺少可解码的音轨")
    timeline = detection["timeline"]
    count = min(frame_limit, detection["num_frames"])
    if (
        count < 1
        or len(video_pts) != count
        or len(timeline["pts"]) != detection["num_frames"]
    ):
        raise ValueError(f"帧数不一致，预期 {count} 帧，输出 {len(video_pts)} 帧")
    video_stream = next(
        stream for stream in media["streams"] if stream["codec_type"] == "video"
    )
    out_tb = Fraction(video_stream["time_base"])
    src_tb = Fraction(timeline["time_base"])
    origin = Fraction(timeline["origin"])
    # MP4 的 edit list 可能将首帧偏移舍入到毫秒。
    tolerance = max(out_tb / 2, Fraction(1, 1000))
    for i, pts in enumerate(video_pts):
        expected = timeline["pts"][i] * src_tb - origin
        actual = pts * out_tb
        if abs(actual - expected) > tolerance:
            raise ValueError(
                f"第 {i} 帧时间戳不匹配，预期 {float(expected):.6f}s，实际 {float(actual):.6f}s"
            )
    print(f"通过：{count} 帧，显示时间戳匹配，音轨解码得到 {audio_samples} 个采样。")


def media_path(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"文件不存在：{path}")
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url", default="http://127.0.0.1:30000", help="服务根地址"
    )
    parser.add_argument(
        "--video", type=media_path, required=True, help="待检测并同步的视频"
    )
    parser.add_argument(
        "--audio", type=media_path, help="同步使用的目标音频，默认使用视频音轨"
    )
    parser.add_argument(
        "--detect-audio",
        type=media_path,
        help="检测使用的原始讲话音频，默认使用视频音轨",
    )
    parser.add_argument(
        "--clip",
        type=float,
        nargs=2,
        default=(0, 2.5),
        metavar=("START", "END"),
        help="用于选择讲话人的时间段（秒），默认 0 2.5",
    )
    parser.add_argument(
        "--face", type=int, help="手动选择从 0 开始的人脸编号，默认使用片段推荐值"
    )
    parser.add_argument(
        "--frames", type=int, default=77, help="从视频开头同步的帧数，默认 77"
    )
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--timeout", type=float, default=1800, help="单次 HTTP 请求超时秒数"
    )
    args = parser.parse_args()
    start, end = args.clip
    if not all(map(math.isfinite, args.clip)) or not 0 <= start < end:
        parser.error("--clip 需要满足 0 <= START < END")
    if (
        not 1 <= args.frames <= 282
        or not 1 <= args.steps <= 100
        or not 0 <= args.seed < 2**63
    ):
        parser.error("--frames 范围为 1–282，--steps 为 1–100，--seed 为 0 到 2^63-1")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout 必须为正数")
    if not shutil.which("ffprobe"):
        parser.error("请将 FFmpeg 的 ffprobe 加入 PATH")

    health = call(args.base_url, "/health", args.timeout)
    if health.get("status") != "ok":
        raise ValueError(f"服务健康检查失败：{health}")
    detection = call(
        args.base_url,
        "/xdub/detect",
        args.timeout,
        {
            "video": args.video,
            "audio": args.detect_audio,
            "clips": [{"startTime": start, "endTime": end}],
        },
    )
    faces = detection["faces"]
    clip = detection["clips"][0]
    face = clip["faceNumber"] if args.face is None else args.face
    print(
        f"检测到 {len(faces)} 条人脸轨迹，片段得分 {clip['scores']}，推荐编号 {clip['faceNumber']}"
    )
    if not 0 <= face < len(faces):
        raise ValueError(f"无法选择人脸 {face}，请检查素材、--clip 或 --face")
    print(f"使用人脸 {face} 的轨迹进行同步。")
    result = call(
        args.base_url,
        "/xdub/sync",
        args.timeout,
        {
            "video": args.video,
            "audio": args.audio,
            "track": faces[face]["track"],
            "frames": args.frames,
            "steps": args.steps,
            "seed": args.seed,
        },
    )
    print(f"输出视频：{result['output_path']}", flush=True)
    check_video(result["output_path"], detection, args.frames)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as exc:
        sys.exit(f"测试失败：{exc}")
