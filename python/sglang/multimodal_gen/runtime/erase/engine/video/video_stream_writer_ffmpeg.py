# SPDX-License-Identifier: Apache-2.0
import logging
import os
import subprocess
from contextlib import suppress
from pathlib import Path

import ffmpeg

from .video_info_ffmpeg import VideoInfoFfmpeg
from .video_stream_writer import VideoStreamWriter

logger = logging.getLogger(__name__)

_LIBX264_PIX_FMTS = {
    "yuv420p",
    "yuvj420p",
    "yuv422p",
    "yuvj422p",
    "yuv444p",
    "yuvj444p",
    "yuv420p10le",
    "yuv422p10le",
    "yuv444p10le",
}


# ffprobe -v quiet -select_streams v:0 -show_streams -print_format json test.mp4
class VideoStreamWriterFfmpeg(VideoStreamWriter):
    def __init__(
        self,
        save_path: str | None = None,
        writer: subprocess.Popen | None = None,
        refer_file: str | None = None,
        loglevel="warning",
        write_async: bool = True,
        enable: bool = True,
        **kwargs,
    ):
        self.write_async = write_async
        self.empty_stream = True
        self.is_close = True
        self.process = None
        self.path = save_path
        # Only writers we construct can be restarted and replayed from frame 0.
        self._replay_buffer: list[bytes] | None = None
        if not enable:
            return

        if self.path is not None:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)

        if writer is not None:
            self.process = writer
            self.is_close = False
            return

        profile = self.construct_profile(kwargs, refer_file=refer_file)

        for k, v in self.get_default_arg().items():
            if k not in profile:
                profile[k] = v

        assert "width" in profile and "height" in profile, (
            "need width * height while set writer of file"
        )

        addition_filter = {}
        if "cmd_scale" in profile:
            addition_filter["scale"] = profile["cmd_scale"]

        if "setfield" in profile:
            addition_filter["setfield"] = profile["setfield"]

        # Tag the color properties on the frames themselves via setparams.
        # Passing colorspace/color_trc/color_primaries as *output* options does
        # not make the mov muxer emit a `colr` atom for prores_ks, so the tags
        # are silently dropped and downstream readers fall back to guessing the
        # matrix (bt601 instead of bt709 -> visible color shift). setparams
        # marks the frames, which the muxer then writes out as `colr`.
        setparams = {}
        if profile.get("color_space", None) is not None:
            setparams["colorspace"] = profile["color_space"]
        if profile.get("color_transfer", None) is not None:
            setparams["color_trc"] = profile["color_transfer"]
        if profile.get("color_primaries", None) is not None:
            setparams["color_primaries"] = profile["color_primaries"]
        if setparams:
            addition_filter["setparams"] = setparams

        cmd = ffmpeg.input(
            "pipe:",
            format=profile.get("format", "rawvideo"),
            pix_fmt=profile.get("rgb_fmt", "rgb24"),
            s="{}x{}".format(int(profile["width"]), int(profile["height"])),
            r=profile.get("fps", 30),
        )

        for filer, value in addition_filter.items():
            if isinstance(value, dict):
                cmd = cmd.filter(filer, **value)
            else:
                cmd = cmd.filter(filer, value)

        self._profile = profile
        self._input_cmd = cmd
        self._loglevel = loglevel
        self._replay_limit = int(profile.get("replay_buffer_frames", 3))
        self._replay_buffer = []
        self._start_process()
        self.is_close = False

    def _start_process(self, *, fallback: bool = False):
        profile = self._profile
        options = dict(
            vcodec=profile["vcodec"],
            pix_fmt=profile["pix_fmt"],
            loglevel=self._loglevel,
            r=profile["fps"],
            **profile["cmd"],
            **profile["field_order_kwargs"],
        )
        intra = profile.get("is_intra", False)
        if fallback:
            options.update(vcodec="libx264", crf=profile.get("fallback_crf", 18))
            if options["pix_fmt"] not in _LIBX264_PIX_FMTS:
                options["pix_fmt"] = "yuv420p"
            if intra:
                options["g"] = 1
        elif intra and profile["vcodec"] in ("libx264", "h264"):
            # Preserve all-intra H.264 according to stream metadata, including
            # sources outside the old 4K MXF special case.
            options.update(vcodec="libx264", g=1, crf=profile.get("crf", 14))
        else:
            options["video_bitrate"] = profile["bit_rate"]
            if profile["vcodec"] == "prores_ks":
                options["profile:v"] = profile["ffmpeg_profile_value"]

        output = self._input_cmd.output(self.path, **options).overwrite_output()
        self.process = output.run_async(
            pipe_stdin=True, cmd=profile.get("ffmpeg_bin", "/opt/conda/bin/ffmpeg")
        )

    def _stop_failed_process(self):
        with suppress(OSError, ValueError):
            self.process.stdin.close()
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=5)

    def _restart_with_fallback(self, error: Exception, data: bytes):
        # The pipe can accept frames before FFmpeg opens its encoder. Include
        # the failed write and disable any further retries before replaying.
        frames = self._replay_buffer
        self._replay_buffer = None
        frames.append(data)
        logger.warning(
            "FFmpeg startup failed (%s), replaying %d frames with libx264",
            error,
            len(frames),
        )
        self._stop_failed_process()
        self._start_process(fallback=True)
        for frame in frames:
            self.process.stdin.write(frame)
        if not self.write_async:
            self.process.stdin.flush()
        # A live process waits for more input. An early exit indicates that
        # the new encoder also failed, even if the pipe accepted the replay.
        try:
            rc = self.process.wait(
                timeout=self._profile.get("fallback_probe_timeout", 0.5)
            )
        except subprocess.TimeoutExpired:
            return
        raise BrokenPipeError(f"fallback FFmpeg exited during startup with code {rc}")

    def get_default_arg(self) -> dict:
        return {
            "format": "rawvideo",
            "pix_fmt": "yuv420p",
            "rgb_fmt": "rgb24",
            "fps": 30,
            "vcodec": "libx264",
            "bit_rate": 10000000,
            "field_order": "progressive",
            "field_order_kwargs": {},
        }

    def construct_profile(self, args: dict, refer_file=None) -> dict:
        profile = {}
        if refer_file is not None:
            profile = VideoInfoFfmpeg(refer_file).meta_data

        for k, v in args.items():
            profile[k] = v

        if ("cmd_scale" not in profile) and (
            profile.get("color_space", None) is not None
        ):
            if "bt601" in profile["color_space"]:
                color_matrix = "bt601"
            elif "bt470" in profile["color_space"]:
                color_matrix = "bt470"
            elif "bt2020" in profile["color_space"]:
                color_matrix = "bt2020"
            else:
                color_matrix = profile["color_space"]
            cmd_scale = {
                "in_color_matrix": f"{color_matrix}",
                "out_color_matrix": f"{color_matrix}",
            }
            profile["cmd_scale"] = cmd_scale

        if "cmd" not in profile:
            cmd = {}
            if profile.get("color_space", None) is not None:
                cmd["colorspace"] = profile["color_space"]
            if profile.get("color_transfer", None) is not None:
                cmd["color_trc"] = profile["color_transfer"]
            if profile.get("color_primaries", None) is not None:
                cmd["color_primaries"] = profile["color_primaries"]
            profile["cmd"] = cmd
        if ("color_transfer" in profile["cmd"]) and (
            profile["cmd"]["color_transfer"] == "reserved"
        ):
            profile["cmd"]["color_trc"] = "bt709"
        if ("color_primaries" in profile["cmd"]) and (
            profile["cmd"]["color_primaries"] == "reserved"
        ):
            profile["cmd"]["color_primaries"] = "bt709"
        if ("color_trc" in profile["cmd"]) and (
            profile["cmd"]["color_trc"] == "reserved"
        ):
            profile["cmd"]["color_trc"] = "bt709"

        if ("color_transfer" in profile) and (profile["color_transfer"] == "reserved"):
            profile["color_trc"] = "bt709"
        if ("color_primaries" in profile) and (
            profile["color_primaries"] == "reserved"
        ):
            profile["color_primaries"] = "bt709"
        if "color_trc" in profile and profile["color_trc"] == "reserved":
            profile["color_trc"] = "bt709"

        print("profile", profile)
        if refer_file is not None:
            probe = ffmpeg.probe(refer_file)
            video_streams = [
                stream for stream in probe["streams"] if stream["codec_type"] == "video"
            ]

            stream = video_streams[0]
            codec = stream["codec_name"].lower()
            codec_profile = (stream.get("profile") or "").lower()
            if "vcodec" not in profile:
                profile["vcodec"] = {"prores": "prores_ks", "h264": "libx264"}.get(
                    codec, stream["codec_name"]
                )
            if "is_intra" not in profile:
                profile["is_intra"] = "intra" in codec_profile or codec in (
                    "prores",
                    "dnxhd",
                    "mjpeg",
                    "mjpegb",
                    "png",
                )

            ffmpeg_profile_value_map = {
                "unknown": "3",
                "proxy": "0",
                "lt": "1",
                "standard": "2",
                "hq": "3",
                "4444": "4",
                "4444 xq": "5",
            }

            if "ffmpeg_profile_value" not in profile:
                profile["ffmpeg_profile_value"] = ffmpeg_profile_value_map.get(
                    codec_profile, "3"
                )

            if "field_order" not in profile:
                field_order = stream.get("field_order")

                if field_order in ["top", "top_field_first", "tb", "tt", "tff"]:
                    profile["field_order"] = "top_field_first"
                elif field_order in [
                    "bottom",
                    "bottom_field_first",
                    "bb",
                    "bt",
                    "bff",
                ]:
                    profile["field_order"] = "bottom_field_first"
                elif field_order == "progressive":
                    profile["field_order"] = "progressive"
                elif field_order == "interlaced":
                    profile["field_order"] = "interlaced"
                elif field_order is None:
                    profile["field_order"] = "progressive"
                # else:
                #     return "unknown_profile["field_order"]"

            if "field_order_kwargs" not in profile and "field_order" in profile:
                profile["field_order_kwargs"] = {}
                if profile["field_order"] in [
                    "top_field_first",
                    "bottom_field_first",
                    "interlaced",
                ]:
                    profile["field_order_kwargs"]["flags"] = "+ildct+ilme"
                    if profile["field_order"] == "top_field_first":
                        profile["field_order_kwargs"]["top"] = 1
                        # profile["field_order_kwargs"]["vf"] = "setfield=tff"
                    elif profile["field_order"] == "bottom_field_first":
                        profile["field_order_kwargs"]["top"] = 0
                        # profile["field_order_kwargs"]["vf"] = "setfield=bff"
                elif profile["field_order"] == "progressive":
                    pass
                else:
                    print(
                        f"Warning: Unrecognized scan type {profile['field_order']}. Defaulting to progressive processing."
                    )
                profile = self.field_order_compatible(profile)

        return profile

    def field_order_compatible(self, profile: dict) -> dict:
        if (VideoStreamWriterFfmpeg.get_ffmpeg_version() >= 7) and (
            "top" in profile.get("field_order_kwargs", {})
        ):
            if profile["field_order_kwargs"]["top"] == 1:
                del profile["field_order_kwargs"]["top"]
                profile["setfield"] = "tff"
            elif profile["field_order_kwargs"]["top"] == 0:
                del profile["field_order_kwargs"]["top"]
                profile["setfield"] = "bff"
            else:
                raise ValueError(
                    f"unknown -top={profile['field_order_kwargs']['top']} for early ffmpeg version to -vf"
                )
        return profile

    def get_ffmpeg_version() -> int:
        import re
        import subprocess

        try:
            result = subprocess.run(
                ["ffmpeg", "-version"], stdout=subprocess.PIPE, text=True, check=True
            )
            match = re.search(r"ffmpeg version (\d+)\.", result.stdout)
            if match:
                return int(match.group(1))
        except (OSError, subprocess.CalledProcessError):
            return -1
        return -1

    @staticmethod
    def create_writer(
        save_path: str,
        width: int,
        height: int,
        fps: float,
        vcodec: str = "libx264",
        encode_fmt: str = "yuv420p",
        input_fmt: str = "rgb24",
        crf: int = 28,
        loglevel="warning",
        resize_to: tuple | None = None,
    ) -> subprocess.Popen:
        os.makedirs(Path(save_path).parent.resolve(), exist_ok=True)
        tmp = ffmpeg.input(
            "pipe:",
            format="rawvideo",
            pix_fmt=input_fmt,
            s=f"{width}x{height}",
            r=fps,
        )

        if resize_to is not None:
            tmp = tmp.filter("scale", resize_to[0], resize_to[1])

        process = (
            tmp.output(
                f"{save_path}",
                pix_fmt=encode_fmt,
                vcodec=vcodec,
                r=fps,
                loglevel=loglevel,
                crf=crf,
            )
            .overwrite_output()
            .run_async(pipe_stdin=True)
        )
        return process

    def Write(self, data: bytes, return_info: bool = False) -> bool | tuple[bool, str]:
        if self.is_close:
            return (False, "Write to a closed stream") if return_info else False

        try:
            if self._replay_buffer is not None and self.process.poll() is not None:
                raise BrokenPipeError(
                    f"FFmpeg exited with code {self.process.returncode}"
                )
            self.process.stdin.write(data)
            if not self.write_async:
                self.process.stdin.flush()
            if self._replay_buffer is not None:
                if len(self._replay_buffer) < self._replay_limit:
                    self._replay_buffer.append(data)
                else:
                    self._replay_buffer = None
        except (OSError, ValueError) as ex:
            message = f"FFmpeg write failed: {ex}"
            if self._replay_buffer is None:
                return (False, message) if return_info else False
            try:
                self._restart_with_fallback(ex, data)
            except (
                OSError,
                ValueError,
                subprocess.SubprocessError,
                ffmpeg.Error,
            ) as retry:
                message += f"; fallback failed: {retry}"
                with suppress(OSError, subprocess.SubprocessError):
                    self._stop_failed_process()
                self.is_close = True
                return (False, message) if return_info else False
        self.empty_stream = False
        return (True, "") if return_info else True

    def Close(self):
        self._replay_buffer = None
        if not self.is_close:
            self.process.stdin.close()

            if not self.empty_stream:
                self.process.wait()
            self.is_close = True

    def __del__(self):
        self.Close()
