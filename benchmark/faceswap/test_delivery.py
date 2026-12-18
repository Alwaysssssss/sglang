# SPDX-License-Identifier: Apache-2.0
"""Exercise the service encoder and muxer with real FFmpeg streams, without H3."""

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.delivery import MediaError, encode_result, validate_source
from runtime.faceswap.media import _X264
from runtime.faceswap.pipeline import Request


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-y", *args])


def streams(path):
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-of",
            "json",
            path,
        ]
    )
    return json.loads(result)["streams"]


def audio(path, index):
    return ffmpeg("-i", path, "-map", f"0:a:{index}", "-c", "copy", "-f", "data", "-")


class DeliveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.raw = cls.root / "h3.mp4"
        ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=96x64:r=24",
            "-frames:v",
            "124",
            *_X264,
            cls.raw,
        )
        cls.source = cls.root / "input.mov"
        ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=120x72:r=25:d=4.2,drawbox=x=0:y=0:w=6:h=ih:color=red:t=fill",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4.2",
            "-itsoffset",
            "0.12",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:duration=0.6",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:a",
            "-c:a",
            "pcm_s16le",
            "-vf",
            "setsar=4/3,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
            *_X264,
            cls.source,
        )
        cls.req = Request(
            cls.source,
            cls.root / "head.png",
            42,
            "auto",
            preserve_audio=True,
            source_format=True,
        )

    def encode(self, req, count=105, rate="25", size=(120, 72), crop=None):
        width, height = size
        work = Path(tempfile.mkdtemp(dir=self.root))
        job = SimpleNamespace(
            request=req,
            row={
                "num_frames": count,
                "size": [64, 96],
                "source": {
                    "width": width,
                    "height": height,
                    "crop_box_xyxy": crop or [0, 0, width, height],
                },
            },
        )
        validate_source(req)
        result, w, h = encode_result(
            job, ["-i", str(self.raw)], work, None, rate, _X264
        )
        output = streams(result)
        video = output[0]
        self.assertEqual((w, h), (video["width"], video["height"]))
        self.assertEqual(int(video["nb_read_frames"]), count)
        return result, output

    def test_copy_all_audio_restore_crop_and_source_profile(self):
        result, output = self.encode(self.req, crop=[6, 0, 114, 72])
        self.assertEqual(result.suffix, ".mov")
        original = streams(self.source)
        self.assertEqual(len(output), 3)
        for key in (
            "width",
            "height",
            "avg_frame_rate",
            "sample_aspect_ratio",
            "codec_name",
            "pix_fmt",
            "color_space",
            "color_primaries",
            "color_transfer",
        ):
            self.assertEqual(output[0][key], original[0][key], key)
        for index in range(2):
            self.assertEqual(audio(result, index), audio(self.source, index))
            self.assertEqual(
                output[index + 1]["start_time"], original[index + 1]["start_time"]
            )
        pixel = ffmpeg(
            "-i",
            result,
            "-vf",
            "crop=2:2:0:0",
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        )
        self.assertGreater(pixel[0], 160)
        self.assertLess(pixel[1], 80)

    def test_audio_trim_and_mute(self):
        _, output = self.encode(self.req, count=100)
        self.assertAlmostEqual(float(output[1]["duration"]), 4, delta=0.025)
        self.assertAlmostEqual(float(output[2]["duration"]), 0.6, delta=0.001)
        result, muted = self.encode(
            replace(self.req, preserve_audio=False, source_format=False)
        )
        self.assertEqual(result.name, "result.mp4")
        self.assertEqual(len(muted), 1)
        self.assertEqual(muted[0]["width"], 96)

    def test_vfr_requires_explicit_mute(self):
        source = self.root / "vfr.mov"
        ffmpeg(
            "-i",
            self.source,
            "-map",
            "0:v",
            "-map",
            "0:a",
            "-vf",
            "select=not(eq(n\\,10))",
            "-vsync",
            "vfr",
            "-c:v",
            "libx264",
            "-c:a",
            "copy",
            source,
        )
        req = replace(self.req, video=source)
        with self.assertRaisesRegex(MediaError, "VFR"):
            validate_source(req)
        validate_source(replace(req, preserve_audio=False))

    def test_silent_containers(self):
        for ext, encoder in (
            ("mp4", "libx264"),
            ("m4v", "libx264"),
            ("avi", "mpeg4"),
            ("mkv", "libx264"),
            ("webm", "libvpx-vp9"),
            ("mov", "prores_ks"),
        ):
            with self.subTest(ext=ext):
                src = self.root / ("silent." + ext)
                ffmpeg("-i", self.raw, "-frames:v", "22", "-an", "-c:v", encoder, src)
                result, output = self.encode(
                    replace(self.req, video=src), count=22, rate="24", size=(96, 64)
                )
                self.assertEqual(result.suffix, "." + ext)
                self.assertEqual(len(output), 1)
                self.assertEqual(output[0]["codec_name"], streams(src)[0]["codec_name"])

    def test_odd_geometry_and_fractional_rate(self):
        src = self.root / "odd.mp4"
        ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=97x65:r=30000/1001",
            "-frames:v",
            "22",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv444p",
            src,
        )
        _, output = self.encode(
            replace(self.req, video=src), count=22, rate="30000/1001", size=(97, 65)
        )
        self.assertEqual(output[0]["pix_fmt"], "yuv444p")
        self.assertEqual(output[0]["avg_frame_rate"], "30000/1001")
