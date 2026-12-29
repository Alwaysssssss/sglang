# SPDX-License-Identifier: Apache-2.0
"""Exercise the erase encoder command and startup replay without a GPU."""

import subprocess
import unittest
from unittest.mock import Mock, call, patch

import ffmpeg
from sglang.multimodal_gen.runtime.erase.engine.video.video_stream_writer_ffmpeg import (
    VideoStreamWriterFfmpeg,
)


class TestEraseWriter(unittest.TestCase):
    def setUp(self):
        self.primary = Mock()
        self.primary.poll.return_value = None
        self.retry = Mock()
        self.retry.wait.side_effect = [subprocess.TimeoutExpired("ffmpeg", 0.5), 0]
        # Keep ffmpeg-python's command generation and replace only the process.
        popen = patch.object(
            subprocess, "Popen", side_effect=[self.primary, self.retry]
        )
        self.start = popen.start()
        self.addCleanup(popen.stop)

    def _writer(self, codec, profile, **kwargs):
        stream = {
            "codec_type": "video",
            "codec_name": codec,
            "profile": profile,
            "pix_fmt": "yuv422p10le",
            "width": 3840,
            "height": 2160,
            "avg_frame_rate": "25/1",
            "bit_rate": "42000000",
            "nb_frames": "25",
            "duration": "1",
        }
        with (
            patch.object(ffmpeg, "probe", return_value={"streams": [stream]}),
            patch.object(VideoStreamWriterFfmpeg, "get_ffmpeg_version", return_value=7),
        ):
            writer = VideoStreamWriterFfmpeg(
                save_path="output.mxf", refer_file="input.mxf", **kwargs
            )
        self.addCleanup(writer.Close)
        return writer

    def _options(self):
        args = self.start.call_args.args[0]
        output_args = args[args.index("-i") + 2 : -2]
        return dict(zip(output_args[::2], output_args[1::2]))

    def test_long_gop_mxf_keeps_bitrate(self):
        self._writer("h264", "High")
        options = self._options()
        self.assertEqual(options["-vcodec"], "libx264")
        self.assertEqual(options["-b:v"], "42000000")
        for arg in ("-g", "-crf", "-avcintra-class", "-x264opts"):
            self.assertNotIn(arg, options)

    def test_intra_profile_uses_crf(self):
        self._writer("h264", "High 4:2:2 Intra", width=1920, height=1080)
        options = self._options()
        self.assertEqual(options["-vcodec"], "libx264")
        self.assertEqual(options["-g"], "1")
        self.assertEqual(options["-crf"], "14")
        self.assertNotIn("-b:v", options)

    def test_prores_startup_replays_all_frames_once(self):
        writer = self._writer("prores", "4444", pix_fmt="yuva444p12le")
        self.assertEqual(self._options()["-vcodec"], "prores_ks")
        self.assertEqual(self._options()["-profile:v"], "4")
        for frame in (b"a", b"b", b"c"):
            self.assertTrue(writer.Write(frame))
        self.primary.stdin.write.side_effect = BrokenPipeError()
        self.assertEqual(writer.Write(b"d", return_info=True), (True, ""))
        self.assertTrue(writer.Write(b"e"))
        self.assertEqual(
            self.retry.stdin.write.call_args_list,
            [call(b"a"), call(b"b"), call(b"c"), call(b"d"), call(b"e")],
        )
        options = self._options()
        self.assertEqual(options["-vcodec"], "libx264")
        self.assertEqual(options["-pix_fmt"], "yuv420p")
        self.assertEqual(options["-crf"], "18")
        self.assertEqual(options["-g"], "1")
        self.assertNotIn("-profile:v", options)
        self.retry.stdin.write.side_effect = BrokenPipeError()
        self.assertFalse(writer.Write(b"f"))
        self.assertEqual(self.start.call_count, 2)

    def test_fallback_exits_during_startup(self):
        writer = self._writer("h264", "High")
        self.primary.poll.return_value = 1
        self.retry.poll.return_value = 2
        self.retry.wait.side_effect = None
        self.retry.wait.return_value = 2
        ok, message = writer.Write(b"a", return_info=True)
        self.assertFalse(ok)
        self.assertIn("fallback failed", message)
        self.assertIn("code 2", message)
        self.assertFalse(writer.Write(b"b"))
        self.assertEqual(self.start.call_count, 2)

    def test_no_restart_after_buffer_is_released(self):
        writer = self._writer("h264", "High")
        for frame in (b"a", b"b", b"c", b"d"):
            self.assertTrue(writer.Write(frame))
        self.primary.stdin.write.side_effect = BrokenPipeError()
        self.assertFalse(writer.Write(b"e"))
        self.start.assert_called_once()


if __name__ == "__main__":
    unittest.main()
