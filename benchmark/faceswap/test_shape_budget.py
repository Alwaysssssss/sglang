# SPDX-License-Identifier: Apache-2.0
"""CPU checks against saved H3 packed-layout logs and per-layer arithmetic."""

import csv
import importlib.util
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

if __package__:
    from . import shape_budget
else:
    import shape_budget


class TestShapeBudget(unittest.TestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            shape_budget.main(argv)
        return list(csv.DictReader(io.StringIO(out.getvalue())))

    def test_frame_lengths_and_saved_layouts(self):
        rows = {
            int(r["frames"]): r for r in self.run_cli("--source-size", "1280", "720")
        }
        self.assertEqual(list(rows), list(range(22, 363, 17)))
        for f, n, q in (
            (22, 10248, 4106),
            (39, 16120, 7042),
            (56, 21991, 9978),
            (90, 33739, 15852),
            (362, 127711, 62838),
        ):
            self.assertEqual(int(rows[f]["packed_rows"]), n)
            self.assertEqual(int(rows[f]["last_q_rows"]), q)

    def test_canvas_and_source_use_distinct_geometry(self):
        self.assertEqual(shape_budget.fit_canvas(720, 1280), (576, 1024))
        self.assertEqual(shape_budget.fit_canvas(1200, 910), (1024, 768))
        self.assertEqual(shape_budget.fit_canvas(1, 1024), (32, 1024))
        args = ("--frames", "90", "--text-rows", "1531")
        source = self.run_cli(*args, "--source-size", "288", "512")[0]
        canvas = self.run_cli(*args, "--canvas", "288", "512")[0]
        self.assertEqual((source["height"], source["width"]), ("1024", "576"))
        self.assertEqual((canvas["height"], canvas["width"]), ("512", "288"))
        self.assertEqual(int(source["packed_rows"]), 33739 + 1531 - 1459)
        self.assertEqual(int(canvas["packed_rows"]), 1531 + 55 * 144 + 600)

    def test_square_long_video_cost(self):
        result = shape_budget.estimate(362, 1024, 1024, 1459)
        self.assertEqual(result["packed_rows"], 224031)
        self.assertEqual(result["last_q_rows"], 110774)
        self.assertAlmostEqual(result["attention_flops_pct"], 89.2577374)
        self.assertAlmostEqual(result["ideal_matmul_s"], 6391.6703939)
        self.assertAlmostEqual(result["unchunked_ffn_gib"], 24.6768765)

    def test_policy_uses_rows_not_frames(self):
        for frames, height, policy, tiled in (
            (22, 576, "staged", 0),
            (22, 1024, "stream", 0),
            (260, 576, "stream", 0),
            (277, 576, "stream_tiled", 49),
            (362, 1024, "stream_tiled", 50),
        ):
            data = shape_budget.estimate(frames, 1024, height, 1459)
            self.assertEqual(data["ffn_policy_before_memory_check"], policy)
            self.assertEqual(data["tiled_calls_per_step"], tiled)

    @unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the H3 image")
    def test_every_length_against_native_ref2av_packing(self):
        import torch
        from lightx2v.models.networks.minimax_h3.packing import (
            audio_latent_num_frames,
            video_latent_num_frames,
        )
        from lightx2v.models.networks.minimax_h3.packing_ref2av import (
            MiniMaxH3PreparedGuide,
            MiniMaxH3PreparedReference,
            build_ref2av_packed_sequence,
        )

        for w, h in ((1024, 576), (576, 1024), (1024, 768), (1024, 1024)):
            for frames in shape_budget.FRAMES:
                with self.subTest(width=w, height=h, frames=frames):
                    text = 1460 if frames < 56 else 1459
                    dims = {"latent_height": h // 16, "latent_width": w // 16}
                    layout = {
                        "num_latent_frames": video_latent_num_frames(frames),
                        "num_audio_latents": audio_latent_num_frames(frames),
                        **dims,
                    }
                    packed = build_ref2av_packed_sequence(
                        torch.zeros(text, dtype=torch.long),
                        [MiniMaxH3PreparedReference(kind="image", **dims)],
                        guides=[MiniMaxH3PreparedGuide(**layout)],
                        **layout,
                    )
                    data = shape_budget.estimate(frames, w, h, text)
                    self.assertEqual(packed.sequence_length, data["packed_rows"])
                    start = packed.audio_indices[packed.num_condition_audio_rows].item()
                    self.assertEqual(
                        packed.sequence_length - start, data["last_q_rows"]
                    )

    def test_invalid_requests(self):
        for args in (
            ("--frames", "22", "23"),
            ("--frames", "379"),
            ("--source-size", "0", "960"),
            ("--text-rows", "0"),
            ("--canvas", "511", "320"),
            ("--canvas", "1056", "1024"),
            ("--canvas", "512", "512", "--source-size", "720", "720"),
        ):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.run_cli(*args)
