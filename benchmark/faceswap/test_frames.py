# SPDX-License-Identifier: Apache-2.0
"""The FaceSwap frame contract does not need a model or a video decoder."""

import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.frames import (
    BUCKETS,
    DEFAULT_FRAME_STRATEGY,
    FRAME_STRATEGIES,
    frame_buckets,
    reflect_frames,
    source_length,
    validate_frames,
)


class FrameTest(unittest.TestCase):
    def test_buckets(self):
        for n, expected in (
            (1, [22]),
            (21, [22]),
            (22, [22]),
            (23, [39]),
            (100, [107]),
            (362, [362]),
            (363, [362, 22]),
            (400, [362, 39]),
            (724, [362, 362]),
            (1000, [362, 362, 277]),
        ):
            with self.subTest(n=n):
                for strategy in ("pad_reflect", "chunk_pad_reflect"):
                    if n > 362 and strategy == "pad_reflect":
                        continue
                    self.assertEqual(source_length(n, "auto", strategy), n)
                    self.assertEqual(source_length(n + 5, n, strategy), n)
                self.assertEqual(frame_buckets(n), expected)
        for n in range(1, 1500):
            buckets = frame_buckets(n)
            self.assertTrue(all(size == 362 for size in buckets[:-1]))
            self.assertIn(buckets[-1], BUCKETS)
            self.assertGreaterEqual(sum(buckets), n)
            self.assertLess(sum(buckets) - n, 22 if buckets[-1] == 22 else 17)

    def test_chunking_requires_opt_in(self):
        self.assertEqual(DEFAULT_FRAME_STRATEGY, "pad_reflect")
        for n in (363, 379, 400, 724, 1000):
            with self.subTest(n=n):
                with self.assertRaisesRegex(ValueError, "362.*chunk_pad_reflect"):
                    validate_frames(n, DEFAULT_FRAME_STRATEGY)
                with self.assertRaisesRegex(ValueError, "362.*chunk_pad_reflect"):
                    source_length(n, "auto", DEFAULT_FRAME_STRATEGY)
                self.assertEqual(source_length(n, 362, DEFAULT_FRAME_STRATEGY), 362)

    def test_truncate(self):
        for bucket in BUCKETS:
            self.assertEqual(source_length(bucket, "auto", "truncate"), bucket)
            self.assertEqual(source_length(bucket + 16, "auto", "truncate"), bucket)
            self.assertEqual(source_length(1000, bucket, "truncate"), bucket)
        for n in (1, 21, 379, 400):
            with self.assertRaises(ValueError):
                source_length(n, "auto", "truncate")
        for n in (1, 23, 100, 363, 379):
            with self.assertRaises(ValueError):
                validate_frames(n, "truncate")

    def test_invalid_inputs(self):
        for strategy in FRAME_STRATEGIES:
            for n in (False, True, -1, 0, 22.0, "22", None):
                with self.assertRaises(ValueError):
                    validate_frames(n, strategy)
            with self.assertRaises(ValueError):
                source_length(38, 39, strategy)
            with self.assertRaises(ValueError):
                source_length(0, "auto", strategy)
        with self.assertRaises(ValueError):
            validate_frames("auto", "chunk")

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
    def test_reflect(self):
        import numpy as np

        frames = np.arange(100)[:, None, None, None]
        self.assertIs(reflect_frames(frames, 100), frames)
        padded = reflect_frames(frames, 107)
        np.testing.assert_array_equal(padded[:100], frames)
        self.assertEqual(padded[100:].ravel().tolist(), [98, 97, 96, 95, 94, 93, 92])
        short = reflect_frames(frames[:3], 22)
        self.assertEqual(short.ravel().tolist(), [0, 1, 2, 1] * 5 + [0, 1])
        tail = reflect_frames(frames[-1:], 22)
        self.assertEqual(tail.ravel().tolist(), [99] * 22)
