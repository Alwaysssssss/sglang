# SPDX-License-Identifier: Apache-2.0
"""Exercise model worker isolation and interruption without loading checkpoints."""

import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.image_worker import ENGINE_PYTHON, ImageEngine, model_env
from runtime.faceswap.pipeline import Request


class TestImageWorker(unittest.TestCase):
    def test_model_environment(self):
        with patch.dict(
            os.environ,
            {
                ENGINE_PYTHON: "/opt/conda/bin/python",
                "PYTHONPATH": "/sglang/controller/lib",
                "RANK": "0",
                "MASTER_ADDR": "localhost",
                "CUDA_VISIBLE_DEVICES": "0",
            },
        ):
            clean = model_env()
            self.assertEqual(clean["CUDA_VISIBLE_DEVICES"], "0")
            self.assertNotIn("/sglang/controller/lib", clean["PYTHONPATH"].split(":"))
            for key in (ENGINE_PYTHON, "RANK", "MASTER_ADDR"):
                self.assertNotIn(key, clean)
                self.assertIn(key, os.environ)

    def _engine(self, messages):
        engine = object.__new__(ImageEngine)
        engine.stream = io.BufferedRWPair(io.BytesIO(messages), io.BytesIO())
        engine.process = Mock()
        self.addCleanup(engine.close)
        return engine

    def test_progress_and_reuse(self):
        engine = self._engine(
            b'{"progress":10}\n{"progress":95}\n{"result":null}\n{"result":{"total_s":2}}\n'
        )
        progress = []
        engine._call("infer", report=progress.append)
        self.assertEqual(progress, [10, 95])
        self.assertEqual(engine._call("post"), {"total_s": 2})

    def test_prepare_forwards_frame_strategy(self):
        engine = self._engine(b"")
        engine.process.poll.return_value = None
        engine.data_root = engine.output_root = Path("/data")
        req = Request(Path("/data/v.mp4"), Path("/data/h.png"), 42, "auto", "truncate")
        with patch.object(engine, "_call") as send:
            engine.prepare(req, "example")
        self.assertEqual(send.call_args.kwargs["inputs"]["frame_strategy"], "truncate")

    def test_interruption_discards_old_responses(self):
        def cancel(_):
            raise InterruptedError

        engine = self._engine(b'{"progress":10}\n{"result":null}\n')
        process = engine.process
        with self.assertRaises(InterruptedError):
            engine._call("infer", report=cancel)
        self.assertIsNone(engine.process)
        self.assertTrue(engine.stream.closed)
        process.wait.assert_called_once()

    def test_worker_error_and_eof(self):
        for response, reason in [
            (b'{"error":"bad video"}\n', "bad video"),
            (b"", "exited"),
        ]:
            with self.subTest(response=response):
                engine = self._engine(response)
                with self.assertRaisesRegex(RuntimeError, reason):
                    engine._call("prepare")
                self.assertIsNone(engine.process)
                self.assertTrue(engine.stream.closed)
