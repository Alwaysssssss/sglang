# SPDX-License-Identifier: Apache-2.0
"""Worker-local Qwen and validated H3 stream reuse."""

import importlib.util
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.denoising import Denoising
from runtime.faceswap.describer import DescriberReplica
from runtime.faceswap.pipeline import Request, SwapJob
from runtime.faceswap.result_cache import ResultCache, media_versions


class ResultCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cache = ResultCache(2)
        self.plan = Denoising("exact", None)
        prep = SimpleNamespace(FPS=24, probe_frames=lambda path: (22, "24/1", 96, 64))
        self.enterContext(patch.dict(sys.modules, batch_headswap_prepare=prep))

    def job(self, name, seed=42):
        folder = self.root / name
        folder.mkdir()
        request = Request(
            folder / "video.mp4",
            folder / "head.png",
            seed,
            22,
            staged_dir=name,
        )
        request.video.write_bytes(b"video")
        request.head.write_bytes(b"head")
        row = {
            "size": [64, 96],
            "num_frames": 22,
            "fps": "25",
            "save_result_path": str(folder / "headswap_24fps.mp4"),
        }
        for field in ("prompt_path", "image_path", "guide_video_path"):
            path = folder / field
            path.write_text(field)
            row[field] = str(path)
        return SwapJob(folder, request, row, 0.0, {}, media_versions(request))

    def snapshot(self, job):
        return self.cache.snapshot(job, self.plan, {}, {})

    def publish(self, job, value=b"encoded"):
        snapshot = self.snapshot(job)
        Path(job.row["save_result_path"]).write_bytes(value)
        return self.cache.publish(snapshot, job.row["size"])

    def test_inputs_config_seed_and_delivery_are_keyed(self):
        self.assertTrue(self.publish(self.job("first")))
        other = self.job("other")
        key = self.snapshot(other).key
        self.assertFalse(ResultCache(2).restore(self.snapshot(other)))
        for changes in [
            {"seed": 43},
            {"num_frames": "auto"},
            {"source_format": True},
            {"preserve_audio": True},
            {"frame_strategy": "truncate"},
            {"staged_dir": None},
        ]:
            changed = replace(other, request=replace(other.request, **changes))
            self.assertNotEqual(self.snapshot(changed).key, key)
        for config, options, plan in [
            ({"lora": "other"}, {}, self.plan),
            ({}, {"different": True}, self.plan),
            ({}, {}, Denoising("faster", 9)),
        ]:
            changed = self.cache.snapshot(other, plan, config, options)
            self.assertNotEqual(changed.key, key)
        for path in [
            other.request.video,
            other.request.head,
            Path(other.row["prompt_path"]),
            Path(other.row["image_path"]),
            Path(other.row["guide_video_path"]),
        ]:
            data = path.read_bytes()
            snapshot = self.snapshot(other)
            path.write_bytes(data + b"changed")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                self.cache.restore(snapshot)
            other.input_versions = media_versions(other.request)
            self.assertNotEqual(self.snapshot(other).key, key)
            path.write_bytes(data)
            other.input_versions = media_versions(other.request)
        self.assertTrue(self.cache.restore(self.snapshot(other)))
        with self.assertRaises(FileExistsError):
            self.cache.restore(self.snapshot(other))

    def test_lru_budget_and_reject_bad_geometry(self):
        for bad in (-1, 0, 33, True):
            with self.assertRaises(ValueError):
                ResultCache(bad)
        self.cache = ResultCache(2, max_bytes=32)
        self.assertTrue(self.publish(self.job("a", 1)))
        self.assertTrue(self.publish(self.job("b", 2)))
        self.assertTrue(self.cache.restore(self.snapshot(self.job("aa", 1))))
        self.assertTrue(self.publish(self.job("c", 3)))
        self.assertFalse(self.cache.restore(self.snapshot(self.job("bb", 2))))
        self.assertTrue(self.publish(self.job("large", 4), b"x" * 28))
        self.assertEqual(self.cache.retained_bytes, 28)
        self.assertFalse(self.publish(self.job("overflow", 5), b"x" * 33))
        job = self.job("wrong", 6)
        job.row["size"] = [64, 64]
        with self.assertLogs("runtime.faceswap.result_cache", level="WARNING"):
            self.assertFalse(self.publish(job))
        self.assertEqual(self.cache.retained_bytes, 28)

    def test_long_chunks_require_all_outputs_and_guides(self):
        def make(name):
            job = self.job(name)
            job.row["num_frames"] = 363
            job.row["chunks"] = []
            for i, n in enumerate((362, 22)):
                folder = job.out / "chunks" / f"{i:05d}"
                folder.mkdir(parents=True)
                guide = folder / "guide.mp4"
                guide.write_text(str(i))
                job.row["chunks"].append(
                    {
                        "num_frames": n,
                        "guide_video_path": str(guide),
                        "save_result_path": str(folder / "headswap_24fps.mp4"),
                    }
                )
            return job

        first, second = make("first"), make("second")
        snapshot = self.snapshot(first)
        with patch.object(
            sys.modules["batch_headswap_prepare"],
            "probe_frames",
            side_effect=lambda path: (22 if "00001" in path else 362, "24/1", 96, 64),
        ):
            for path, n in snapshot.outputs:
                path.write_text(str(n))
            self.assertTrue(self.cache.publish(snapshot, first.row["size"]))
        self.assertTrue(self.cache.restore(self.snapshot(second)))
        for path, n in self.snapshot(second).outputs:
            self.assertEqual(path.read_text(), str(n))
        last = Path(second.row["chunks"][-1]["guide_video_path"])
        last.write_text("another")
        self.assertFalse(self.cache.restore(self.snapshot(second)))


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class ReplicaTest(unittest.TestCase):
    def setUp(self):
        self.replica = DescriberReplica()
        self.clone = self.enterContext(patch("runtime.faceswap.describer._cuda_copy"))
        self.cuda = self.enterContext(patch("torch.cuda"))
        self.cuda.mem_get_info.return_value = (25 << 30, 48 << 30)
        self.clone.return_value.return_value = "description"

    def test_release_for_long_clip_or_low_budget_even_on_hits(self):
        host = Mock()
        for index in range(2):
            self.replica.select(22)
            self.assertEqual(self.replica.generate(host, "image", 42), "description")
            self.assertEqual(self.replica.stats["reused"], bool(index))
        self.clone.assert_called_once_with(host)
        self.replica.select(362)
        self.assertIsNone(self.replica.device_copy)
        self.cuda.mem_get_info.return_value = (1 << 30, 48 << 30)
        self.replica.select(22)
        self.replica.generate(host, "image", 42)
        self.assertIsNone(self.replica.device_copy)
        self.assertFalse(self.replica.stats["resident"])
        host.model.to.assert_not_called()

    def test_one_last_generation_before_long_clip_releases_weights(self):
        host = Mock()
        self.replica.select(22, generating=True)
        self.replica.generate(host, "first", 42)
        self.replica.select(362, generating=True)
        self.replica.generate(host, "second", 43)
        self.clone.assert_called_once_with(host)
        self.assertEqual(self.replica.stats, {"resident": False, "reused": True})
        self.assertIsNone(self.replica.device_copy)

    def test_unsupported_model_uses_legacy_path(self):
        import torch

        with patch.object(self.cuda, "OutOfMemoryError", torch.OutOfMemoryError):
            self.clone.side_effect = TypeError("unsupported model")
            with self.assertLogs("runtime.faceswap.describer", level="WARNING"):
                self.assertIsNone(self.replica.generate(None, "image", 42))
            self.assertIsNone(self.replica.generate(None, "image", 42))
            self.assertTrue(self.replica.disabled)
            self.assertEqual(self.clone.call_count, 1)


if __name__ == "__main__":
    unittest.main()
