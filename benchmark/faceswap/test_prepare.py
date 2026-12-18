# SPDX-License-Identifier: Apache-2.0
"""Run the image's actual video preparation with deterministic face descriptions."""

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.pipeline import Request
from runtime.faceswap.prepare import VideoPreparationCache, prepare_parallel


@unittest.skipUnless(
    importlib.util.find_spec("batch_headswap_prepare"), "requires the L40S image"
)
class VideoPreparationTest(unittest.TestCase):
    def setUp(self):
        from PIL import Image

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.root / "source.mp4"
        self._make_video(39)
        for color in ("blue", "red"):
            Image.new("RGB", (48, 32), color).save(self.root / f"{color}.png")
        self.cache = VideoPreparationCache()

    def _make_video(self, frames):
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=96x64:rate=25",
                "-frames:v",
                str(frames),
                str(self.video),
            ],
            check=True,
        )

    @staticmethod
    def _describe(image, seed):
        return f"顔 {seed} {image.getpixel((image.width // 2, image.height // 2))}"

    def _prepare(
        self,
        name,
        head="blue",
        frames="auto",
        seed=42,
        box=(96, 96),
        describe=None,
        reference=False,
        parallel=False,
        cached_parallel=False,
        strategy="pad_reflect",
    ):
        req = Request(self.video, self.root / f"{head}.png", seed, frames, strategy)
        pair = {
            "pair_id": name,
            "type": "cross",
            "head_ref_image": str(req.head),
            "video": str(req.video),
        }
        args = Namespace(
            out_dir=str(self.root),
            head_field="head_ref_image",
            box=box,
            num_frames="auto",
            seed=seed,
        )
        (self.root / name).mkdir(exist_ok=True)
        if reference:
            import batch_headswap_prepare as prep

            pair["num_frames"] = req.frame_count()
            return prep.prepare_pair(pair, args, describe or self._describe)
        if parallel:
            return prepare_parallel(req, pair, args, describe or self._describe)
        return self.cache.prepare(
            req, pair, args, describe or self._describe, parallel=cached_parallel
        )

    @staticmethod
    def _files(folder):
        return {
            p.relative_to(folder): p.read_bytes()
            for p in folder.rglob("*")
            if p.is_file()
        }

    def test_parallel_matches_original_without_reuse(self):
        for name, frames, box in (
            ("full", "auto", (96, 96)),
            ("trim", 22, (96, 96)),
            ("crop", 22, (64, 64)),
        ):
            with self.subTest(name=name):
                folder = self.root / name
                expected = self._prepare(name, frames=frames, box=box, reference=True)
                files = self._files(folder)
                shutil.rmtree(folder)
                with patch(
                    "runtime.faceswap.prepare._digest", side_effect=AssertionError
                ):
                    row = self._prepare(name, frames=frames, box=box, parallel=True)
                self.assertEqual(row, expected)
                self.assertEqual(self._files(folder), files)

    def test_cached_padding_keeps_the_real_input_and_isolates_truncate(self):
        import batch_headswap_prepare as prep

        self._make_video(36)
        for name, hit in (("first", False), ("reused", True)):
            row = self._prepare(name, cached_parallel=True)
            self.assertEqual(self.cache.hit, hit)
            self.assertEqual(row["num_frames"], 36)
            self.assertEqual(row["source"]["frames"], [0, 36])
            self.assertEqual(prep.probe_frames(row["input_video_path"])[0], 36)
            self.assertEqual(prep.probe_frames(row["guide_video_path"])[0], 39)
            self.assertEqual(
                row["chunks"][0]["guide_video_path"], row["guide_video_path"]
            )
        row = self._prepare("legacy", strategy="truncate")
        self.assertFalse(self.cache.hit)
        self.assertEqual(row["num_frames"], 22)
        self.assertNotIn("chunks", row)
        self.assertEqual(prep.probe_frames(row["guide_video_path"])[0], 22)

    def test_long_video_requires_explicit_chunking(self):
        self._make_video(363)
        request = Request(self.video, self.root / "blue.png", 42, "auto")
        with self.assertRaisesRegex(ValueError, "362.*chunk_pad_reflect"):
            request.check_frame_limit()
        with patch("runtime.faceswap.prepare._prepare_long_video") as prepare_long:
            for parallel in (False, True):
                with self.assertRaisesRegex(ValueError, "362.*chunk_pad_reflect"):
                    self._prepare(f"rejected_{parallel}", parallel=parallel)
            prepare_long.assert_not_called()
        prefix = self._prepare("prefix", frames=362)
        self.assertEqual(prefix["num_frames"], 362)
        self.assertNotIn("chunks", prefix)

    def test_frame_order_and_duration_through_pipeline(self):
        """Give every frame a brightness marker. Use each guide as the model output."""
        import batch_headswap_prepare as prep
        import numpy as np
        from runtime.faceswap.media import encode_frames
        from runtime.faceswap.pipeline import FaceSwapEngine

        engine = object.__new__(FaceSwapEngine)
        engine.output_root = engine.model = engine.qwen = self.root
        engine.reference = engine._face_hit = False
        engine.launch = None
        engine.execution = {}
        engine.config = {}
        engine._describe = self._describe
        calls = []

        def run_request(inputs):
            calls.append(inputs["num_frames"])
            self.assertEqual(engine.runner.request_denoising, ("faster", None))
            engine.runner.denoise_stats = {
                "profile": "faster",
                "scheduler_steps": 29,
                "model_evaluations": 7 if inputs["num_frames"] <= 39 else 9,
            }
            engine.runner.callback(100, 100)
            shutil.copyfile(inputs["guide_video_path"], inputs["save_result_path"])

        engine.runner = Namespace(
            conditioner_hit=False,
            prepare_request=lambda x: x,
            set_progress_callback=lambda fn: setattr(engine.runner, "callback", fn),
            run_request=run_request,
            close=lambda: None,
        )
        markers = np.arange(750) * 47 % 210 + 16
        pixels = np.broadcast_to(
            markers[:, None, None, None], (len(markers), 64, 96, 3)
        )
        encode_frames(pixels.astype(np.uint8), self.video, "30000/1001")
        for n, buckets in (
            (1, [22]),
            (100, [107]),
            (363, [362, 22]),
            (400, [362, 39]),
            (724, [362, 362]),
            (750, [362, 362, 39]),
        ):
            with (
                self.subTest(frames=n),
                patch.object(prep, "fit_canvas", return_value=(64, 32)),
                patch("torch.cuda.reset_peak_memory_stats"),
                patch("torch.cuda.synchronize"),
                patch("torch.cuda.max_memory_allocated", return_value=0),
            ):
                calls.clear()
                engine.video_cache = self.cache if n in (100, 400, 750) else None
                request = Request(
                    self.video,
                    self.root / "blue.png",
                    42,
                    "auto" if n == len(markers) else n,
                    "chunk_pad_reflect" if n > 362 else "pad_reflect",
                    denoise_profile="faster",
                )
                progress = []
                metrics = engine.run(request, f"clip_{n}", progress.append)
                self.assertIsNone(engine.runner.request_denoising)
                self.assertEqual(metrics["execution"]["denoise_profile"], "faster")
                self.assertEqual(calls, buckets)
                self.assertEqual(metrics["frame_strategy"], request.frame_strategy)
                self.assertEqual(metrics["frame_buckets"], buckets)
                self.assertEqual(metrics["num_frames"], n)
                self.assertEqual(
                    metrics["denoise"]["scheduler_steps"], 29 * len(buckets)
                )
                if n == 363:
                    self.assertEqual(metrics["denoise"]["model_evaluations"], 16)
                    self.assertEqual(
                        [
                            m["denoise"]["model_evaluations"]
                            for m in metrics["chunk_metrics"]
                        ],
                        [9, 7],
                    )
                self.assertEqual(progress, sorted(progress))
                self.assertEqual(progress[-1], 95)
                folder = self.root / f"clip_{n}"
                info = json.loads((folder / "meta.json").read_text())["headswap"]
                self.assertEqual(info["num_frames"], n)
                self.assertEqual(sum(c["valid_frames"] for c in info["chunks"]), n)
                for name in ("input.mp4", "result.mp4"):
                    path = str(folder / name)
                    self.assertEqual(prep.probe_frames(path), (n, "30000/1001", 64, 32))
                    decoded, _ = prep.decode_first_frames(path, n)
                    np.testing.assert_allclose(decoded[:, 0, 0, 0], markers[:n], atol=6)
                chunk = info["chunks"][-1]
                valid = chunk["valid_frames"]
                guide, _ = prep.decode_first_frames(
                    chunk["guide_video_path"], buckets[-1]
                )
                expected = np.pad(
                    markers[n - valid : n], (0, buckets[-1] - valid), mode="reflect"
                )
                np.testing.assert_allclose(guide[:, 0, 0, 0], expected, atol=6)

    def test_parallel_waits_for_writers_before_publishing(self):
        from threading import Barrier

        both = Barrier(2, timeout=5)

        def describe(image, seed):
            both.wait()
            return "unused"

        def fail(*args, **kwargs):
            both.wait()
            raise RuntimeError("writer error")

        with (
            patch("runtime.faceswap.prepare._write_video", side_effect=fail),
            self.assertRaisesRegex(RuntimeError, "writer error"),
        ):
            self._prepare("failed", parallel=True, describe=describe)
        for name in ("pair.json", "inputs/inputs.json"):
            self.assertFalse((self.root / "failed" / name).exists())

    def test_parallel_preserves_video_cache_and_publication_order(self):
        from threading import Barrier, current_thread

        from runtime.faceswap import prepare

        both = Barrier(2, timeout=5)
        worker = current_thread()
        write = prepare._write_video

        def writer(*args, **kwargs):
            both.wait()
            return write(*args, **kwargs)

        def describe(image, seed):
            self.assertIs(current_thread(), worker)
            both.wait()
            return self._describe(image, seed)

        with patch.object(prepare, "_write_video", side_effect=writer):
            self._prepare("new", box=(64, 64), cached_parallel=True, describe=describe)
        self.assertFalse(self.cache.hit)
        with patch.object(prepare, "_write_video", side_effect=AssertionError):
            actual = self._prepare("warm", box=(64, 64), cached_parallel=True)
        self.assertTrue(self.cache.hit)
        self.assertTrue(self.cache.head_hit)
        folder = self.root / "warm"
        files = self._files(folder)
        shutil.rmtree(folder)
        expected = self._prepare("warm", box=(64, 64), reference=True)
        self.assertEqual(actual, expected)
        self.assertEqual(files, self._files(folder))

        def change(image, seed):
            self.video.touch()
            return self._describe(image, seed)

        with self.assertRaisesRegex(RuntimeError, "Source video changed"):
            self._prepare("changed", cached_parallel=True, describe=change)
        self.assertFalse((self.root / "changed" / "pair.json").exists())
        self._prepare("again", cached_parallel=True)
        self.assertFalse(self.cache.hit)

    def test_parallel_post_matches_release_artifacts(self):
        import batch_headswap_post as post
        from runtime.faceswap.pipeline import FaceSwapEngine, SwapJob

        row = self._prepare("output", cached_parallel=True)
        out = self.root / "output"
        raw = out / "headswap_24fps.mp4"
        shutil.copyfile(out / "guide.mp4", raw)
        (out / "manifest.jsonl").write_text(json.dumps(row) + "\n")
        (out / "config.json").write_text("{}")
        engine = object.__new__(FaceSwapEngine)
        engine.tools = Path(post.__file__).parent
        engine._post(out, out / "config.json", 42)
        outputs = [out / name for name in ("meta.json", "preview.jpg", "result.mp4")]
        expected = [path.read_bytes() for path in outputs]
        for path in outputs:
            path.unlink()
        engine.execution = {"parallel_post": True}
        request = Request(self.video, self.root / "blue.png", 42, "auto")
        job = SwapJob(out, request, row, 0, {"load_models_s": 0})
        with patch("torch.cuda.max_memory_allocated", return_value=0):
            metrics = engine.post(job)
        self.assertIn("retime_s", metrics["post_breakdown"])
        self.assertEqual([path.read_bytes() for path in outputs], expected)
        for path in outputs:
            path.unlink()
        row["num_frames"] += 1
        with self.assertRaisesRegex(RuntimeError, "frame counts"):
            engine.post(job)
        self.assertFalse(any(path.exists() for path in outputs))

    def test_precomputed_head_matches_original_on_new_videos(self):
        # A copied head under a new path has the same content. A new seed still
        # reaches the describer. Compare all files at identical absolute paths.
        source = self.root / "blue.png"
        self.cache.precompute_head(source, 96, 64)
        shutil.copyfile(source, self.root / "copy.png")
        for name, frames, box, hit in (
            ("full", "auto", (96, 96), True),
            ("trim", 22, (96, 96), True),
            ("crop", 22, (64, 64), False),
        ):
            with self.subTest(name=name):
                args = {"head": "copy", "seed": 8, "frames": frames, "box": box}
                row = self._prepare(name, **args)
                self.assertFalse(self.cache.hit)
                self.assertEqual(self.cache.head_hit, hit)
                folder = self.root / name
                files = self._files(folder)
                shutil.rmtree(folder)
                self.assertEqual(row, self._prepare(name, **args, reference=True))
                self.assertEqual(files, self._files(folder))

    def test_cache_budget_and_changed_preload(self):
        head = self.root / "blue.png"
        self.cache.precompute_head(head, 96, 64)
        shutil.copyfile(self.root / "red.png", head)
        self._prepare("new")
        self.assertFalse(self.cache.head_hit)
        # Each entry fits separately but the combination would exceed the budget.
        folder = self.root / "new"
        limit = sum((folder / n).stat().st_size for n in ("input.mp4", "guide.mp4"))
        self.cache = VideoPreparationCache(max_bytes=limit)
        self.cache.precompute_head(head, 96, 64)
        self._prepare("initial")
        self.assertTrue(self.cache.head_hit)
        self._prepare("next")
        self.assertTrue(self.cache.hit)
        self.assertFalse(self.cache.head_hit)

    def test_zero_budget_retains_neither_entry(self):
        self.cache = VideoPreparationCache(max_bytes=0)
        self.cache.precompute_head(self.root / "blue.png", 96, 64)
        for name in ("initial", "again"):
            self._prepare(name)
            self.assertFalse(self.cache.head_hit)
            self.assertFalse(self.cache.hit)

    def test_reuse_with_new_head_seed_and_fresh_files(self):
        row = self._prepare("one")
        self.assertFalse(self.cache.hit)
        row["source"]["width"] = -1
        # Old jobs can be edited or deleted without invalidating the worker's bytes.
        (self.root / "one" / "guide.mp4").write_bytes(b"invalid")
        (self.root / "one" / "input.mp4").unlink()
        with patch.object(
            Request, "frame_count", side_effect=AssertionError("reprobe")
        ):
            warm = self._prepare("two", head="red", seed=7)
        self.assertTrue(self.cache.hit)
        self.assertNotEqual(row["face_details"], warm["face_details"])
        folder = self.root / "two"
        actual = self._files(folder)
        shutil.rmtree(folder)
        expected = self._prepare("two", head="red", seed=7, reference=True)
        self.assertEqual(expected, warm)
        self.assertEqual(actual, self._files(folder))
        self.assertEqual(
            json.loads((folder / "inputs" / "inputs.json").read_text()), warm
        )

    def test_same_head_with_new_seed_and_image_replacement(self):
        from PIL import Image

        one = self._prepare("one")
        for name in ("head.png", "inputs/head_ref_padded.png"):
            (self.root / "one" / name).write_bytes(b"edited")
        with patch.object(Image.Image, "save", side_effect=AssertionError("re-encode")):
            warm = self._prepare("warm", seed=17)
        self.assertTrue(self.cache.head_hit)
        self.assertNotEqual(one["face_details"], warm["face_details"])
        Image.new("RGB", (48, 32), "green").save(self.root / "blue.png")
        replaced = self._prepare("three", seed=17)
        self.assertTrue(self.cache.hit)
        self.assertFalse(self.cache.head_hit)
        self.assertNotEqual(warm["face_details"], replaced["face_details"])

        def change(image, seed):
            (self.root / "blue.png").touch()
            return self._describe(image, seed)

        with self.assertRaisesRegex(RuntimeError, "Reference image changed"):
            self._prepare("changed", describe=change)
        self.assertFalse(self.cache.head_hit)

    def test_changed_head_size_with_fixed_description(self):
        from PIL import Image

        def describe(image, seed):
            return "fixed"

        self._prepare("initial", describe=describe)
        Image.new("RGB", (32, 48), "blue").save(self.root / "blue.png")
        self._prepare("portrait", describe=describe)
        self.assertTrue(self.cache.hit)
        self.assertFalse(self.cache.head_hit)
        first = self.root / "initial/inputs"
        second = self.root / "portrait/inputs"
        self.assertEqual(
            (first / "prompt.txt").read_bytes(), (second / "prompt.txt").read_bytes()
        )
        self.assertNotEqual(
            (first / "head_ref_padded.png").read_bytes(),
            (second / "head_ref_padded.png").read_bytes(),
        )

    def test_rotated_source_matches_display_canvas(self):
        import batch_headswap_prepare as prep

        self._prepare("initial")
        rotated = self.root / "rotated.mp4"
        # FFmpeg 4 writes rotation via output metadata. Newer versions use an input option.
        display_rotation = b"-display_rotation" in subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-h", "full"]
        )
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                *(["-display_rotation:v:0", "90"] if display_rotation else []),
                "-i",
                str(self.video),
                *([] if display_rotation else ["-metadata:s:v:0", "rotate=90"]),
                "-c",
                "copy",
                str(rotated),
            ],
            check=True,
        )
        rotated.replace(self.video)
        row = self._prepare("rotated")
        self.assertFalse(self.cache.hit)
        self.assertFalse(self.cache.head_hit)
        self.assertFalse(row["gt_passthrough"])
        self.assertEqual(row["size"], [96, 64])
        for key in ("guide_video_path", "input_video_path"):
            self.assertEqual(prep.probe_frames(row[key])[2:], (64, 96))

    def test_source_content_frame_limit_and_canvas(self):
        self._prepare("one")
        self._prepare("explicit", frames=39)
        self.assertFalse(self.cache.hit)
        self._prepare("resize", box=(64, 64))
        self.assertFalse(self.cache.hit)
        self._prepare("same", box=(64, 64))
        self.assertTrue(self.cache.hit)
        self._make_video(22)
        self._prepare("other", box=(64, 64))
        self.assertFalse(self.cache.hit)

    def test_changed_during_miss_or_hit(self):
        def touch(image, seed):
            self.video.touch()
            return self._describe(image, seed)

        with self.assertRaisesRegex(RuntimeError, "Source video changed"):
            self._prepare("changing", describe=touch)
        self._prepare("stable")
        self.assertFalse(self.cache.hit)
        with self.assertRaisesRegex(RuntimeError, "Source video changed"):
            self._prepare("again", describe=touch)
        self.assertFalse(self.cache.hit)

    def test_cache_does_not_follow_stale_output_symlink(self):
        self._prepare("one")
        other = self.root / "outside"
        other.write_bytes(b"untouched")
        folder = self.root / "two"
        folder.mkdir()
        (folder / "input.mp4").symlink_to(other)
        with self.assertRaises(FileExistsError):
            self._prepare("two")
        self.assertEqual(other.read_bytes(), b"untouched")
