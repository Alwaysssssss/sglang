# SPDX-License-Identifier: Apache-2.0
"""Check H3 stream dependencies and retry behavior without loading model weights."""

import importlib.util
import sys
import unittest
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class OverlapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires a CUDA device")

    def runner(self):
        from runtime.faceswap.runner import FaceSwapRunner

        runner = object.__new__(FaceSwapRunner)
        runner._guide_pool = runner._guide_stream = None
        self.addCleanup(runner.close)
        runner.execution = {"no_cache": True, "overlap_encoders": True}
        runner.reference = False
        runner.loaded_transformer_partition = "transformer_ref"
        runner.input_info = SimpleNamespace(
            task="ref2av", guide_audio="silence", guide_video_path="guide.mp4"
        )
        runner._resolve_request_geometry = Mock()
        runner._prepare_references = Mock(return_value=["image"])
        runner._prepare_guides = Mock(return_value=["clip"])
        runner._encode_guides = Mock(return_value=(["video"], ["silence"]))
        runner.maybe_empty_cache = Mock()
        return runner

    def test_encoder_streams_and_packed_order(self):
        import torch
        from lightx2v.utils.profiler import _is_profiler_no_sync_active

        runner = self.runner()
        barrier = Barrier(2, timeout=5)
        caller = torch.cuda.current_stream()
        tags = torch.tensor([1, 2, 1])
        finished = Event()

        def guide(guides):
            self.assertFalse(torch.is_grad_enabled())
            self.assertNotEqual(torch.cuda.current_stream(), caller)
            self.assertTrue(_is_profiler_no_sync_active())
            self.assertEqual(guides, ["clip"])
            barrier.wait()
            finished.set()
            return ["video"], ["silence"]

        def text(info, references):
            self.assertEqual(references, ["image"])
            self.assertEqual(torch.cuda.current_stream(), caller)
            self.assertTrue(_is_profiler_no_sync_active())
            barrier.wait()
            return {"text_token_tags": tags}

        def reference(references):
            self.assertTrue(finished.is_set())
            self.assertEqual(torch.cuda.current_stream(), caller)
            self.assertFalse(_is_profiler_no_sync_active())
            return ["still"], ["audio"]

        runner._encode_guides = guide
        runner.run_text_encoder = text
        runner._encode_references = reference
        for _ in range(2):
            finished.clear()
            result = runner._run_input_encoder_local_h3()
            self.assertIs(result["text_encoder_output"]["text_token_tags"], tags)
            self.assertEqual(runner.prepared_guides, ["clip"])
            self.assertEqual(runner.condition_video_latents, ["video", "still"])
            self.assertEqual(runner.condition_audio_latents, ["silence", "audio"])
            self.assertTrue(runner.encoder_stats["enabled"])
        self.assertEqual(runner._prepare_guides.call_count, 2)
        runner.close()
        self.assertIsNone(runner._guide_pool)
        self.assertIsNone(runner._guide_stream)

    def test_oom_retries_only_after_guide_finishes(self):
        import torch
        from runtime.faceswap.runner import MiniMaxH3Runner

        runner = self.runner()
        finished = Event()
        runner._encode_guides.side_effect = lambda guides: (finished.set(), [])
        runner.run_text_encoder = Mock(side_effect=torch.cuda.OutOfMemoryError)

        def retry():
            self.assertTrue(finished.is_set())
            self.assertIsNone(runner.prepared_references)
            self.assertIsNone(runner.prepared_guides)
            return "serial"

        with patch.object(
            MiniMaxH3Runner, "_run_input_encoder_local_h3", side_effect=retry
        ):
            self.assertEqual(runner._run_input_encoder_local_h3(), "serial")
        self.assertEqual(
            runner.encoder_stats, {"enabled": False, "fallback": "cuda_oom"}
        )
        self.assertIsNone(runner._guide_pool)
        runner.run_text_encoder = Mock(return_value={})
        runner._encode_guides.side_effect = ValueError("bad clip")
        with self.assertRaisesRegex(ValueError, "bad clip"):
            runner._run_input_encoder_local_h3()

    def test_cached_conditioner_skips_stream_and_preserves_guide_order(self):
        import torch
        from PIL import Image
        from runtime.faceswap.runner import MiniMaxH3Runner

        r = self.runner()
        r.execution.pop("no_cache")
        r.cached_key = r.conditions = None
        r.input_info.prompt = "portrait"
        ref = SimpleNamespace(kind="image", image=Image.new("RGB", (32, 32), "red"))
        r._prepare_references.return_value = [ref]
        r._encode_references = Mock(return_value=(["ref"], []))
        with patch.object(MiniMaxH3Runner, "run_text_encoder") as encode:
            encode.return_value = {"text_token_tags": torch.tensor([1, 2, 3])}
            r._run_input_encoder_local_h3()["text_encoder_output"][
                "text_token_tags"
            ].zero_()
            self.assertTrue(r.encoder_stats["enabled"])
            r._encode_guides.return_value = (["another-video"], ["silence"])
            with patch.object(r, "_encode_in_parallel", side_effect=AssertionError):
                output = r._run_input_encoder_local_h3()
            self.assertTrue(r.conditioner_hit)
            self.assertFalse(r.encoder_stats["enabled"])
            self.assertEqual(r.condition_video_latents, ["another-video", "ref"])
            self.assertEqual(
                output["text_encoder_output"]["text_token_tags"].tolist(), [1, 2, 3]
            )
            ref.image = Image.new("RGB", (32, 32), "blue")
            r._run_input_encoder_local_h3()
            self.assertFalse(r.conditioner_hit)
            self.assertTrue(r.encoder_stats["enabled"])
            self.assertEqual(encode.call_count, 2)

    def test_cached_oom_drops_partial_results_before_serial_retry(self):
        import torch
        from runtime.faceswap.runner import MiniMaxH3Runner

        r = self.runner()
        r.execution.pop("no_cache")
        r.cached_key = None
        r.conditions = SimpleNamespace(refined="stale")
        r.run_text_encoder = Mock(side_effect=torch.cuda.OutOfMemoryError)

        def encode(guides):
            r.guide_latent = ("partial", object())
            return [], []

        r._encode_guides.side_effect = encode
        with patch.object(
            MiniMaxH3Runner, "_run_input_encoder_local_h3", return_value="ok"
        ):
            self.assertEqual(r._run_input_encoder_local_h3(), "ok")
        self.assertIsNone(r.guide_latent)
        self.assertIsNone(r.conditions.refined)
        self.assertIsNone(r._guide_pool)
        self.assertEqual(r.encoder_stats["fallback"], "cuda_oom")

    def test_gpu_guide_checks_cache_before_transferring_rgb(self):
        import numpy as np
        import torch

        r = self.runner()
        del r._encode_guides
        r.execution = {"cache_guide": True, "gpu_guide": True}
        r.execution_stats = {"gpu_guide": True}
        r.request_num_frames = 22
        r.guide_latent = None
        r.silence = {22: torch.full((2, 32, 37), 7.0)}
        r.video_vae = SimpleNamespace(
            encode_condition=Mock(side_effect=lambda x, video: x.cpu())
        )
        r.audio_vae = SimpleNamespace(encode=Mock(side_effect=AssertionError))

        def call(value, hit):
            rgb = np.full((22, 16, 16, 3), value, dtype=np.uint8)
            g = SimpleNamespace(
                frames=rgb,
                frame_index=0,
                num_audio_latents=37,
                waveform=torch.zeros(2, 100),
            )
            video, audio = r._encode_guides([g])
            self.assertEqual(g.num_audio_latents, 37)
            self.assertIsNone(g.waveform)
            self.assertTrue(r.silence_hit)
            self.assertEqual(r.guide_vae_hit, hit)
            self.assertEqual(r.guide_rgb_transfer_bytes, None if hit else rgb.nbytes)
            self.assertTrue(torch.all(audio[0] == 7))
            self.assertTrue(torch.all(video[0] == value / 255))
            audio[0].zero_()
            video[0].zero_()

        call(32, False)
        call(32, True)
        call(45, False)
        self.assertEqual(r.video_vae.encode_condition.call_count, 2)
        with patch(
            "runtime.faceswap.guide._pixels", side_effect=torch.cuda.OutOfMemoryError
        ):
            r.guide_latent = None
            g = SimpleNamespace(
                frames=np.ones((22, 16, 16, 3), dtype=np.uint8),
                frame_index=0,
                num_audio_latents=37,
                waveform=torch.zeros(2, 100),
            )
            r._encode_guides([g])
            self.assertIsNone(r.guide_rgb_transfer_bytes)
            self.assertFalse(r.video_vae.encode_condition.call_args.args[0].is_cuda)

    def test_guide_rgb_all_values_metadata_and_fallback(self):
        import numpy as np
        import torch
        from runtime.faceswap.guide import exact_rgb_supported

        runner = self.runner()
        del runner._encode_guides
        runner.execution["gpu_guide"] = True
        device = torch.cuda.current_stream().device
        self.assertTrue(exact_rgb_supported(device))
        # Test a non-contiguous, reversed frame view and both video/audio trims.
        frames = np.arange(3 * 16 * 16 * 3, dtype=np.uint8).reshape(3, 16, 16, 3)[::-1]
        wave = torch.arange(2 * 16, dtype=torch.float32).reshape(2, 16)
        runner.video_vae = SimpleNamespace(
            encode_condition=Mock(side_effect=lambda x, video: x.cpu())
        )
        runner.audio_vae = SimpleNamespace(encode=Mock(side_effect=lambda x: x.cpu()))
        for supported in (False, True):
            runner.execution_stats = {"gpu_guide": supported}
            guide = SimpleNamespace(frames=frames, waveform=wave, num_audio_latents=9)
            video, audio = runner._encode_guides([guide])
            self.assertEqual(
                runner.guide_rgb_transfer_bytes, frames.nbytes if supported else None
            )
            pixels = runner.video_vae.encode_condition.call_args.args[0]
            self.assertEqual(pixels.is_cuda, supported)
            self.assertTrue(runner.video_vae.encode_condition.call_args.kwargs["video"])
            expected = (
                torch.from_numpy(frames.copy())
                .permute(3, 0, 1, 2)[None]
                .float()
                .div_(255.0)
            )
            self.assertEqual(video[0].stride(), expected.stride())
            self.assertTrue(
                torch.equal(video[0].view(torch.int32), expected.view(torch.int32))
            )
            self.assertTrue(torch.equal(audio[0], wave[:, :9]))
            self.assertTrue(audio[0].is_contiguous())
            self.assertEqual(
                (guide.num_latent_frames, guide.latent_height, guide.latent_width),
                (3, 16, 16),
            )
            self.assertEqual(guide.num_audio_latents, 9)
            self.assertIsNone(guide.frames)
            self.assertIsNone(guide.waveform)

    def test_split_fences_match_whole_block_across_reuse_and_failure(self):
        import torch
        from lightx2v.common.modules.weight_module import WeightModule
        from lightx2v.common.offload.event_manager import (
            EventSlotWeightAsyncStreamManager,
        )
        from runtime.faceswap.modulation import _infer_block
        from runtime.faceswap.placement import SplitPrefetch

        width = 128
        gen = torch.Generator().manual_seed(617)
        names = ("norm1", "attn", "norm2", "ff", "adaln")

        class Layer:
            def __init__(self, name, value):
                self.name = name
                self.value = value

            def load_state_dict(self, state, index, adapter):
                if self.name in ("attn", "ff"):
                    torch.cuda._sleep(150_000)
                self.value.copy_(state[self.name], non_blocking=True)

            def apply(self, x):
                return x * self.value

        blocks = []
        for _ in range(7):
            state = {}
            for name in names:
                shape = (3, 6 * width) if name == "adaln" else (width,)
                state[name] = (
                    (torch.randn(shape, generator=gen) * 0.2).bfloat16().pin_memory()
                )
            blocks.append(
                SimpleNamespace(
                    state_dict=lambda s=state: s, ff=Layer("ff", state["ff"].cuda())
                )
            )
        slots = [WeightModule(), WeightModule()]
        for slot in slots:
            for name in names:
                slot.add_module(
                    name, Layer(name, torch.empty_like(state[name], device="cuda"))
                )
        whole = EventSlotWeightAsyncStreamManager("block")
        whole.init_cuda_buffer(slots)
        pre = SimpleNamespace(adaln_indices=torch.arange(19, device="cuda") % 3)
        x = torch.randn(19, width, generator=gen).bfloat16().cuda()
        tr = SimpleNamespace(
            hidden_size=width,
            _faceswap_norm=False,
            _compute_adaln_table=lambda weights, pre: weights.adaln.value.clone(),
            _attention=lambda layer, x, pre: layer.apply(x),
            _ff=lambda layer, x: layer.apply(x),
        )

        def run(idx, weights, hidden):
            return _infer_block(tr, weights, hidden, pre)

        expected = whole.run_blocks(blocks, (), x, run).cpu().view(torch.int16)
        for gpu_ffn in (False, True):
            manager = SplitPrefetch(whole, gpu_ffn=gpu_ffn)
            tr._faceswap_prefetch = manager
            with self.assertRaisesRegex(RuntimeError, "wait_ready"):
                manager.run_blocks(blocks, (), x, lambda i, w, h: h)
            for _ in range(3):
                actual = manager.run_blocks(blocks, (), x, run)
                self.assertTrue(torch.equal(actual.cpu().view(torch.int16), expected))

    def test_modulation_fallback_uses_whole_block_fence(self):
        from runtime.faceswap import offload

        options = {
            "no_cache": True,
            "exact_modulation": True,
            "event_offload": True,
            "split_prefetch": True,
        }
        with (
            patch.object(offload, "_event_manager", return_value=42),
            patch.object(offload, "_install_optional", return_value=False),
            self.assertLogs(offload.logger, "WARNING"),
        ):
            stats = offload.configure_execution(SimpleNamespace(), options)
        self.assertFalse(stats["split_prefetch"])
