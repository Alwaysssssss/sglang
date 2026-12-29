# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for SGLang video erasure, without credentials or model weights."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from sglang.multimodal_gen.configs.pipeline_configs.erase import ErasePipelineConfig
from sglang.multimodal_gen.configs.sample.erase import EraseSamplingParams
from sglang.multimodal_gen.runtime.entrypoints.http_server import create_app
from sglang.multimodal_gen.runtime.entrypoints.openai import erase_api
from sglang.multimodal_gen.runtime.erase import media
from sglang.multimodal_gen.runtime.erase.protocol import GenerateRequest
from sglang.multimodal_gen.runtime.managers.memory_managers import component_manager
from sglang.multimodal_gen.runtime.pipelines import video_erase_pipeline
from sglang.multimodal_gen.runtime.pipelines_core import build_pipeline
from sglang.multimodal_gen.runtime.server_args import (
    ServerArgs,
    server_args,
    set_global_server_args,
)

BODY = {
    "taskId": "task",
    "videoUrl": "a/in.mov",
    "masks": "a/mask.json",
    "bboxs": "a/box.csv",
    "scenes": [[0, 2]],
}


class TestErase(unittest.IsolatedAsyncioTestCase):
    def test_contract(self):
        schema = GenerateRequest.model_json_schema()
        self.assertEqual(set(schema["required"]), set(BODY))
        req = GenerateRequest(**BODY)
        self.assertEqual(req.prompts, [])
        self.assertEqual(req.seed, -1)
        self.assertEqual(req.guidance_scale, 5)
        self.assertEqual(req.max_pixels, 1920 * 1088)
        self.assertIsNone(req.overlap_frames)
        self.assertFalse(req.mask_union)
        self.assertIs(req.stabilize_mask_union, False)
        self.assertIs(req.stabilize_mask_shape, False)
        nullable = GenerateRequest(
            **BODY, stabilize_mask_union=None, stabilize_mask_shape=None
        )
        self.assertIsNone(nullable.stabilize_mask_union)
        self.assertIsNone(nullable.stabilize_mask_shape)
        self.assertEqual(req.ref_overlap_frames, 9)

    def test_dmd_deployment(self):
        server = SimpleNamespace(
            num_gpus=1, batching_max_size=1, warmup_mode="off", output_path="/results"
        )
        for name in ("dmd", "dmd-try4"):
            cfg = ErasePipelineConfig(model_version=name, world_size=1, steps=4)
            cfg.validate_server_args(server)
            cfg.world_size = 2
            with self.assertRaises(ValueError):
                cfg.validate_server_args(server)
            cfg.world_size, cfg.steps = 1, 50
            with self.assertRaises(ValueError):
                cfg.validate_server_args(server)

    def test_archive_lookup_and_scene_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ErasePipelineConfig(archive_root=tmp)
            folder = Path(tmp) / "01_archive"
            (folder / "input").mkdir(parents=True)
            (folder / "input/input.mov").write_bytes(b"source")
            (folder / "request.json").write_text(json.dumps(BODY))
            (folder / "prompt.txt").write_text("[scene 2]\nsecond\n[scene 0]\nfirst")
            req = GenerateRequest(**{**BODY, "scenes": [[0, 2], [2, 4]]})
            inputs = media.Archive(cfg, req).prepare(Path(tmp))
            self.assertEqual(inputs["prompts"], ["first", "second"])
            self.assertNotIn("minioConfig", inputs)
            self.assertNotIn("callbackUrl", inputs)
            req.videoUrl = "different.mov"
            with self.assertRaises(ValueError):
                media.Archive(cfg, req)

    async def test_stages_and_api(self):
        calls = []
        release = asyncio.Event()
        params = dict(
            **BODY,
            prompts=["scene"],
            ref_frame_idx=1,
            mask_union=True,
            stabilize_mask_union=True,
            stabilize_mask_shape=True,
            overlap_frames=2,
            dilate=0,
            seed=0,
            teacache_threshold=0.0,
            minioConfig={"access_key": "test"},
            callbackUrl="http://localhost/test",
        )

        def prepare(directory):
            video = directory / "input.mov"
            video.write_bytes(b"video")
            return media.model_inputs(
                storage.call_args.args[1], video, "mask", "bbox", ["scene"]
            )

        def execute(op, inputs, **kwargs):
            calls.append(op)
            self.assertNotIn("minioConfig", inputs)
            self.assertNotIn("callbackUrl", inputs)
            for key in (
                "mask_union",
                "stabilize_mask_union",
                "stabilize_mask_shape",
                "ref_frame_idx",
                "overlap_frames",
                "dilate",
                "seed",
                "teacache_threshold",
            ):
                self.assertEqual(inputs[key], params[key])
            if op == "prepare":
                return inputs
            Path(inputs["final_video_save_path"]).write_bytes(b"generated")

        def mux(argv, **kwargs):
            calls.append("mux")
            self.assertIn("1:a?", argv)
            self.assertIn("copy", argv)
            Path(argv[-1]).write_bytes(b"result")
            return SimpleNamespace(returncode=0)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(server_args, "_global_server_args", None),
            patch.object(
                component_manager, "_GLOBAL_COMPONENT_RESIDENCY_MANAGER", None
            ),
            patch.object(ServerArgs, "_adjust_network_ports"),
            patch.object(video_erase_pipeline, "EraseGroup") as group,
            patch.object(erase_api, "Storage") as storage,
            patch.object(erase_api, "callback", new_callable=AsyncMock) as cb,
        ):
            args = ServerArgs(
                model_path=tmp,
                pipeline_class_name="VideoErasePipeline",
                pipeline_config=ErasePipelineConfig(),
                output_path=tmp,
                warmup_mode="off",
                num_gpus=1,
            )
            set_global_server_args(args)
            pipeline = build_pipeline(args)
            group.return_value.dispatch.side_effect = execute
            self.assertIsInstance(pipeline, video_erase_pipeline.VideoErasePipeline)
            storage.return_value.req = GenerateRequest(**params)
            storage.return_value.prepare.side_effect = prepare
            storage.return_value.deliver.return_value = "a/out.mov"
            app = create_app(args)

            async def forward(requests):
                (batch,) = requests
                self.assertIsInstance(batch.sampling_params, EraseSamplingParams)
                await release.wait()
                with patch("subprocess.run", side_effect=mux):
                    return pipeline.forward(batch, args)

            with patch.object(erase_api.async_scheduler_client, "forward", forward):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as client:
                    self.assertEqual((await client.get("/healthz")).json(), "OK")
                    self.assertEqual(
                        (await client.post("/generate", json={})).status_code, 422
                    )
                    response = await client.post("/generate", json=params)
                    self.assertEqual(response.json(), {"code": 0, "msg": ""})
                    self.assertEqual(
                        (await client.post("/generate", json=BODY)).json()["code"], 2
                    )
                    release.set()
                    await app.state.erase_jobs.active
                    self.assertEqual(calls, ["prepare", "infer", "mux"])
                    cb.assert_awaited_with(
                        params["callbackUrl"],
                        "succeeded",
                        100,
                        output=json.dumps({"gen_video_url": "a/out.mov"}),
                    )
                    self.assertIsNone(app.state.erase_jobs.job_id)
                    self.assertEqual((await client.get("/kill")).json(), 1)
                    self.assertEqual(
                        (await client.post("/generate", json=BODY)).json()["code"], 2
                    )
                    self.assertEqual((await client.get("/start")).json(), 1)
                    self.assertEqual((await client.get("/restart")).json(), 1)
                    self.assertEqual(group.return_value.close.call_count, 2)
                    self.assertEqual(group.return_value.start.call_count, 3)
                    storage.side_effect = RuntimeError("bad key")
                    self.assertEqual(
                        (await client.post("/generate", json=BODY)).json()["code"], 1
                    )
                    self.assertIsNone(app.state.erase_jobs.job_id)


if __name__ == "__main__":
    unittest.main()
