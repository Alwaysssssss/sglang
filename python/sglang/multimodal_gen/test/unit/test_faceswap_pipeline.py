# SPDX-License-Identifier: Apache-2.0
"""CPU integration of the native route, registered pipeline and video job store."""

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from sglang.multimodal_gen.configs.sample.faceswap import FaceSwapSamplingParams
from sglang.multimodal_gen.runtime import scheduler_client
from sglang.multimodal_gen.runtime.entrypoints.http_server import create_app
from sglang.multimodal_gen.runtime.entrypoints.openai.stores import VIDEO_STORE
from sglang.multimodal_gen.runtime.entrypoints.openai.video_api import _VIDEO_JOB_TASKS
from sglang.multimodal_gen.runtime.faceswap.native import OfflinePipeline
from sglang.multimodal_gen.runtime.faceswap.pipeline import Request
from sglang.multimodal_gen.runtime.managers.memory_managers import component_manager
from sglang.multimodal_gen.runtime.pipelines import minimax_h3_faceswap_pipeline
from sglang.multimodal_gen.runtime.server_args import ServerArgs, server_args


class _Engine:
    def __init__(self, root):
        self.root = root

    def request(self, payload):
        return Request.parse(payload, self.root, self.root)

    def prepare(self, request, job_id):
        out = self.root / job_id
        out.mkdir()
        return SimpleNamespace(out=out, request=request, metrics={})

    def infer(self, job, report):
        expected = {
            "offline": ("faster", 7),
            "fs_test": ("fast", None),
            "chunked": ("faster", 9),
            "cancelled": ("faster", 9),
            "remote": ("exact", None),
        }
        assert (job.request.denoise_profile, job.request.faster_steps) == expected[
            job.out.name
        ]
        if job.out.name == "offline":
            assert (job.request.num_frames, job.request.frame_strategy) == (
                22,
                "truncate",
            )
        elif job.out.name == "chunked":
            assert (job.request.num_frames, job.request.frame_strategy) == (
                363,
                "chunk_pad_reflect",
            )
        else:
            assert (job.request.num_frames, job.request.frame_strategy) == (
                23,
                "pad_reflect",
            )
        report(95)
        job.metrics["seed"] = job.request.seed

    def post(self, job):
        info = {
            "fps": "25/1",
            "num_frames": job.request.num_frames,
            "result_wh": [1024, 576],
        }
        (job.out / "meta.json").write_text(json.dumps({"headswap": info}))
        (job.out / job.request.result_name).write_bytes(b"video")


class TestFaceSwapPipeline(unittest.IsolatedAsyncioTestCase):
    async def test_registered_stages_and_http(self):
        # Keep the private test loop moving in environments that disable
        # cross-thread socket wakeups during ASGI file downloads.
        loop = asyncio.get_running_loop()

        def tick():
            loop.call_later(0.02, tick)

        tick()
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("sglang.multimodal_gen.runtime.faceswap.service.validate_source"),
            patch.object(server_args, "_global_server_args", None),
            patch.object(
                component_manager, "_GLOBAL_COMPONENT_RESIDENCY_MANAGER", None
            ),
        ):
            root = Path(temp)
            for name in ("guide.mp4", "head.png", "lora.safetensors"):
                (root / name).touch()
            options = SimpleNamespace(
                data_root=root,
                output_root=root,
                faceswap_root=root,
                model_path=root,
                qwen_path=root,
                lora=root / "lora.safetensors",
                reference=False,
                execution={"denoise_profile": "faster", "faster_steps": 9},
            )
            with (
                patch.object(ServerArgs, "_adjust_network_ports"),
                patch.object(
                    minimax_h3_faceswap_pipeline,
                    "build_pipeline",
                    return_value=_Engine(root),
                ),
            ):
                offline = OfflinePipeline(options)
            self.assertIsInstance(
                offline.pipeline, minimax_h3_faceswap_pipeline.EntryClass
            )
            self.assertEqual(len(offline.pipeline.stages), 3)
            req = offline.request(
                {
                    "video": "guide.mp4",
                    "head_image": "head.png",
                    "num_frames": 22,
                    "frame_strategy": "truncate",
                    "denoise_profile": "faster",
                    "faster_steps": 7,
                    "seed": 7,
                }
            )
            self.assertEqual(offline.run(req, "offline", None), {"seed": 7})

            app = create_app(offline.args)
            transport = httpx.ASGITransport(app=app)
            payload = {
                "taskId": "fs_test",
                "video_input_path": "guide.mp4",
                "head_image_path": "head.png",
                "num_frames": 23,
            }
            release = asyncio.Event()

            async def dispatch(requests):
                (batch,) = requests
                self.assertIsInstance(batch.sampling_params, FaceSwapSamplingParams)
                self.assertIn(
                    batch.request_id, ("fs_test", "chunked", "remote", "cancelled")
                )
                await release.wait()
                return offline.pipeline.forward(batch, offline.args)

            with patch.object(
                scheduler_client.async_scheduler_client, "forward", dispatch
            ):
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://test"
                ) as client:

                    async def submit(**kwargs):
                        response = await client.post(
                            "/v1/videos/faceswaps", json={**payload, **kwargs}
                        )
                        self.assertEqual(response.status_code, 200, response.text)
                        return response.json()

                    try:
                        self.assertEqual(
                            (await submit(frame_strategy="truncate"))["code"], 1
                        )
                        self.assertEqual(
                            (await submit(frame_strategy="other"))["code"], 1
                        )
                        self.assertEqual((await submit(num_frames=0))["code"], 1)
                        self.assertEqual((await submit(num_frames=363))["code"], 1)
                        with patch.object(
                            Request, "_bounded_frame_count", return_value=363
                        ):
                            rejected = await submit(num_frames="auto")
                        self.assertEqual(rejected["code"], 1)
                        self.assertIn("chunk_pad_reflect", rejected["message"])
                        self.assertIsNone(await VIDEO_STORE.get("fs_test"))
                        self.assertEqual(
                            (await submit(denoise_profile="full"))["code"], 1
                        )
                        self.assertEqual(
                            (await submit(denoise_profile="fast", faster_steps=7))[
                                "code"
                            ],
                            1,
                        )
                        accepted = await submit(denoiseProfile="fast")
                        self.assertEqual(accepted["code"], 0, accepted)
                        self.assertEqual((await submit(taskId="busy"))["code"], 2)
                        task = _VIDEO_JOB_TASKS["fs_test"]
                        queue = (await client.get("/admin/queue?limit=1")).json()
                        self.assertEqual(queue["counts"]["queued"], 0)
                        self.assertEqual(sum(queue["counts"].values()), 1)
                        self.assertEqual(queue["tasks"][0]["task_id"], "fs_test")
                        self.assertNotIn("request_json", queue["tasks"][0])
                        self.assertEqual(
                            (await client.get("/admin/queue?limit=0")).status_code, 422
                        )
                        release.set()
                        await asyncio.wait_for(task, timeout=30)
                        result = (await client.get("/v1/videos/fs_test")).json()
                        self.assertEqual(result["status"], "completed", result)
                        self.assertEqual(result["size"], "1024x576")
                        self.assertEqual(result["seconds"], "0.92")
                        self.assertEqual((await submit())["code"], 1)
                        response = await client.get("/v1/videos/fs_test/content")
                        self.assertEqual(response.content, b"video")
                        chunked = await submit(
                            taskId="chunked",
                            num_frames=363,
                            frame_strategy="chunk_pad_reflect",
                        )
                        self.assertEqual(chunked["code"], 0, chunked)
                        await asyncio.wait_for(_VIDEO_JOB_TASKS["chunked"], timeout=30)
                        result = (await client.get("/v1/videos/chunked")).json()
                        self.assertEqual(result["status"], "completed", result)
                        self.assertEqual(result["seconds"], "14.52")

                        def download(location, path):
                            path.write_bytes(b"remote")

                        with (
                            patch.dict(
                                os.environ,
                                {"FACESWAP_ALLOWED_ORIGINS": "https://media.example"},
                            ),
                            patch(
                                "sglang.multimodal_gen.runtime.faceswap.service.Transfers.download",
                                side_effect=download,
                            ),
                        ):
                            remote = await submit(
                                taskId="remote",
                                videoUrl="https://media.example/input.mov",
                                preserveAudio=False,
                                denoise_profile="exact",
                            )
                            self.assertEqual(remote["code"], 0, remote)
                            await asyncio.wait_for(
                                _VIDEO_JOB_TASKS["remote"], timeout=30
                            )
                        progress = (
                            await client.get("/v1/videos/remote/progress")
                        ).json()
                        self.assertEqual(progress["status"], "completed", progress)
                        self.assertEqual(progress["denoise_profile"], "exact")
                        self.assertIsNone(progress["faster_steps"])
                        self.assertEqual(progress["progress"], 100)
                        self.assertFalse(list(root.glob(".faceswap-input-*")))
                        response = await client.get("/v1/videos/remote/content")
                        self.assertEqual(
                            response.headers["content-type"], "video/quicktime"
                        )
                        self.assertEqual(response.content, b"video")

                        release.clear()
                        self.assertEqual((await submit(taskId="cancelled"))["code"], 0)
                        task = _VIDEO_JOB_TASKS["cancelled"]
                        self.assertEqual(
                            (await client.delete("/v1/videos/unknown")).status_code, 404
                        )
                        reply = (await client.delete("/v1/videos/cancelled")).json()
                        self.assertTrue(reply["cancel_requested"])
                        release.set()
                        await asyncio.wait_for(task, timeout=30)
                        job = (await client.get("/v1/videos/cancelled")).json()
                        self.assertEqual(job["status"], "failed")
                        self.assertIn("cancelled", job["error"]["message"])
                        self.assertIsNone(job["file_path"])
                        queue = (await client.get("/admin/queue?status=failed")).json()
                        self.assertEqual(queue["counts"]["completed"], 3)
                        self.assertEqual(queue["counts"]["failed"], 1)
                        self.assertEqual(
                            [r["task_id"] for r in queue["tasks"]], ["cancelled"]
                        )

                        # Simulate a fresh frontend with no access to previous in-memory jobs.
                        for key in ("fs_test", "chunked", "remote", "cancelled"):
                            await VIDEO_STORE.pop(key)
                        restarted = create_app(offline.args)
                        async with httpx.AsyncClient(
                            transport=httpx.ASGITransport(app=restarted),
                            base_url="http://test",
                        ) as fresh:
                            history = (await fresh.get("/v1/videos?limit=2")).json()
                            self.assertEqual(
                                [item["id"] for item in history["data"]],
                                ["cancelled", "remote"],
                            )
                            self.assertTrue(history["has_more"])
                            self.assertEqual(
                                (await fresh.get("/v1/videos/remote/content")).content,
                                b"video",
                            )
                            failed = (await fresh.get("/v1/videos/cancelled")).json()
                            self.assertEqual(failed["status"], "failed")
                            self.assertEqual(
                                (await fresh.get("/v1/videos/chunked/progress")).json()[
                                    "progress"
                                ],
                                100,
                            )
                            retry = await fresh.post(
                                "/v1/videos/faceswaps",
                                json={**payload, "taskId": "cancelled"},
                            )
                            self.assertEqual(retry.json()["code"], 1)
                    finally:
                        release.set()
                        await VIDEO_STORE.pop("fs_test")
                        await VIDEO_STORE.pop("chunked")
                        await VIDEO_STORE.pop("remote")
                        await VIDEO_STORE.pop("cancelled")


if __name__ == "__main__":
    unittest.main()
