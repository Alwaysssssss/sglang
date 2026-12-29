# SPDX-License-Identifier: Apache-2.0
"""Offline only. Run the external Wan Eraser example or use its model on V3 windows."""

import json
import os
import subprocess
import tempfile
import time
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from erase.media import Archive
from erase.protocol import GenerateRequest
from examples.wan_eraser_dmd import infer

DATA = Path("/data")
OUT = Path("/results")
MODEL = os.environ["MODEL_VERSION"]


def recipe():
    name = {"dmd": "infer", "dmd-try4": "infer_try4"}[MODEL]
    config = import_module(f"examples.wan_eraser_dmd.configs.{name}").config
    models = config.pipe.model_manager.models
    for role in ("text_encoder", "vae"):
        models[role].from_pretrained.pretrained_model_name_or_path = "/weights"
    text = models["text_encoder"]
    # The current Zuma registry requires config even with from_pretrained.
    text.build["config"] = json.loads(
        Path("/weights/text_encoder/config.json").read_text()
    )
    text.wrapper["tokenizer"]["name"] = "/weights/tokenizer"
    models["generator"].weights.path = ("/dmd/generator.safetensors",)
    config.seed = int(os.getenv("SEED", config.seed))
    return config


def inputs():
    cases = set(filter(None, os.getenv("CASES", "").split(",")))
    folders = sorted(DATA.glob("[0-9][0-9]_*"))
    if not folders or cases.difference(p.name[:2] for p in folders):
        raise ValueError("Missing archive cases")
    for folder in folders:
        if not cases or folder.name[:2] in cases:
            req = GenerateRequest.model_validate_json(
                (folder / "request.json").read_bytes()
            )
            yield req, Archive(SimpleNamespace(archive_root=DATA), req)


def native(config):
    manifest = []
    for _, archive in inputs():
        (video,) = (archive.folder / "input").glob("input.*")
        caption = (archive.folder / "prompt.txt").read_text().split("\n", 1)[1].strip()
        manifest.append(
            {
                "sample_id": archive.folder.name,
                "video_path": str(video),
                "mask_json_path": str(archive.folder / "mask/mask.json"),
                "caption": caption,
            }
        )
    path = OUT / "manifest.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if [entry["sample_id"] for entry in previous] != [
            entry["sample_id"] for entry in manifest
        ]:
            raise ValueError("Different samples in manifest.json. Choose another OUT.")
    # infer.run logs individual failures and continues. Only publish a complete
    # set so a previous run cannot silently fill in a failed sample.
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        (stage / path.name).write_text(json.dumps(manifest, indent=2))
        generate_clips(config, stage, len(manifest))
        results = [stage / f"sample_{i:06d}.mp4" for i in range(len(manifest))]
        for video in results:
            if not video.is_file() or not video.stat().st_size:
                raise RuntimeError(f"Missing output {video.name}")
        for video in results:
            video.replace(OUT / video.name)
        (stage / path.name).replace(path)


def generate_clips(config, stage, count):
    config.dataset.manifest = str(stage / "manifest.json")
    config.dataset.data_root = ""
    config.save_dir = str(stage)
    config.write_comparison = False
    if os.environ["MODE"] == "native":
        infer.run(config)
    else:
        from erase.engine.wan.dmd import WanDMD

        # Only the model changes. The dataset, seeds, codec and writer are Zuma's.
        dataset = infer.build_dataset(
            {**config.dataset.to_dict(), "base_seed": config.seed}
        )
        model = WanDMD("/weights", "/dmd/generator.safetensors")
        for i in range(count):
            item = dataset[i]
            pixels = model(
                item["caption"], item["masked_video"], item["mask"], item["seed"]
            )
            infer.save_video(
                pixels.permute(0, 2, 3, 1).cpu().numpy(),
                str(stage / f"sample_{i:06d}.mp4"),
                fps=item["fps"],
                quality=5,
            )


def reference(config):
    from erase import worker
    from erase.engine.wan.dmd_processor import build_dmd_executor

    infer.seed_everything(config.seed)
    pipe = infer.build_pipeline(config.pipe)

    def original_clip(prompt, masked_video, mask, seed, progress):
        frames = pipe(
            prompt=prompt,
            masked_video=masked_video,
            mask=mask,
            seed=seed,
            negative_prompt=config.negative_prompt,
            cfg_scale=config.cfg_scale,
            num_inference_steps=config.num_inference_steps,
        )
        return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).to(mask.device)

    args = SimpleNamespace(
        use_cfg=False,
        force_crop_align=False,
        negative_prompts=None,
        weight_fold="/weights",
        model_version=MODEL,
        seed=config.seed,
        num_inference_steps=config.num_inference_steps,
    )
    worker.init_distributed(args)
    executor = build_dmd_executor(args, original_clip)
    try:
        for req, archive in inputs():
            folder = OUT / archive.folder.name
            folder.mkdir(exist_ok=True)
            print("BEGIN", folder.name, time.ctime())
            with tempfile.TemporaryDirectory() as tmp:
                start = time.monotonic()
                local = GenerateRequest.model_validate(archive.prepare(Path(tmp)))
                if local.ref_frame_idx:
                    raise ValueError(
                        "Reference replay expects unidirectional archive cases"
                    )
                worker.prepare(local)
                worker.execute(
                    local, executor, args, SimpleNamespace(send=lambda _: None)
                )
                result = folder / ("result" + Path(local.videoUrl).suffix)
                subprocess.run(
                    [
                        "/opt/ffmpeg-7.1/ffmpeg",
                        "-loglevel",
                        "error",
                        "-i",
                        local.final_video_save_path,
                        "-i",
                        local.videoUrl,
                        "-c",
                        "copy",
                        "-map",
                        "0:v",
                        "-map",
                        "1:a?",
                        "-y",
                        result,
                    ],
                    check=True,
                )
                info = {
                    "case": folder.name,
                    "model": MODEL,
                    "engine": "zuma-wan-eraser",
                    "status": "succeeded",
                    "steps": args.num_inference_steps,
                    "host_gpus": os.getenv("HOST_GPUS"),
                    "service_seed": config.seed,
                    "request_seed": req.seed,
                    "world_size": 1,
                    "seconds": round(time.monotonic() - start, 3),
                }
                (folder / "run.json").write_text(json.dumps(info, indent=2) + "\n")
                print("DONE", folder.name, info["seconds"], time.ctime())
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    {"reference": reference, "native": native, "clips": native}[os.environ["MODE"]](
        recipe()
    )
