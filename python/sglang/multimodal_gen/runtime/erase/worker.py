# SPDX-License-Identifier: Apache-2.0
"""Erase rank launched with the dedicated model interpreter."""

import argparse
import ast
import base64
import gc
import json
import os
import shlex
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from pathlib import Path

import cv2
import pandas as pd
import torch
import torch.distributed as dist
from pycocotools import mask as mask_util

from . import DMD_MODELS
from .engine.common import InferenceArgs
from .engine.context.task import EraseTask
from .engine.memory import offload_tools
from .engine.ops import split_bbox
from .engine.ops.type_transfer import str2bool
from .engine.parallel import parallel
from .engine.processor.executor import EraseExecutor
from .engine.processor.inference import EraseInferenceProcessor
from .engine.processor.post_process import ErasePostProcessor
from .engine.processor.pre_process import ErasePreProcessor
from .engine.processor.processor_runtime import EraseProcessorShareRuntime
from .engine.video.video_stream_writer_ffmpeg_parallel import (
    VideoStreamWriterFfmpegParallel,
)
from .protocol import GenerateRequest

NEGATIVE_PROMPT = (
    "Colorful color tone, overexposure, static, blurry details, subtitles, "
    "style, artwork, picture, static, overall graying, worst quality, low-quality, "
    "JPEG compression residue, ugly, incomplete, extra fingers, poorly painted hands, "
    "poorly painted faces, deformed, disfigured, deformed limbs, finger fusion, "
    "still image, cluttered background, three legs, many people in the background, "
    "walking backwards, no noise"
)


def model_options():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pin_memory", type=str2bool, default=os.getenv("PIN_MEMORY", "true")
    )
    parser.add_argument("--vae_max_parallelism", type=int, default=0)
    parser.add_argument("--negative_prompts", action="append")
    parser.add_argument("--debug_save_path", default="/tmp/erase-debug")
    parser.add_argument("--text_encoder_quant", type=str2bool, default=True)
    for name in (
        "dynamic_offload",
        "quant_in_host",
        "transformer_w_quant",
        "only_vae",
        "force_crop_align",
        "use_cfg",
    ):
        parser.add_argument("--" + name, type=str2bool, default=False)
    args = parser.parse_args(shlex.split(os.getenv("EXTRA_ARGS", "")))
    _, _, args.model_version, args.weight_fold, steps, seed = sys.argv
    args.num_inference_steps = int(steps)
    args.seed = int(seed)
    if args.model_version in DMD_MODELS and (args.use_cfg or args.only_vae):
        raise ValueError("DMD requires conditional generation without CFG")
    return args


def init_distributed(args):
    # Each child sees exactly one CUDA device. NCCL exchanges model tensors
    # and the CPU group carries clip descriptions and decoded frames.
    InferenceArgs.default_device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    dist.init_process_group(backend="nccl")
    parallel.initialize(args.use_cfg)
    InferenceArgs.cpu_dist_group = dist.new_group(backend="gloo")


def build_executor(args):
    init_distributed(args)
    if args.model_version in DMD_MODELS:
        from .engine.wan.dmd import WanDMD
        from .engine.wan.dmd_processor import build_dmd_executor

        return build_dmd_executor(
            args, WanDMD(args.weight_fold, "/dmd/generator.safetensors")
        )
    if args.model_version == "wan2.2":
        from .engine.wan.assembler import EraseWan2_2Assembler

        assembler = EraseWan2_2Assembler()
    elif args.model_version == "ltx0.9.5":
        from .engine.ltx.assembler import EraseLtx095Assembler

        assembler = EraseLtx095Assembler()
    else:
        raise ValueError(args.model_version)

    shared = EraseProcessorShareRuntime(
        device=InferenceArgs.default_device,
        dtype=torch.bfloat16,
        model_assember=assembler,
        weights=args.weight_fold,
        use_pin_memory=args.pin_memory,
        use_dynamic_offload=args.dynamic_offload,
        vae_max_parallelism=args.vae_max_parallelism,
        cmd_args=args,
    )
    return EraseExecutor(
        pre_processor=ErasePreProcessor(share_runtime=shared),
        inference_processor=EraseInferenceProcessor(
            share_runtime=shared, seed=args.seed
        ),
        post_processor=ErasePostProcessor(share_runtime=shared),
        share_runtime=shared,
    )


def request_caption(messages):
    from openai import AzureOpenAI, OpenAI, OpenAIError

    path = Path(os.environ["ERASE_CONFIG_DIR"]) / "openai.json"
    if not path.is_file():
        raise ValueError("Missing openai.json for automatic scene descriptions")
    configs = json.loads(path.read_text())
    keys = dict.fromkeys(["openai", "openai_bak", "huoshan4o", *configs])
    for _ in range(3):
        for key in keys:
            conf = configs.get(key)
            if not isinstance(conf, dict) or not conf.get("api_key"):
                continue
            try:
                if conf.get("azure_endpoint"):
                    client = AzureOpenAI(
                        api_key=conf["api_key"],
                        azure_endpoint=conf["azure_endpoint"],
                        api_version=conf.get("api_version", "2024-12-01-preview"),
                    )
                    model = conf.get("deployment", conf.get("model", "gpt-4o"))
                elif base_url := conf.get("base_url") or conf.get("endpoint"):
                    client = OpenAI(api_key=conf["api_key"], base_url=base_url)
                    model = conf.get("model", "gpt-4o-2024-11-20")
                else:
                    continue
                with client:
                    result = client.chat.completions.create(
                        messages=messages, model=model, timeout=60
                    )
                if result.choices and result.choices[0].message.content:
                    return result.choices[0].message.content
            except (OpenAIError, OSError, ValueError, TypeError) as exc:
                # An SDK error can include the full request and endpoint.
                print(f"Caption request failed for {key} ({type(exc).__name__})")
    return None


def caption(video, index, bbox):
    """Describe a scene with the masked content removed."""
    cap = cv2.VideoCapture(video)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Cannot read scene at frame {index}")
    finally:
        cap.release()
    height, width = frame.shape[:2]
    if height > 480:
        ratio = 480 / height
        bbox = [[int(ratio * x) for x in box] for box in bbox]
        frame = cv2.resize(frame, (int(ratio * width), 480))
    _, buf = cv2.imencode(".jpg", frame)
    url = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
    text = (
        f"Given a set of xywh format bboxes : {bbox}, "
        "first simply describe the contents of the image, "
        "then analysis what the object in the bbox are. "
        "Remove all the text description from the image description, "
        "and remove all the analysis objects from the image description as final output. "
        "Be careful the output not to include these objects in bboxes, "
        "only include other content in the image. "
        "The output is then filtered to remove words such as 'the image', 'the video', etc. "
        "and convert it to a normal natural language output."
    )
    content = [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": url}},
    ]
    prompt = request_caption([{"role": "user", "content": content}])
    if not prompt:
        raise ValueError(f"Caption failed for frame {index}")
    return prompt


def read_masks(path):
    frames = json.loads(Path(path).read_bytes())
    if not frames:
        raise ValueError("Empty erase mask")
    rles = [
        {"counts": m["counts"][0]["mask"].encode(), "size": m["size"]} for m in frames
    ]
    return frames, rles


def union_mask(req):
    frames, rles = read_masks(req.masks)
    union = mask_util.merge(rles, intersect=False)
    area = int(mask_util.area(union))
    counts = union["counts"].decode()
    for frame in frames:
        frame["counts"] = [
            {
                **frame["counts"][0],
                "mask": counts,
                "area": area,
            }
        ]
    path = Path(req.videoUrl).with_name("union.json")
    path.write_text(json.dumps(frames))
    return str(path)


def prepare_clip(req):
    # Only rank 0 writes this CSV. Work directly on COCO runs so long clips
    # never materialize a full-resolution mask for every frame at once.
    video = Path(req.videoUrl)
    csv = str(video.with_suffix(".csv"))
    _, rles = read_masks(req.masks)
    data = pd.read_csv(req.bboxs)
    data["bboxes"] = [
        str([[x, y, x + w, y + h]])
        for x, y, w, h in mask_util.toBbox(rles).astype(int).tolist()
    ]
    req.bboxs = csv
    req.final_video_save_path = str(
        video.with_name(video.stem + "_inferred" + video.suffix)
    )
    if not req.prompts:
        boxes = data.set_index("frame")["bboxes"]
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = [
                pool.submit(
                    caption, req.videoUrl, start, ast.literal_eval(boxes.loc[start])
                )
                for start, _ in req.scenes
            ]
            req.prompts = [job.result() for job in jobs]
    if len(req.prompts) != len(req.scenes):
        raise ValueError("Expected one prompt for each scene")
    cap = cv2.VideoCapture(req.videoUrl)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open erase input")
        w, h = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()
    if w * h > 1920 * 1088:
        tw, th = (1920, 1088) if w >= h else (1088, 1920)
        split = split_bbox.split_space(
            data.copy(), overlap_w=tw // 10, overlap_h=th // 10, limit_w=tw, limit_h=th
        )
        split = split_bbox.temporal_overlap_post_process(split, data)
        split = split_bbox.post_process_remove_null_columns(split)
        data = split_bbox.split_bbox(split, tw, th)
    data.to_csv(csv, index=False)
    return req


def prepare(req):
    if req.mask_union:
        req.masks = union_mask(req)
    if req.ref_frame_idx:
        return req
    return prepare_clip(req)


def execute(req, executor, args, pipe, progress_range=(0, 100)):
    writer = VideoStreamWriterFfmpegParallel(
        via_device=executor.__device__,
        save_path=req.final_video_save_path,
        refer_file=req.videoUrl,
        write_rank=dist.get_world_size() - 1,
    )
    negative = args.negative_prompts
    if args.model_version in DMD_MODELS or req.guidance_scale <= 1.0:
        negative = None
    elif negative is None:
        negative = NEGATIVE_PROMPT
    task = EraseTask(
        video_file_path=req.videoUrl,
        scenes=[[[start, end - start] for start, end in req.scenes]],
        mask_video_path=req.masks,
        bboxses=req.bboxs,
        storge_file_writer=writer,
        prompts=[req.prompts],
        negative_prompts=negative,
        allow_load_future_frame=False,
    )
    done = threading.Event()

    def progress():
        low, high = progress_range
        while not done.wait(1):
            value = int(low + (high - low) * task.total_progress())
            pipe.send(("progress", min(99, value)))

    monitor = threading.Thread(target=progress, daemon=True)
    try:
        executor(
            task=task,
            start_callback=monitor.start if dist.get_rank() == 0 else None,
            overlap_frames=req.overlap_frames,
            pre_call_args={
                "min_pixels": req.min_pixels,
                "max_pixels": req.max_pixels,
                "force_crop_align": args.force_crop_align,
                "scale_area_ratio": req.scale_area_ratio,
                "dialate_iter": 7 if req.dilate else 0,
                "stabilize_mask_union": bool(req.stabilize_mask_union),
                "stabilize_mask_shape": bool(req.stabilize_mask_shape),
                "use_dynamic_num_frames": args.model_version in DMD_MODELS,
            },
            infer_call_args={
                "strength": req.strength,
                "guidance_scale": req.guidance_scale,
                "dynamic_cfg": req.dynamic_cfg,
                "cfg_step": req.cfg_step,
                "enable_dynamic_cfg_space": req.enable_dynamic_cfg_space,
                "teacache_threshold": req.teacache_threshold,
                "max_teacache_consecutive_skip": req.max_teacache_consecutive_skip,
                "num_inference_steps": args.num_inference_steps,
            },
            post_call_args={
                "enable_colorfix": req.enable_colorfix,
                "guss_dialate_iter": (4 if req.guss_dialate_iter else 0)
                + (20 if req.ori_mask_dialate_iter else 0),
                "direct_out": req.direct_out,
                "enable_dp": False,
            },
        )
        dist.barrier()
    finally:
        done.set()
        if monitor.is_alive():
            monitor.join()
        offload_tools.flush_memory()


def main(pipe):
    args = model_options()
    executor = build_executor(args)
    # The executor lives for the entire rank lifetime. Keep it out of the
    # two full collections V3 runs at each window boundary.
    gc.collect()
    gc.freeze()
    pipe.send(("ready", None))
    while True:
        try:
            op, inputs = pipe.recv()
        except EOFError:
            break
        if op == "prepare":
            try:
                req = GenerateRequest.model_validate(inputs)
                prepared = prepare(req).model_dump()
            except (ValueError, KeyError, IndexError, OSError, cv2.error) as exc:
                traceback.print_exc()
                pipe.send(("input_error", str(exc)))
                continue
            pipe.send(("result", prepared))
        elif op == "infer":
            req = GenerateRequest.model_validate(inputs)
            if req.ref_frame_idx:
                from .bidirectional import infer_bidirectional

                infer_bidirectional(
                    req,
                    prepare_clip,
                    lambda clip, interval: execute(
                        clip, executor, args, pipe, interval
                    ),
                )
            else:
                execute(req, executor, args, pipe)
            pipe.send(("result", None))
        else:
            raise ValueError(op)
    dist.destroy_process_group()


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        try:
            main(channel)
        except Exception:
            channel.send(("error", traceback.format_exc()))
            raise
