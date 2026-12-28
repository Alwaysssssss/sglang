# SPDX-License-Identifier: Apache-2.0
"""V3 model rank. Run with the model Python, never import into SGLang's process."""

import ast
import base64
import gc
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
import run_parallel_ray_95_erase_v3 as v3
import torch
import torch.distributed as dist


def build_executor(args):
    v3.InitInferenceArgs(args)
    v3.GlobalValues.rich_console = None
    v3.GlobalValues.rich_progress = None
    if args.model_version == "wan2.2":
        from modules.wan2_2 import EraseWan2_2Assembler

        assembler = EraseWan2_2Assembler()
    elif args.model_version == "ltx0.9.5":
        from modules.ltxvideo0_9_5 import EraseLtx095Assembler

        assembler = EraseLtx095Assembler()
    else:
        raise ValueError(args.model_version)

    shared = v3.EraseProcessorShareRuntime(
        device=v3.InferenceArgs.default_device,
        dtype=torch.bfloat16,
        model_assember=assembler,
        weights=args.weight_fold,
        use_pin_memory=args.pin_memory,
        use_dynamic_offload=args.dynamic_offload,
        vae_max_parallelism=args.vae_max_parallelism,
        cmd_args=args,
    )
    return v3.EraseExecutor(
        pre_processor=v3.ErasePreProcessor(share_runtime=shared),
        inference_processor=v3.EraseInferenceProcessor(
            share_runtime=shared, seed=args.seed
        ),
        post_processor=v3.ErasePostProcessor(share_runtime=shared),
        share_runtime=shared,
    )


def caption(video, index, bbox):
    """Use V3's caption message and API fallback order without starting a Ray cluster."""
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
    prompt = v3.call_openai_api_with_retry([{"role": "user", "content": content}])
    if not prompt:
        raise ValueError(f"Caption failed for frame {index}")
    return prompt


def prepare_clip(req):
    # Only rank 0 writes this CSV. Other ranks must not rename/split it concurrently.
    video = Path(req.videoUrl)
    csv = str(video.with_suffix(".csv"))
    req.bboxs = v3.regenerate_bboxes_from_mask(req, csv)
    req.final_video_save_path = str(
        video.with_name(video.stem + "_inferred" + video.suffix)
    )
    if not req.prompts:
        boxes = pd.read_csv(csv).set_index("frame")["bboxes"]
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
    w, h = v3.get_video_resolution_cv2(req.videoUrl)
    if w * h > 1920 * 1088:
        tw, th = (1920, 1088) if w >= h else (1088, 1920)
        data = pd.read_csv(csv)
        split = v3.split_space(
            data.copy(), overlap_w=tw // 10, overlap_h=th // 10, limit_w=tw, limit_h=th
        )
        split = v3.temporal_overlap_post_process(split, data)
        split = v3.post_process_remove_null_columns(split)
        v3.split_bbox(split, tw, th).to_csv(csv, index=False)
    return req


def prepare(req):
    if req.mask_union:
        req.masks = v3.build_union_mask_json(
            req.masks, str(Path(req.videoUrl).with_name("union.json"))
        )
    if req.ref_frame_idx:
        return req
    return prepare_clip(req)


def execute(req, executor, args, pipe, progress_range=(0, 100)):
    writer = v3.VideoStreamWriterFfmpegParallel(
        via_device=executor.__device__,
        save_path=req.final_video_save_path,
        refer_file=req.videoUrl,
        write_rank=dist.get_world_size() - 1,
    )
    negative = args.negative_prompts
    if req.guidance_scale <= 1.0:
        negative = None
    elif negative is None:
        negative = v3.config.negative_prompts
    task = v3.EraseTask(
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
            },
            infer_call_args={
                "strength": req.strength,
                "guidance_scale": req.guidance_scale,
                "dynamic_cfg": req.dynamic_cfg,
                "cfg_step": req.cfg_step,
                "enable_dynamic_cfg_space": req.enable_dynamic_cfg_space,
                "teacache_threshold": req.teacache_threshold,
                "max_teacache_consecutive_skip": req.max_teacache_consecutive_skip,
                "do_teacache_calibrate": False,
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
        v3.offload_tools.flush_memory()


def main(pipe):
    _, _, version, weights, steps, seed = sys.argv
    args = v3.add_ray_args(v3.setup_args()).parse_args(
        [
            *shlex.split(os.getenv("EXTRA_ARGS", "")),
            "--model_version",
            version,
            "--weight_fold",
            weights,
            "--num_inference_steps",
            steps,
            "--seed",
            seed,
            "--ray_world_size",
            os.environ["WORLD_SIZE"],
            "--master_port",
            os.environ["MASTER_PORT"],
            "--guidance_scale",
            os.getenv("GUIDANCE_SCALE", "5.0"),
            "--pin_memory",
            os.getenv("PIN_MEMORY", "true"),
        ]
    )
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
                req = v3.GenerateRequest.model_validate(inputs)
                prepared = prepare(req).model_dump()
            except (ValueError, KeyError, IndexError, OSError, cv2.error) as exc:
                traceback.print_exc()
                pipe.send(("input_error", str(exc)))
                continue
            pipe.send(("result", prepared))
        elif op == "infer":
            req = v3.GenerateRequest.model_validate(inputs)
            if req.ref_frame_idx:
                from bidirectional import infer_bidirectional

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
    v3.DeInitInferenceArgs()


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        try:
            main(channel)
        except Exception:
            channel.send(("error", traceback.format_exc()))
            raise
