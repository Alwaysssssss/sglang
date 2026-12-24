"""Local media preparation, worker frame exchange, and optional X-Dub parity traces."""

import struct
from dataclasses import replace
from hashlib import sha256
from pathlib import Path


def write_frames(path, frames):
    with path.open("wb") as stream:
        for frame in frames:
            stream.write(struct.pack("!II", *frame.size))
            stream.write(frame.tobytes())


def read_frames(path, count):
    from PIL import Image

    frames = []
    with path.open("rb") as stream:
        for _ in range(count):
            width, height = struct.unpack("!II", stream.read(8))
            frames.append(
                Image.frombytes("RGB", (width, height), stream.read(width * height * 3))
            )
    return frames


def run_prepared_clip(pipe, request, *, seed, steps):
    import torch

    from sglang.multimodal_gen.runtime.lipsync.engine import (
        PreprocessedLipSyncSample,
        infer_face_frames,
    )

    directory = Path(request["directory"])
    sample = PreprocessedLipSyncSample(
        raw_video=[],
        ref_video=read_frames(directory / "input.frames", request["count"]),
        bboxes=request["bboxes"],
        audio_path=request["audio_path"],
        frame_times=request["frame_times"],
        frame_durations=request["frame_durations"],
    )
    result = directory / "output.frames"
    try:
        with (
            (directory / "progress").open("a", buffering=1) as stream,
            torch.inference_mode(),
        ):

            def progress(done, total, step=0, steps=0):
                stream.write(f"{done} {total} {step} {steps}\n")

            frames = infer_face_frames(
                pipe,
                sample,
                seed=seed,
                num_inference_steps=steps,
                progress=progress,
            )
        if len(frames) != request["count"]:
            raise RuntimeError("X-Dub returned an unexpected number of frames")
        write_frames(result, frames)
    finally:
        torch.cuda.empty_cache()
    return str(result)


def prepare_sample(video, audio, frame_limit, bbox, wav_path, *, track=None):
    from PIL import Image

    from sglang.multimodal_gen.runtime.lipsync.face_tracking import (
        _select_track_bboxes,
        crop_face_from_frames,
    )
    from sglang.multimodal_gen.runtime.lipsync.speaker_detection import detect_faces
    from sglang.multimodal_gen.runtime.lipsync.timeline import read_video
    from sglang.multimodal_gen.runtime.lipsync.video_utils import cut_audio_segment
    from sglang.multimodal_gen.runtime.lipsync.engine import PreprocessedLipSyncSample

    frames, timeline = read_video(video)
    if track is not None:
        from .detection import selected_boxes

        bboxes = selected_boxes(track, video, timeline, min(frame_limit, len(frames)))
    frames = frames[:frame_limit]
    timeline = replace(
        timeline,
        pts=timeline.pts[: len(frames)],
        duration_ticks=timeline.duration_ticks[: len(frames)],
    )
    raw_video = [Image.fromarray(frame[:, :, ::-1]) for frame in frames]
    if bbox:
        bboxes = [list(bbox)] * len(frames)
    elif track is None:
        faces = detect_faces(frames[0], device="cuda")
        if not faces:
            raise ValueError("首帧未检测到人脸，请换素材或指定固定裁剪框")
        largest = max(faces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        bboxes = _select_track_bboxes(frames, largest, "cuda", timeline.times)
    for i, (frame, box) in enumerate(zip(raw_video, bboxes)):
        x1, y1, x2, y2 = box
        if not bbox:
            x1, y1, x2, y2 = (
                max(0, x1),
                max(0, y1),
                min(frame.width, x2),
                min(frame.height, y2),
            )
            bboxes[i] = [x1, y1, x2, y2]
        if not (0 <= x1 < x2 <= frame.width and 0 <= y1 < y2 <= frame.height):
            raise ValueError(f"裁剪框 {box} 超出画面 {frame.size} 或面积无效")
    cut_audio_segment(str(audio or video), str(wav_path), 0, timeline.end)
    return PreprocessedLipSyncSample(
        raw_video=raw_video,
        ref_video=crop_face_from_frames(raw_video, bboxes),
        bboxes=bboxes,
        audio_path=str(wav_path),
        frame_times=timeline.times,
        frame_durations=timeline.durations,
        timeline=timeline,
    )


def infer_clip(pipe, sample, *, seed, ref_cfg, audio_cfg, steps, trace):
    import torch

    from sglang.multimodal_gen.runtime.lipsync.engine import infer_frames

    windows = []
    step_count = 0

    def progress(_done, _total, step=0, _steps=0):
        nonlocal step_count
        step_count += bool(step)

    def signature(tensor):
        if tensor is None:
            return None
        data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
        return [list(tensor.shape), str(tensor.dtype), sha256(data).hexdigest()]

    def denoise(**window):
        inputs = {
            key: window["inputs"].get(key)
            for key in (
                "latents",
                "motion_latents",
                "ref_latents",
                "context",
                "audio_feats",
            )
        }
        inputs.update(
            border_ref_latents=window["ref_latents"],
            noise=window["noise"],
            timesteps=pipe.scheduler.timesteps,
            sigmas=pipe.scheduler.sigmas,
        )
        signatures = {key: signature(value) for key, value in inputs.items()}
        latents = pipe._denoise(**window)
        windows.append(
            {
                "inputs": signatures,
                "output": signature(latents),
                "audio_sources": {
                    key: signature(window["inputs"].get(key))
                    for key in ("whisper_feat", "wav2vec_feat")
                },
            }
        )
        return latents

    torch.manual_seed(seed)
    with torch.inference_mode():
        frames = infer_frames(
            pipe,
            sample,
            ref_cfg_scale=ref_cfg,
            audio_cfg_scale=audio_cfg,
            num_inference_steps=steps,
            seed=seed,
            progress=progress if trace else None,
            denoise_stage=denoise if trace else None,
        )
    if not trace:
        return frames, None
    with open(sample.audio_path, "rb") as wav:
        wav_sha256 = sha256(wav.read()).hexdigest()
    return frames, {
        "wav_sha256": wav_sha256,
        "steps": step_count,
        "windows": windows,
        "timeline": sample.timeline.to_dict(),
        "frames": [
            [list(f.size), f.mode, sha256(f.tobytes()).hexdigest()] for f in frames
        ],
    }
