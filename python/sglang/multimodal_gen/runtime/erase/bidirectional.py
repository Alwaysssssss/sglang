# SPDX-License-Identifier: Apache-2.0
"""Local clip hand-off for reference-frame inference in the V3 model environment."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch.distributed as dist
from pycocotools import mask as mask_util

from .engine.common import InferenceArgs
from .engine.video.video_info_ffmpeg import VideoInfoFfmpeg
from .engine.video.video_stream_writer_ffmpeg import VideoStreamWriterFfmpeg
from .engine.video.video_writer import TensorSaveVideo
from .protocol import GenerateRequest


def clip_scenes(req, start, end, reverse, overlap):
    """Map half-open bounds and their prompts to the clip's playback order."""
    pairs = []
    for i, (a, b) in enumerate(req.scenes):
        lo, hi = max(a, start), min(b, end)
        if lo >= hi:
            continue
        if reverse:
            lo, hi = end - hi, end - lo
        else:
            lo, hi = lo - start, hi - start
        pairs.append(
            ([lo + overlap, hi + overlap], req.prompts[i] if req.prompts else None)
        )
    if reverse:
        pairs.reverse()
    if not pairs or pairs[0][0][0] != overlap:
        raise ValueError("No scene covers the reference boundary")
    pairs[0][0][0] = 0
    return [s for s, _ in pairs], [p for _, p in pairs] if req.prompts else []


def frame_count(path):
    video = VideoInfoFfmpeg(path)
    try:
        return video.num_frame
    finally:
        video.close()


def write_clip(output, inputs, *, start=0, end=None, reverse=False):
    """Preserve the input codec and frame order across cuts and concatenation."""
    writer = VideoStreamWriterFfmpeg(save_path=output, refer_file=inputs[0])
    try:
        for path in inputs:
            video = VideoInfoFfmpeg(path)
            try:
                indices = range(start, video.num_frame if end is None else end)
                if reverse:
                    indices = indices[::-1]
                for pos in range(0, len(indices), 300):
                    data = video.load_data_by_index(
                        indexs=list(indices[pos : pos + 300]),
                        device="cpu",
                        format="NHWC",
                    )
                    TensorSaveVideo.videodata_to_stream(
                        data, writer=writer, write_to=True
                    )
            finally:
                video.close()
    finally:
        writer.Close()
    return output


def clip_mask(path, output, start, end, reverse, overlap):
    frames = json.loads(Path(path).read_bytes())[start:end]
    if len(frames) != end - start or not frames:
        raise ValueError("Mask length does not cover the clip")
    if reverse:
        frames.reverse()
    if overlap:
        size = frames[0]["size"]
        zero = np.zeros(size, dtype=np.uint8, order="F")
        counts = mask_util.encode(zero)["counts"].decode()
        blank = {"size": size, "counts": [{"mask": counts, "area": 0}]}
        frames = [blank] * overlap + frames
    Path(output).write_text(json.dumps(frames))


class Clips:
    def __init__(self, req, run):
        self.req = req
        self.run = run
        self.source = Path(req.videoUrl)

    def video(self, name):
        return str(self.source.with_stem(name))

    def clip(self, start, end, reverse, interval, context=None, overlap=0):
        video = write_clip(
            self.video("clip"), [self.req.videoUrl], start=start, end=end
        )
        mask = str(self.source.with_name("clip.json"))
        clip_mask(self.req.masks, mask, start, end, reverse, overlap)
        if reverse:
            video = write_clip(self.video("backward"), [video], reverse=True)
            if context:
                context = write_clip(
                    self.video("backward_context"), [context], reverse=True
                )
        if context:
            video = write_clip(self.video("combined"), [context, video])

        # V3 regenerates every box from the adjusted masks. Only the frame
        # column is needed, including the all-zero context frames.
        bbox = str(self.source.with_name("frames.csv"))
        pd.DataFrame({"frame": range(end - start + overlap)}).to_csv(bbox, index=False)
        scenes, prompts = clip_scenes(self.req, start, end, reverse, overlap)
        clip = self.req.model_copy(
            update={
                "videoUrl": video,
                "masks": mask,
                "bboxs": bbox,
                "scenes": scenes,
                "prompts": prompts,
                "ref_frame_idx": 0,
                "mask_union": False,
            }
        )
        result = self.run(clip, interval)
        if overlap:
            # Trim before reversing so we discard context, not real frames.
            result = write_clip(self.video("trimmed"), [result], start=overlap)
        if reverse:
            result = write_clip(self.video("forward"), [result], reverse=True)
        if frame_count(result) != end - start:
            raise ValueError("Unexpected bidirectional clip length")
        return result

    def merge(self):
        ref = self.req.ref_frame_idx
        total = frame_count(self.req.videoUrl)
        if not 0 < ref < total:
            raise ValueError(f"Invalid reference frame {ref} for {total} frames")
        left, right = ref, total - ref
        long_left = left >= right
        if right == 1:
            final = self.clip(0, total, True, (0, 95))
        else:
            first, second = (0, ref, True), (ref, total, False)
            if not long_left:
                first, second = second, first
            n = min(self.req.ref_overlap_frames or 9, max(left, right))
            if n < 1:
                raise ValueError("Expected a positive number of context frames")
            long = self.clip(*first, (0, 45))
            offset = left - n if long_left else 0
            context = write_clip(
                self.video("context"), [long], start=offset, end=offset + n
            )
            if frame_count(context) != n:
                raise ValueError("Unexpected context length")
            short = self.clip(*second, (50, 95), context, n)
            final = write_clip(
                self.video("merged"), [long, short] if long_left else [short, long]
            )
        if frame_count(final) != total:
            raise ValueError("Merged video lost frames")
        os.replace(final, self.req.final_video_save_path)


def infer_bidirectional(req, prepare_clip, execute):
    # A rank can block awaiting preparation while another is cutting the
    # second clip. The controller tears down all peers on any rank failure.
    def broadcast(value=None):
        message = [value]
        dist.broadcast_object_list(message, src=0, group=InferenceArgs.cpu_dist_group)
        return message[0]

    if dist.get_rank() == 0:

        def run(clip, interval):
            prepare_clip(clip)
            broadcast((clip.model_dump(), interval))
            execute(clip, interval)
            return clip.final_video_save_path

        Clips(req, run).merge()
        broadcast()
    else:
        while message := broadcast():
            inputs, interval = message
            execute(GenerateRequest.model_validate(inputs), interval)
