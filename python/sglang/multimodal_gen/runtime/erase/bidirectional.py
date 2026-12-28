# SPDX-License-Identifier: Apache-2.0
"""Local clip hand-off for reference-frame inference in the V3 model environment."""

import os
from pathlib import Path

import pandas as pd
import run_parallel_ray_95_erase_v3 as v3
import torch.distributed as dist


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


class Clips(v3.BidirectionalInferenceHelper):
    """Use V3's frame/codec operations, keeping all intermediate videos local."""

    def __init__(self, req, run):
        super().__init__(None)
        self.req = req
        self.run = run
        self.temp_dir = os.path.dirname(req.videoUrl)
        self.video_ext = Path(req.videoUrl).suffix

    def clip(self, start, end, reverse, interval, context=None, overlap=0):
        def path(name):
            return os.path.join(self.temp_dir, name)

        video = self._temp_video("clip")
        mask = path("clip.json")
        self._extract_video_clip(self.req.videoUrl, video, start, end)
        self._extract_mask_json(self.req.masks, mask, start, end)
        if reverse:
            self._reverse_video(video, self._temp_video("backward"))
            video = self._temp_video("backward")
            self._reverse_mask_json(mask, path("backward.json"))
            mask = path("backward.json")
            if context:
                self._reverse_video(context, self._temp_video("backward_context"))
                context = self._temp_video("backward_context")
        if context:
            self._concat_videos([context, video], self._temp_video("combined"))
            video = self._temp_video("combined")
            blank = path("blank.json")
            self._create_empty_mask_json(blank, overlap, *self._get_mask_size(mask))
            self._concat_mask_json([blank, mask], path("combined.json"))
            mask = path("combined.json")

        # V3 regenerates every box from the adjusted masks. Only the frame
        # column is needed, including the all-zero context frames.
        bbox = path("frames.csv")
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
            self._trim_video(result, self._temp_video("trimmed"), overlap)
            result = self._temp_video("trimmed")
        if reverse:
            self._reverse_video(result, self._temp_video("forward"))
            result = self._temp_video("forward")
        if self._get_video_frame_count(result) != end - start:
            raise ValueError("Unexpected bidirectional clip length")
        return result

    def merge(self):
        ref = self.req.ref_frame_idx
        left, right, long_left = self._analyze_clips(ref, self.req.videoUrl)
        total = left + right
        if right == 1:
            final = self.clip(0, total, True, (0, 95))
        else:
            first, second = (0, ref, True), (ref, total, False)
            if not long_left:
                first, second = second, first
            n = min(self.req.ref_overlap_frames or 9, max(left, right))
            long = self.clip(*first, (0, 45))
            context = self._extract_overlap_frames(long, n, from_end=long_left)
            short = self.clip(*second, (50, 95), context, n)
            final = self._merge_results(long, short, long_left)
        if self._get_video_frame_count(final) != total:
            raise ValueError("Merged video lost frames")
        os.replace(final, self.req.final_video_save_path)


def infer_bidirectional(req, prepare_clip, execute):
    # A rank can block awaiting preparation while another is cutting the
    # second clip. The controller tears down all peers on any rank failure.
    def broadcast(value=None):
        message = [value]
        dist.broadcast_object_list(
            message, src=0, group=v3.InferenceArgs.cpu_dist_group
        )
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
            execute(v3.GenerateRequest.model_validate(inputs), interval)
