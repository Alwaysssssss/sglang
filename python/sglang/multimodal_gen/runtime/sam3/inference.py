"""Image encoding, prompt segmentation, scene-local propagation and result export."""

import fcntl
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .benchmark_metrics import RequestBenchmark, measured_stage
from .inputs import normalize_prompts, scene_ranges
from .outputs import VideoOutput, image_output
from .video_ops import (
    normalize_video_output,
    probe_video,
    seed_concept,
    seed_instances,
    session_info,
    stream_request,
)


def check_cancel(out):
    if (out / "cancel").exists():
        raise InterruptedError("Task cancelled")


def read_image(source, legacy):
    if legacy:
        import cv2

        pixels = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if pixels is None:
            raise ValueError("Invalid encoded image")
        image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
    else:
        with Image.open(source) as opened:
            image = opened.convert("RGB")
    return image


def empty_frame(width, height, legacy):
    n = int(legacy)
    return {
        "ids": np.zeros(n, np.int64),
        "masks": np.zeros((n, height, width), bool),
        "boxes": np.zeros((n, 4), np.float32),
        "scores": np.zeros(n, np.float32),
    }


def propagate(owner, sid, body, begin, stop, reverse, info, out):
    step = -1 if reverse else 1
    expected = range(begin - 1 if reverse else begin, stop, step)
    options = stream_request(
        sid, "video_" + body["mode"], 1, body.get("threshold", 0.5)
    )
    options.update(
        start_frame_index=begin,
        propagation_direction="backward" if reverse else "forward",
        max_frame_num_to_track=len(expected) if reverse else len(expected) - 1,
    )
    next_frame = iter(expected)
    with closing(owner.video_predictor.handle_stream_request(options)) as items:
        for item in items:
            check_cancel(out)
            frame = item["frame_index"]
            if frame != next(next_frame, None):
                raise RuntimeError(
                    f"Unexpected SAM3 frame {frame}, expected range {expected}"
                )
            yield (
                frame,
                normalize_video_output(item["outputs"], info["width"], info["height"]),
            )
    if next(next_frame, None) is not None:
        raise RuntimeError(f"Incomplete SAM3 propagation in {expected}")


def scene_frames(
    owner, sid, source, body, start, end, concept, frames, info, out, legacy, seeded
):
    seeds = (
        [start]
        if concept
        else sorted(frame for frame in frames if start <= frame < end)
    )
    if not seeds:
        empty = empty_frame(info["width"], info["height"], legacy)
        for frame in range(start, end):
            yield frame, empty
        return
    for i, seed in enumerate(seeds):
        check_cancel(out)
        if i == 0 and seeded:
            pass
        elif concept:
            seed_concept(owner, sid, concept, body.get("threshold", 0.5), seed)
        else:
            seed_instances(
                owner,
                sid,
                source,
                frames[seed],
                body.get("multimask", False),
                frame=seed,
            )
        if concept:
            # The HTTP scene is discarded or reset after forward propagation.
            # No later request can reuse detections prefetched beyond its end.
            state = owner.video_predictor._get_session(sid)["state"]
            state.setdefault("feature_cache", {})["detection_scene_end"] = end
        if i == 0 and seed > start:
            # Native reverse propagation yields descending frames. Spool only that
            # prefix to disk so the output writer can publish in absolute frame order.
            with TemporaryDirectory(dir=out) as tmp:
                for frame, result in propagate(
                    owner, sid, body, seed, start - 1, True, info, out
                ):
                    np.savez_compressed(Path(tmp) / f"{frame}.npz", **result)
                for frame in range(start, seed):
                    with np.load(Path(tmp) / f"{frame}.npz") as arrays:
                        yield frame, dict(arrays)
        stop = seeds[i + 1] if i + 1 < len(seeds) else end
        yield from propagate(owner, sid, body, seed, stop, False, info, out)


class SegmentationRun:
    """One request. Its ExitStack releases image features, iterators and sessions on error."""

    def __init__(self, owner, job, stack):
        self.owner = owner
        self.stack = stack
        self.source = job["source"]
        self.body = job["body"]
        self.video = job["media"] == "video"
        self.legacy = job["legacy"]
        self.out = Path(job["out"])
        if job.get("worker_lock"):
            lock = stack.enter_context((self.out / "worker.lock").open("rb"))
            fcntl.flock(lock, fcntl.LOCK_SH)
            if lock.read(1):
                raise InterruptedError("Task interrupted by service restart")
        self.benchmark = RequestBenchmark.create(owner, self.legacy)

    @measured_stage
    def prepare(self):
        check_cancel(self.out)
        if self.video:
            self.info = probe_video(self.source)
        else:
            self.image = read_image(self.source, self.legacy)
            self.info = {"width": self.image.width, "height": self.image.height}
        self.concept, self.frames = normalize_prompts(
            self.body, self.info["width"], self.info["height"]
        )

    @measured_stage
    def encode(self):
        if self.video:
            self.sid = self.stack.enter_context(self.owner.video_session(self.source))
            native = session_info(self.owner, self.sid)
            if any(native[key] != self.info[key] for key in ("width", "height")):
                raise ValueError("Container and predictor dimensions disagree")
            self.info.update(native)
            self.scenes = scene_ranges(self.body.get("scenes"), native["num_frames"])
            if not self.concept and not any(
                a <= f < b for a, b in self.scenes for f in self.frames
            ):
                raise ValueError("No keyframe in the selected scenes")
        else:
            self.state = self.owner.encode_image(self.image)
            self.stack.callback(self.state.clear)

    @measured_stage
    def segment(self):
        threshold = self.body.get("threshold", 0.5)
        if not self.video:
            if self.concept:
                self.prediction = self.owner.image_concept(
                    self.image, self.concept, threshold, state=self.state
                )
            else:
                self.prediction = self.owner.image_instances(
                    self.image,
                    self.frames[0],
                    self.body.get("multimask", False),
                    state=self.state,
                )
            return
        start, end = self.scenes[0]
        if self.concept:
            seed_concept(self.owner, self.sid, self.concept, threshold, start)
        else:
            first = min((f for f in self.frames if start <= f < end), default=None)
            if first is not None:
                seed_instances(
                    self.owner,
                    self.sid,
                    self.source,
                    self.frames[first],
                    self.body.get("multimask", False),
                    frame=first,
                )

    @measured_stage
    def propagate(self):
        if not self.video:
            return
        total = sum(b - a for a, b in self.scenes)
        last_progress = -1
        outputs = self.body.get("outputs", ["rle", "csv"])
        with (
            closing(self._iter_frames()) as stream,
            VideoOutput(self.out, outputs, self.source, self.info, self.legacy) as sink,
        ):
            for frame, result in stream:
                check_cancel(self.out)
                if self.legacy and not len(result["ids"]):
                    result = empty_frame(self.info["width"], self.info["height"], True)
                if self.benchmark is None:
                    sink.write(frame, result)
                else:
                    self.benchmark.write_frame(sink, frame, result)
                progress = int(95 * sink.count / total)
                if progress != last_progress:
                    partial = self.out / "progress.tmp"
                    partial.write_text(str(progress))
                    partial.replace(self.out / "progress")
                    last_progress = progress
            self.video_result = {
                "artifacts": sink.files,
                "frames": sink.count,
                "size": [self.info["height"], self.info["width"]],
            }

    def _iter_frames(self):
        for i, (start, end) in enumerate(self.scenes):
            if i:
                self.owner.video_predictor.handle_request(
                    {"type": "reset_session", "session_id": self.sid}
                )
            yield from scene_frames(
                self.owner,
                self.sid,
                self.source,
                self.body,
                start,
                end,
                self.concept,
                self.frames,
                self.info,
                self.out,
                self.legacy,
                seeded=(i == 0),
            )

    @measured_stage
    def export(self):
        if not self.video:
            result = image_output(
                self.image,
                self.prediction,
                self.body.get("outputs", ["rle"]),
                self.out,
                self.legacy,
            )
            if not self.legacy:
                result["score_kind"] = (
                    "concept_confidence" if self.concept else "predicted_mask_quality"
                )
            return result
        return self.video_result


def run_job(owner, job):
    with owner.locked(), ExitStack() as stack:
        run = SegmentationRun(owner, job, stack)
        run.prepare()
        run.encode()
        run.segment()
        run.propagate()
        return run.export()
