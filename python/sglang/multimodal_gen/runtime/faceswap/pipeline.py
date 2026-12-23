# SPDX-License-Identifier: Apache-2.0
"""Head swap with one immutable MiniMax-H3 + LoRA deployment per GPU."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from argparse import Namespace
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from time import perf_counter

from .denoising import DenoiseProfile, Denoising
from .frames import (
    DEFAULT_FRAME_STRATEGY,
    MAX_FRAMES,
    FrameStrategy,
    frame_buckets,
    source_length,
    validate_frames,
)

VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
IMAGE = {".png", ".jpg", ".jpeg", ".webp"}


def image_key(image):
    return image.mode, image.size, hashlib.sha256(image.tobytes()).digest()


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


@dataclass(frozen=True)
class Request:
    video: Path
    head: Path
    seed: int
    num_frames: str | int
    frame_strategy: FrameStrategy = DEFAULT_FRAME_STRATEGY

    # Offline calls keep the release recipe. Only service requests set this flag.
    preserve_audio: bool | None = None
    source_format: bool = False
    staged_dir: str | None = None
    denoise_profile: DenoiseProfile | None = None
    faster_steps: int | None = None

    def inputs(self, root, output_root):
        if self.staged_dir:
            root = output_root / self.staged_dir
        return {
            "video": str(self.video.relative_to(root)),
            "head_image": str(self.head.relative_to(root)),
            "seed": self.seed,
            "num_frames": self.num_frames,
            "frame_strategy": self.frame_strategy,
            "preserve_audio": self.preserve_audio,
            "source_format": self.source_format,
            "staged_dir": self.staged_dir,
            "denoise_profile": self.denoise_profile,
            "faster_steps": self.faster_steps,
        }

    @property
    def result_name(self):
        return "result" + (self.video.suffix.lower() if self.source_format else ".mp4")

    @classmethod
    def parse(cls, data, root, output_root=None, *, execution=None, reference=False):
        fields = {"video", "head_image", "seed", "num_frames", "frame_strategy"}
        fields.update(
            (
                "staged_dir",
                "preserve_audio",
                "source_format",
                "denoise_profile",
                "faster_steps",
            )
        )
        if not isinstance(data, dict) or data.keys() - fields:
            raise ValueError("Unsupported FaceSwap input field")

        staged = data.get("staged_dir")
        if staged is not None:
            if (
                output_root is None
                or not isinstance(staged, str)
                or not re.fullmatch(r"\.faceswap-input-[a-z0-9_]+", staged)
            ):
                raise ValueError("Invalid input directory")
            root = output_root / staged
            if root.is_symlink() or not root.is_dir():
                raise ValueError("Missing input directory")
        audio = data.get("preserve_audio")
        source = data.get("source_format", False)
        if (audio is not None and type(audio) is not bool) or type(source) is not bool:
            raise ValueError("Invalid media options")

        def media(name, suffixes):
            value = data.get(name)
            if not isinstance(value, str) or not value or Path(value).is_absolute():
                raise ValueError(f"{name} must be a path relative to the data root")
            try:
                path = (root / value).resolve(strict=True)
            except (OSError, ValueError, RuntimeError):
                raise ValueError(f"Cannot resolve {name}") from None
            if (
                not path.is_relative_to(root)
                or not path.is_file()
                or path.suffix.lower() not in suffixes
            ):
                raise ValueError(f"Invalid {name}")
            return path

        seed = data.get("seed", 42)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        frames = data.get("num_frames", "auto")
        strategy = data.get("frame_strategy", DEFAULT_FRAME_STRATEGY)
        validate_frames(frames, strategy)
        plan = Denoising.resolve(
            execution or {},
            data.get("denoise_profile"),
            data.get("faster_steps"),
            reference=reference,
        )
        return cls(
            media("video", VIDEO),
            media("head_image", IMAGE),
            seed,
            frames,
            strategy,
            audio,
            source,
            staged,
            denoise_profile=plan.denoise_profile,
            faster_steps=plan.faster_steps,
        )

    def frame_count(self):
        return self.probe_source()[0]

    def check_frame_limit(self):
        """Reject oversized auto requests before reserving a model job."""
        if self.num_frames != "auto" or self.frame_strategy != "pad_reflect":
            return
        validate_frames(self._bounded_frame_count(), self.frame_strategy)

    def _bounded_frame_count(self):
        import av

        with av.open(str(self.video)) as container:
            if not container.streams.video:
                raise ValueError("Expected a video stream")
            stream = container.streams.video[0]
            # Fast path for ordinary MP4s. Preparation still checks decoded length.
            if 0 < stream.frames <= MAX_FRAMES:
                return stream.frames
            # Missing or oversized metadata need only one frame beyond the limit.
            return sum(1 for _ in islice(container.decode(stream), MAX_FRAMES + 1))

    def probe_source(self):
        """Resolve the real output length and coded dimensions in one source scan."""
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=nb_read_frames,width,height", "-of", "json", str(self.video),
        ]  # fmt: skip
        info = json.loads(subprocess.check_output(cmd, timeout=120))
        available = int(info["streams"][0]["nb_read_frames"])
        n = source_length(available, self.num_frames, self.frame_strategy)
        return n, info["streams"][0]


@dataclass
class SwapJob:
    """Only request-local state travels between the three stages."""

    out: Path
    request: Request
    row: dict
    start: float
    metrics: dict
    input_versions: tuple | None = None


def _model_rows(row):
    """Use bucket sizes for H3 only. Keep job metadata in source frames."""
    if "chunks" not in row:
        yield row
        return
    common = {key: value for key, value in row.items() if key != "chunks"}
    for chunk in row["chunks"]:
        start = chunk["start"]
        source = {**row["source"], "frames": [start, start + chunk["valid_frames"]]}
        yield {**common, **chunk, "source": source}


class FaceSwapEngine:
    """One serial caller owns the CUDA state and the deployment's caches."""

    @property
    def cache_enabled(self):
        return not (self.reference or self.execution.get("no_cache"))

    def __init__(self, args):
        import infer_headswap as original

        self.data_root = args.data_root.resolve(strict=True)
        self.output_root = args.output_root.resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.model = args.model_path.resolve(strict=True)
        self.qwen = args.qwen_path.resolve(strict=True)
        self.reference = args.reference
        self.execution = getattr(args, "execution", {})
        self._results = None
        self.video_cache = None
        if self.execution.get("cache_guide") and self.cache_enabled:
            from .prepare import VideoPreparationCache

            self.video_cache = VideoPreparationCache(
                capacity=self.execution.get("pipeline_cache_entries", 1),
                content_cache=self.execution.get("content_cache", False),
            )
        self.tools = args.faceswap_root.resolve() / "headswap"
        lora = args.lora.resolve(strict=True)
        self.config = dict(original.CONFIG_TEMPLATE)
        if hasattr(original, "check_lora"):
            original.check_lora(lora)
        else:
            # Some mounted recipes only export the template. safe_open checks
            # offsets and file length without loading tensors onto the GPU.
            from safetensors import safe_open

            with safe_open(lora, framework="pt", device="cpu") as weights:
                keys = weights.keys()
            down = sum(
                k.endswith((".lora.down.weight", ".lora_down.weight")) for k in keys
            )
            up = sum(k.endswith((".lora.up.weight", ".lora_up.weight")) for k in keys)
            if not keys or down != up:
                raise ValueError("Invalid LoRA factor pairs")
        if hasattr(original, "apply_offload"):
            original.apply_offload(self.config, "block")
        else:
            self.config.update(
                cpu_offload=True,
                offload_granularity="block",
                allow_online_adaln_offload=True,
                attn_type="flash_attn2",
                rms_type="torch_native",
                text_encoder_host_pinned=False,
            )
        if self.execution.get("pin_conditioner"):
            self.config["text_encoder_host_pinned"] = True
        self.config.update(
            infer_steps=29,
            lora_configs=[{"path": str(lora), "strength": 2.0, "alpha": 128.0}],
        )
        self.runner = None
        self.describer = None
        self.launch = None
        self._face = None
        self._face_hit = False
        self._replica = None
        self._descriptions = None
        if self.execution.get("pipeline_cache_entries", 1) > 1:
            from .condition_cache import ConditionCache

            self._descriptions = ConditionCache(
                self.execution["pipeline_cache_entries"]
            )
        self._preload_args = None
        if getattr(args, "preload", False):
            self._preload_args = Namespace(
                adaln=args.adaln, precompute_head=args.precompute_head
            )
            self._preload(self._preload_args)

    def _recover_runner(self):
        """Restore the complete startup policy after a previous CUDA failure."""
        if (
            self.execution.get("cache_guide")
            and self.cache_enabled
            and self.video_cache is None
        ):
            from .prepare import VideoPreparationCache

            self.video_cache = VideoPreparationCache(
                capacity=self.execution.get("pipeline_cache_entries", 1),
                content_cache=self.execution.get("content_cache", False),
            )
        if getattr(self, "_preload_args", None) is None:
            return 0.0
        start = perf_counter()
        try:
            self._preload(self._preload_args)
        except BaseException:
            self._retire_after_failure()
            raise
        return perf_counter() - start

    def _preload(self, args):
        import batch_headswap_prepare as prep
        import torch

        from .runner import load_runner

        start = perf_counter()
        head = args.precompute_head
        if head:
            from PIL import Image, ImageOps

            path, width, height, seed = head
            if Path(path).is_absolute():
                raise ValueError("Precomputed head must be relative to data_root")
            source = (self.data_root / path).resolve(strict=True)
            if (
                not source.is_relative_to(self.data_root)
                or source.suffix.lower() not in IMAGE
            ):
                raise ValueError("Invalid precomputed head")
            if self.video_cache is not None:
                padded = self.video_cache.precompute_head(source, width, height)
            else:
                with Image.open(source) as image:
                    padded = prep.pad_to_canvas(
                        ImageOps.exif_transpose(image).convert("RGB"), width, height
                    )
        # Keep processor, chat template and model parameters across changes of
        # identity. Release the 4B GPU allocation before H3 loads or denoises.
        before_describer = perf_counter()
        self.describer = prep.FaceDescriber(str(self.qwen), "cuda:0")
        self.describer.model.to("cpu")
        if self.execution.get("retain_describer"):
            from .describer import DescriberReplica

            self._replica = DescriberReplica()
        torch.cuda.empty_cache()
        ready = perf_counter()
        self.runner = load_runner(
            self.model,
            self.config,
            self.reference,
            preload=True,
            adaln=args.adaln,
            execution=self.execution,
        )
        torch.cuda.synchronize()
        loaded = perf_counter()
        stats = {
            "head_prepare_s": before_describer - start if head else 0.0,
            "describer_load_s": ready - before_describer,
            "h3_load_and_tables_s": loaded - ready,
            "adaln": self.runner.adaln_stats,
            "execution": self.runner.execution_stats,
            "prepost_resident": self.runner.model.prepost_resident,
            "precomputed_head": bool(head),
        }
        if self.cache_enabled:
            stats.update(self.runner.precompute())
        if head:
            t = perf_counter()
            details = self._describe(padded, seed)
            self.runner.precompute_head(
                padded, prep.build_headswap_prompt(details), seed
            )
            torch.cuda.synchronize()
            stats["head_s"] = perf_counter() - t
            if "precompute_video" in self.execution:
                t = perf_counter()
                request = self.request(
                    {
                        "video": self.execution["precompute_video"],
                        "head_image": path,
                        "num_frames": self.execution["precompute_frames"],
                        "seed": seed,
                    }
                )
                with tempfile.TemporaryDirectory(
                    prefix="warm-", dir=self.output_root
                ) as folder:
                    row = self._prepare(request, Path(folder).name)
                    if tuple(row["size"]) != (height, width):
                        raise ValueError(
                            "Precomputed head and source video canvases differ"
                        )
                    self.runner.precompute_guide(row, seed)
                torch.cuda.synchronize()
                stats["guide_s"] = perf_counter() - t
        torch.cuda.synchronize()
        stats["total_s"] = perf_counter() - start
        stats["allocated_gib"] = torch.cuda.memory_allocated() / 2**30
        folder = Path(tempfile.mkdtemp(prefix="launch-", dir=self.output_root))
        write_json(folder / "startup.json", stats)
        self.launch = folder.name
        print("FaceSwap ready", self.launch, json.dumps(stats), flush=True)

    def request(self, payload):
        return Request.parse(
            payload,
            self.data_root,
            self.output_root,
            execution=self.execution,
            reference=self.reference,
        )

    def _describe(self, padded, seed, *, frames=None):
        import torch

        key = (image_key(padded), seed) if self.cache_enabled else None
        cache = getattr(self, "_descriptions", None)
        if cache is not None:
            self._face = cache.get("descriptions", key)
        self._face_hit = (
            key is not None and self._face is not None and self._face[0] == key
        )
        if getattr(self, "_replica", None) is not None:
            self._replica.select(frames, generating=not self._face_hit)
        ahead = getattr(self.runner, "ahead", None) if frames else None
        if ahead is not None:
            ahead.on_head(padded, frames, self._face_hit)
        if self._face_hit:
            return self._face[1]
        for attempt in range(2):
            try:
                description = self._generate_description(padded, seed)
            except torch.cuda.OutOfMemoryError:
                if attempt or ahead is None or ahead.runner is None:
                    raise
                # Release the failed traceback and outstanding GPU work
                # before retrying the description with its original seed.
                ahead.close()
                ahead.stats["description_fallback"] = "cuda_oom"
            else:
                break
            gc.collect()
            torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.empty_cache()
        if key is not None:
            self._face = (key, description)
            if cache is not None:
                cache.put("descriptions", key, self._face)
        return description

    def _generate_description(self, padded, seed):
        import batch_headswap_prepare as prep
        import torch

        # The original prepare process runs before H3 seed_all turns on cuDNN
        # determinism. Use the same flags for the optional CUDA replica.
        with torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled,
            benchmark=False,
            deterministic=False,
            allow_tf32=torch.backends.cudnn.allow_tf32,
        ):
            if self.describer is None:
                description = prep.FaceDescriber(str(self.qwen), "cuda:0")(padded, seed)
            else:
                if getattr(self, "_replica", None) is not None:
                    description = self._replica.generate(self.describer, padded, seed)
                    if description is not None:
                        return description
                try:
                    self.describer.model.to("cuda:0")
                    description = self.describer(padded, seed)
                finally:
                    self.describer.model.to("cpu")
        return description

    def _prepare(self, request, job_id):
        import batch_headswap_prepare as prep

        pair = {
            "pair_id": job_id,
            "type": "cross",
            "head_ref_image": str(request.head),
            "video": str(request.video),
        }
        args = Namespace(
            out_dir=str(self.output_root),
            num_frames="auto",
            head_field="head_ref_image",
            box=[1024, 1024],
            seed=request.seed,
        )
        parallel = self.execution.get("parallel_prepare", False)
        early = parallel and (
            self.execution.get("vae_parallel_size", 1) > 1
            or self.execution.get("early_description", False)
        )
        describe = self._describe
        ahead = getattr(self.runner, "ahead", None)
        if ahead is not None:
            args.guide_ready = ahead.on_guide
        if ahead is not None or getattr(self, "_replica", None) is not None:

            def describe(padded, seed):
                return self._describe(padded, seed, frames=pair["num_frames"])

        if self.video_cache is not None:
            row = self.video_cache.prepare(
                request,
                pair,
                args,
                describe,
                parallel=parallel,
                early_description=early,
            )
        elif parallel or request.frame_strategy != "truncate":
            from .prepare import prepare_parallel

            row = prepare_parallel(
                request,
                pair,
                args,
                describe,
                parallel=parallel,
                early_description=early,
            )
        else:
            pair["num_frames"] = request.frame_count()
            row = prep.prepare_pair(pair, args, describe)
        with (self.output_root / job_id / "manifest.jsonl").open(
            "w", encoding="utf-8"
        ) as manifest:
            for item in _model_rows(row):
                manifest.write(json.dumps(item, ensure_ascii=False) + "\n")
        return row

    def _infer(self, row, seed, report):
        output = Path(row["save_result_path"])
        tmp = output.with_suffix(".partial.mp4")
        inputs = self.runner.prepare_request(
            {
                "task": "ref2av",
                "prompt": Path(row["prompt_path"]).read_text(encoding="utf-8"),
                "image_path": row["image_path"],
                "guide_video_path": row["guide_video_path"],
                "guide_audio": "silence",
                "num_frames": row["num_frames"],
                "size": row["size"],
                "save_result_path": str(tmp),
                "seed": seed,
            }
        )
        self.runner.set_progress_callback(
            lambda done, total: report(10 + int(85 * done / total))
        )
        try:
            self.runner.run_request(inputs)
            if not tmp.stat().st_size:
                raise RuntimeError("H3 produced an empty result")
            tmp.replace(output)
        finally:
            self.runner.set_progress_callback(None)
            tmp.unlink(missing_ok=True)

    def _post(self, out, config_file, seed):
        # Keep the original FFmpeg input-side -r, CRF and preview generation.
        cmd = [
            sys.executable, str(self.tools / "batch_headswap_post.py"),
            "--out_dir", str(out), "--config_json", str(config_file), "--seed", str(seed),
        ]  # fmt: skip
        with (out / "post.log").open("w") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        # The original script can skip a mismatched output and still exit 0.
        if not (out / "meta.json").is_file() or not (out / "result.mp4").stat().st_size:
            raise RuntimeError("H3 output failed frame/size checks, see post.log")

    def prepare(self, request, job_id):
        import torch

        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job_id):
            raise ValueError("Invalid FaceSwap request ID")
        start = perf_counter()
        out = self.output_root / job_id
        out.mkdir(exist_ok=False)
        write_json(out / "config.json", self.config)
        reloaded_s = 0.0
        if self.runner is None:
            # A previous exception may have kept a retired runner alive.
            gc.collect()
            torch.cuda.empty_cache()
            reloaded_s = self._recover_runner()
        torch.cuda.reset_peak_memory_stats()
        input_versions = None
        capacity = self.execution.get("result_cache_entries", 0)
        if capacity and self.cache_enabled and not self.execution.get("trace_latents"):
            from .result_cache import ResultCache, media_versions

            if getattr(self, "_results", None) is None:
                self._results = ResultCache(capacity)
            input_versions = media_versions(request)
        ahead = None
        if self.runner is not None and (
            self.execution.get("early_guide") or self.execution.get("prefetch_vl")
        ):
            from .input_prefetch import InputPrefetch

            if self.runner.ahead is not None:
                self.runner.ahead.close()
            ahead = self.runner.ahead = InputPrefetch(self.runner)
        try:
            row = self._prepare(request, job_id)
            if ahead is not None and self.runner.ahead is not None:
                ahead.attach()
        except BaseException:
            if ahead is not None:
                ahead.close()
                if ahead.setup_failed:
                    self._retire_after_failure()
            raise
        metrics = {
            "model_path": str(self.model),
            "qwen_path": str(self.qwen),
            "reference": self.reference,
            "num_frames": row["num_frames"],
            "frame_strategy": request.frame_strategy,
            "frame_buckets": frame_buckets(row["num_frames"]),
            "size": row["size"],
            "seed": request.seed,
            "cold": self.runner is None or bool(reloaded_s),
            "launch": self.launch,
            "deployment_file": os.environ.get("FACESWAP_DEPLOYMENT_FILE"),
            "description_hit": self._face_hit,
            "video_prepare_hit": bool(self.video_cache and self.video_cache.hit),
            "head_prepare_hit": bool(self.video_cache and self.video_cache.head_hit),
            "prepare_s": perf_counter() - start - reloaded_s,
        }
        if getattr(self, "_replica", None) is not None:
            metrics["describer"] = dict(self._replica.stats)
        if reloaded_s:
            metrics["reload_s"] = reloaded_s
        if ahead is not None and self.runner.ahead is not None:
            metrics.update(input_prefetch=ahead.stats, vae_resize_s=ahead.resize_s)
        elif ahead is not None and "description_fallback" in ahead.stats:
            metrics["description_fallback"] = ahead.stats["description_fallback"]
        return SwapJob(out, request, row, start, metrics, input_versions)

    def _retire_after_failure(self):
        try:
            self.close()
        except BaseException:
            logging.getLogger(__name__).exception(
                "Failed to close FaceSwap runner after inference failed"
            )

    def infer(self, job, report):
        import torch

        plan = Denoising.resolve(
            self.execution,
            job.request.denoise_profile,
            job.request.faster_steps,
            reference=self.reference,
        )
        start = perf_counter()
        try:
            if self.runner is None:
                from .runner import load_runner

                self.runner = load_runner(
                    self.model, self.config, self.reference, execution=self.execution
                )
                torch.cuda.synchronize()
            loaded = perf_counter()
            # The serial runner owns fixed model hooks. Only its current
            # sampling schedule changes, including for multi-GPU denoising.
            self.runner.request_denoising = plan
            report(10)
            count = len(job.row["chunks"]) if "chunks" in job.row else 1
            runs = []
            snapshot = None
            hit = False
            if (
                getattr(job, "input_versions", None) is not None
                and self._results is not None
            ):
                deployment = (str(self.model), str(self.qwen), self.config, self.launch)
                snapshot = self._results.snapshot(job, plan, deployment, self.execution)
                hit = snapshot is not None and self._results.restore(snapshot)
                job.metrics["result_cache_hit"] = hit
                if hit:
                    report(95)
            media = None if hit else getattr(self.runner, "parallel_vae", None)
            if media is not None and "input_prefetch" not in job.metrics:
                media.stats.update(encode_tiles=0, decode_tiles=0)
                media.stats.pop("streamed_frames", None)
                if self.execution.get("adaptive_vae"):
                    # Keep one width across all chunks of the same job.
                    before_resize = perf_counter()
                    media.select_width(
                        max(job.metrics["frame_buckets"]), job.row["size"]
                    )
                    job.metrics["vae_resize_s"] = perf_counter() - before_resize
            for index, row in enumerate(_model_rows(job.row)):
                if hit:
                    runs.append(
                        {
                            "conditioner_hit": False,
                            "reference_vae_hit": False,
                            "guide_vae_hit": False,
                            "guide_decode_hit": False,
                            "silence_hit": False,
                            "denoise": {
                                "profile": plan.denoise_profile,
                                "model_evaluations": 0,
                                "scheduler_steps": 0,
                            },
                        }
                    )
                    continue
                if (
                    media is not None
                    and self.execution.get("split_vae")
                    and (index or "input_prefetch" not in job.metrics)
                ):
                    before_encode = perf_counter()
                    media.prepare_encode()
                    job.metrics["vae_encode_setup_s"] = (
                        job.metrics.get("vae_encode_setup_s", 0)
                        + perf_counter()
                        - before_encode
                    )

                # Each H3 run reports 10..95. Map all runs onto one job's progress.
                def progress(percent, index=index):
                    report(10 + (85 * index + percent - 10) // count)

                if self.execution.get("trace_latents"):
                    from .trace import LatentTrace

                    self.runner.trace = LatentTrace()
                with torch.no_grad():
                    self._infer(row, job.request.seed, progress)
                runs.append(self._run_metrics())
                if not index and job.metrics.get("input_prefetch", {}).get(
                    "guide_used"
                ):
                    # A guide computed by this request is not a warm cache hit.
                    runs[-1].update(
                        guide_vae_hit=False,
                        guide_decode_hit=False,
                        guide_rgb_transfer_bytes=job.metrics["input_prefetch"][
                            "guide_bytes"
                        ],
                    )
                if self.execution.get("trace_latents"):
                    self.runner.trace.save(
                        Path(row["save_result_path"]).with_name("latents.json")
                    )
                    self.runner.trace = None
            torch.cuda.synchronize()
            if snapshot is not None and not hit:
                job.metrics["result_cache_stored"] = self._results.publish(
                    snapshot, job.row["size"]
                )
        except BaseException:
            # A failed prefetch can leave the two block slots out of phase.
            self._retire_after_failure()
            raise
        finally:
            if self.runner is not None:
                if getattr(self.runner, "ahead", None) is not None:
                    self.runner.ahead.close()
                self.runner.request_denoising = None
        job.metrics.update(
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            load_models_s=job.metrics.get("reload_s", loaded - start)
            if job.metrics["cold"]
            else 0.0,
            pipeline_s=perf_counter() - loaded,
            execution=plan.execution_stats(getattr(self.runner, "execution_stats", {})),
            adaln_enabled=bool(getattr(self.runner, "adaln_stats", {}).get("enabled")),
        )
        if media is not None:
            job.metrics["execution"]["vae_tiles"] = dict(media.stats)
        if not hit and self.execution.get("pipeline_cache_entries", 1) > 1:
            job.metrics["text_cache"] = self.runner.input_cache.text_stats()
        # Tracing belongs to the request loop. The reference runner has no
        # optimized execution hooks and therefore no runner-level trace flag.
        if self.execution.get("trace_latents"):
            job.metrics["execution"]["trace_latents"] = True
        if count == 1:
            job.metrics.update(runs[0])
            return

        # Multi-chunk jobs may mix 7- and 9-forward schedules. Keep each set of
        # indices, and count a job-level cache hit only if all chunks hit.
        job.metrics["chunk_metrics"] = runs
        for key in runs[0]:
            if key.endswith("_hit"):
                job.metrics[key] = all(run[key] for run in runs)
        for key in ("save_media_s", "guide_rgb_transfer_bytes"):
            if key in runs[0]:
                job.metrics[key] = sum(run.get(key) or 0 for run in runs)
        denoise = [run["denoise"] for run in runs]
        job.metrics["denoise"] = {"profile": denoise[0].get("profile")}
        for key in ("model_evaluations", "scheduler_steps"):
            if all(key in stats for stats in denoise):
                job.metrics["denoise"][key] = sum(stats[key] for stats in denoise)

    def _run_metrics(self):
        metrics = {
            "conditioner_hit": self.runner.conditioner_hit,
            "silence_hit": getattr(self.runner, "silence_hit", False),
            "reference_vae_hit": getattr(self.runner, "reference_vae_hit", False),
            "denoise": dict(getattr(self.runner, "denoise_stats", {})),
            "guide_vae_hit": getattr(self.runner, "guide_vae_hit", False),
            "guide_decode_hit": getattr(self.runner, "guide_decode_hit", False),
        }
        if self.execution.get("overlap_encoders"):
            metrics["encoder_overlap"] = self.runner.encoder_stats
        if self.execution.get("gpu_guide"):
            metrics["guide_rgb_transfer_bytes"] = self.runner.guide_rgb_transfer_bytes
        if getattr(self.runner, "save_media_s", None) is not None:
            metrics["save_media_s"] = self.runner.save_media_s
        return metrics

    def post(self, job):
        start = perf_counter()
        if (
            job.request.preserve_audio is not None
            or self.execution.get("parallel_post")
            or "chunks" in job.row
        ):
            from .media import parallel_post

            job.metrics["post_breakdown"] = parallel_post(job)
        else:
            self._post(job.out, job.out / "config.json", job.request.seed)
        end = perf_counter()
        job.metrics.update(
            post_s=end - start,
            total_s=end - job.start,
            total_excluding_load_s=end - job.start - job.metrics["load_models_s"],
        )
        write_json(job.out / "metrics.json", job.metrics)
        return job.metrics

    def run_to_post(self, request, job_id, report):
        """Return an isolated job after all access to the GPU worker has ended."""
        job = self.prepare(request, job_id)
        try:
            report(5)
            self.infer(job, report)
            return job
        finally:
            if getattr(self.runner, "ahead", None) is not None:
                self.runner.ahead.close()

    def run(self, request, job_id, report):
        return self.post(self.run_to_post(request, job_id, report))

    def close(self):
        self._results = None
        self._replica = None
        self.describer = None
        self.video_cache = None
        self._face = None
        if getattr(self, "_descriptions", None) is not None:
            self._descriptions.clear()
        self.launch = None
        # A CUDA error can surface again when closing the VAE graphs. Retire
        # the runner first so a subsequent request always loads fresh state.
        runner, self.runner = self.runner, None
        if runner is not None:
            try:
                runner.close()
            finally:
                del runner
                gc.collect()
