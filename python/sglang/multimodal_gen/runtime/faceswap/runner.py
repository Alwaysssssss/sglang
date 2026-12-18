# SPDX-License-Identifier: Apache-2.0
"""The image supplies H3 weights, the exact guide packer and the L40S kernels."""

import gc
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from time import perf_counter

import torch
from lightx2v.common import ops  # noqa: F401 - register image kernels before runner import
from lightx2v.models.networks.minimax_h3.packing import (
    CONDITION_AUDIO_TIMESTEP,
    KEYFRAME_NOISE_AUG,
    audio_latent_num_frames,
)
from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
from lightx2v.utils.profiler import ProfilingContext4DebugL2, no_sync_profiling
from lightx2v.utils.set_config import build_startup_config

from .pipeline import image_key
from .sampling import denoise, prepare_schedule


@torch.no_grad()
def build_silence_cache(audio_vae):
    """Encode each complete waveform. Padding near the right edge depends on length."""
    cache = {}
    # Match run_request's seed_all() settings without changing any RNG state.
    with torch.backends.cudnn.flags(
        enabled=torch.backends.cudnn.enabled,
        benchmark=False,
        deterministic=True,
        allow_tf32=torch.backends.cudnn.allow_tf32,
    ):
        for frames in range(22, 363, 17):
            n = audio_latent_num_frames(frames)
            wave = torch.zeros(
                2, n * audio_vae.hop_length, dtype=torch.float32, device="cpu"
            )
            cache[frames] = audio_vae.encode(wave)[..., :n].contiguous()
    return cache


class FaceSwapRunner(MiniMaxH3Runner):
    def __init__(self, config, reference):
        super().__init__(config)
        self.reference = reference
        self.conditions = None
        self.cached_key = None
        self.cached_tensors = {}
        self.conditioner_hit = False
        self.silence = {}
        self.trace = None
        self.execution = {}
        self.request_denoising = None
        self.execution_stats = {}
        self.denoise_stats = {}
        self.guide_latent = None
        self.guide_decode_hit = False
        self._guide_source = None
        self.guide_vae_hit = False
        self.silence_hit = False
        self.reference_latent = None
        self.reference_vae_hit = False
        self.encoder_stats = {}
        self.guide_rgb_transfer_bytes = None
        self._guide_pool = None
        self._guide_stream = None
        self.parallel_dit = None

    def _stop_guide_worker(self):
        if self._guide_pool is not None:
            self._guide_pool.shutdown(wait=True)
            self._guide_pool = self._guide_stream = None

    def close(self):
        self._stop_guide_worker()
        self.parallel_dit = None
        super().close()

    def process_images_after_vae_decoder(self):
        # Include conversion and host transfer as well as PyAV encoding and mux.
        start = perf_counter()
        result = super().process_images_after_vae_decoder()
        self.save_media_s = perf_counter() - start
        return result

    def load_transformer(self):
        if self.execution.get("pin_before_merge"):
            from .loading import load_pinned

            return load_pinned(self.config, self.init_device)
        return super().load_transformer()

    def load_text_encoder(self):
        encoders = super().load_text_encoder()
        if self.execution.get("stage_conditioner"):
            from .conditioner import stage_layers

            self.staging_bytes = stage_layers(encoders[0])
        return encoders

    def precompute(self):
        prepare_schedule(self.scheduler, KEYFRAME_NOISE_AUG, CONDITION_AUDIO_TIMESTEP)
        start = perf_counter()
        self.silence = build_silence_cache(self.audio_vae)
        return {
            "silence_s": perf_counter() - start,
            "silence_frames": list(self.silence),
            "silence_bytes": sum(t.nbytes for t in self.silence.values()),
            "schedule_steps": self.scheduler.infer_steps,
        }

    def precompute_guide(self, row, seed):
        """Encode only the published clean guide. Leave the sampler untouched."""
        self.input_info = self.prepare_request(
            {
                "task": "ref2av",
                "image_path": row["image_path"],
                "prompt": self.cached_key[0],
                "guide_video_path": row["guide_video_path"],
                "guide_audio": "silence",
                "num_frames": row["num_frames"],
                "size": row["size"],
                "seed": seed,
            }
        )
        try:
            self._resolve_request_geometry()
            self._encode_guides(self._prepare_guides())
        finally:
            self.clear_warmup_state()

    def _run_input_encoder_local_h3(self):
        if not self.execution.get("overlap_encoders"):
            return super()._run_input_encoder_local_h3()
        self.encoder_stats = {"enabled": False}
        if (
            not self.reference
            and self.input_info.task == "ref2av"
            and self.loaded_transformer_partition == "transformer_ref"
            and self.input_info.guide_video_path
            and self.input_info.guide_audio == "silence"
        ):
            try:
                return self._overlap_input_encoders()
            except torch.cuda.OutOfMemoryError:
                self.encoder_stats = {"enabled": False, "fallback": "cuda_oom"}
            # A failed Future can retain its own traceback and VAE tensors.
            # Break that cycle before retrying the native serial schedule.
            self._stop_guide_worker()
            self.clear_conditioning_state()
            self._guide_source = None
            # A completed branch may have populated a cache before its peer
            # failed. Retry from the original inputs with a clean working set.
            if not self.execution.get("no_cache"):
                self.guide_latent = self.reference_latent = self.cached_key = None
                self.cached_tensors = {}
                if self.conditions:
                    self.conditions.refined = None
            gc.collect()
            torch.cuda.empty_cache()
        return super()._run_input_encoder_local_h3()

    @ProfilingContext4DebugL2("Run Input Encoder")
    def _overlap_input_encoders(self):
        """Qwen reads references only. Guide decoding and the VAE are independent."""
        self.clear_conditioning_state()
        self._resolve_request_geometry()
        self.prepared_references = self._prepare_references()
        # A warm portrait has no Qwen work to hide. Keep this request on the
        # caller stream, including the compressed-guide and VAE hit paths.
        if (
            not self.execution.get("no_cache")
            and self.cached_key is not None
            and self.cached_key
            == self._conditioner_key(self.input_info, self.prepared_references)
        ):
            self.encoder_stats["conditioner_hit"] = True
            self.prepared_guides = self._prepare_guides()
            text = self._cached_conditioner()
            video, audio = self._encode_guides(self.prepared_guides)
            return self._finish_input_encoding(text, video, audio)

        text, video, audio = self._encode_in_parallel()
        start = perf_counter()
        result = self._finish_input_encoding(text, video, audio)
        self.encoder_stats["reference_and_cleanup_s"] = perf_counter() - start
        return result

    def _encode_in_parallel(self):
        caller = torch.cuda.current_stream()
        # One serial runner owns a dedicated thread and stream. Recreating
        # them for each request repeats first-use cuDNN setup and allocation.
        if self._guide_pool is None:
            self._guide_stream = torch.cuda.Stream(device=caller.device)
            self._guide_pool = ThreadPoolExecutor(max_workers=1)
        aux = self._guide_stream
        aux.wait_stream(caller)

        def guide_task():
            # Grad mode, CUDA streams and LightX2V's profiler are thread-local.
            with (
                torch.cuda.device(aux.device),
                torch.cuda.stream(aux),
                torch.no_grad(),
                no_sync_profiling(),
            ):
                begin = perf_counter()
                try:
                    guides = self._prepare_guides()
                    video, audio = self._encode_guides(guides)
                finally:
                    aux.synchronize()
                return guides, video, audio, perf_counter() - begin

        start = perf_counter()
        try:
            future = self._guide_pool.submit(guide_task)
            with no_sync_profiling():
                begin = perf_counter()
                try:
                    text = self.run_text_encoder(
                        self.input_info, references=self.prepared_references
                    )
                finally:
                    caller.synchronize()
                text_s = perf_counter() - begin
            self.prepared_guides, video, audio, guide_s = future.result()
        except BaseException:
            # Even if Qwen failed first, finish all VAE work before clearing
            # conditioning state, retrying serially or releasing model weights.
            self._stop_guide_worker()
            raise
        self.encoder_stats = {
            "enabled": True,
            "text_s": text_s,
            "guide_decode_vae_s": guide_s,
            "parallel_wall_s": perf_counter() - start,
        }
        return text, video, audio

    def _finish_input_encoding(self, text, video, audio):
        # The image VAE mutates the references read by Qwen and shares weights
        # with the guide VAE. Keep that part serial and preserve packed row order.
        ref_video, ref_audio = self._encode_references(self.prepared_references)
        self.condition_video_latents = video + ref_video
        self.condition_audio_latents = audio + ref_audio
        if text["text_token_tags"].ndim != 1:
            raise ValueError(
                "MiniMax-H3 conditioner token tags must be one-dimensional"
            )
        self.maybe_empty_cache()
        return {"text_encoder_output": text}

    def _prepare_guides(self):
        # The worker owns the published guide.mp4. Identical bytes and the
        # same decode parameters imply identical RGB, even across job paths.
        self.guide_decode_hit = False
        self._guide_source = None
        info = self.input_info
        if not (
            self.execution.get("reuse_conditions")
            and self.execution.get("cache_guide")
            and not self.reference
            and info.guide_video_path
            and info.guide_audio == "silence"
            and not getattr(info, "guide_frame_idx", 0)
            and self.request_num_frames in self.silence
        ):
            return super()._prepare_guides()
        from pathlib import Path

        from lightx2v.models.networks.minimax_h3.packing_ref2av import (
            MiniMaxH3PreparedGuide,
        )

        from .prepare import _check_version, _digest, _version

        path = Path(info.guide_video_path)
        version = _version(path)
        digest = _digest(path, version, 128 << 20)
        if digest is None:
            return super()._prepare_guides()
        key = (
            "guide.mp4",
            digest,
            self.request_width,
            self.request_height,
            self.request_num_frames,
        )
        if self.guide_latent is not None and self.guide_latent[0] == key:
            guides = [
                MiniMaxH3PreparedGuide(
                    num_audio_latents=audio_latent_num_frames(self.request_num_frames)
                )
            ]
            self.guide_decode_hit = True
        else:
            guides = super()._prepare_guides()
        _check_version(path, version, "Encoded guide")
        if len(guides) == 1:
            self._guide_source = (guides[0], key)
        return guides

    def _encode_guide_pixels(self, guides):
        if (
            not self.reference
            and self.execution.get("gpu_guide")
            and self.execution_stats.get("gpu_guide")
            and self.input_info.guide_audio == "silence"
        ):
            from .guide import try_encode_guide

            encoded = try_encode_guide(guides, self.video_vae, self.audio_vae)
            if encoded is not None:
                video, audio, self.guide_rgb_transfer_bytes = encoded
                return video, audio
        return super()._encode_guides(guides)

    def _encode_guides(self, guides):
        self.silence_hit = False
        self.guide_vae_hit = False
        self.guide_rgb_transfer_bytes = None
        if (
            self.reference
            or self.execution.get("no_cache")
            or not guides
            or len(guides) != 1
            or self.input_info.guide_audio != "silence"
        ):
            return self._encode_guide_pixels(guides)
        guide = guides[0]
        source = getattr(self, "_guide_source", None)
        self._guide_source = None
        key = source[1] if source is not None and source[0] is guide else None
        cached = self.silence.get(self.request_num_frames)
        if (
            cached is None
            or guide.frame_index != 0
            or (guide.waveform is None and not (key and self.guide_decode_hit))
            or guide.num_audio_latents
            != audio_latent_num_frames(self.request_num_frames)
        ):
            return self._encode_guide_pixels(guides)
        # The image's video encoder still owns guide layout and frame cleanup.
        # Its no-waveform path clears the audio length, so restore that below.
        guide.waveform = None
        if key is None and self.execution.get("cache_guide"):
            import hashlib

            # The image's encode_condition samples a private seed-42 posterior.
            # Key the decoded, resized RGB array before any scheduler noise.
            frames = guide.frames
            key = (
                frames.shape,
                frames.dtype.str,
                hashlib.sha256(
                    memoryview(frames)
                    if frames.flags.c_contiguous
                    else frames.tobytes()
                ).digest(),
            )
        if (
            key is not None
            and self.guide_latent is not None
            and key == self.guide_latent[0]
        ):
            latent = self.guide_latent[1].clone()
            guide.num_latent_frames, guide.latent_height, guide.latent_width = (
                latent.shape[2:]
            )
            guide.frames = None
            video = [latent]
            self.guide_vae_hit = True
        else:
            video, _ = self._encode_guide_pixels(guides)
            if key is not None:
                self.guide_latent = (key, video[0].clone())
        guide.num_audio_latents = cached.shape[-1]
        self.silence_hit = True
        return video, [cached.clone()]

    def _encode_references(self, references):
        self.reference_vae_hit = False
        if (
            self.reference
            or self.execution.get("no_cache")
            or not references
            or len(references) != 1
            or references[0].kind != "image"
            or references[0].has_audio
        ):
            return super()._encode_references(references)
        ref = references[0]
        # encode_condition uses a private fixed-seed generator. Cache only
        # its unperturbed output, before scheduler.prepare draws request noise.
        key = image_key(ref.image)
        if self.reference_latent is not None and self.reference_latent[0] == key:
            latent = self.reference_latent[1].clone()
            ref.num_latent_frames, ref.latent_height, ref.latent_width = latent.shape[
                2:
            ]
            self.reference_vae_hit = True
            return [latent], []
        video, audio = super()._encode_references(references)
        self.reference_latent = (key, video[0].clone())
        return video, audio

    def _maybe_freeze_gc(self):
        # Freezing a server's object graph would keep retired CUDA runners alive.
        pass

    def precompute_head(self, padded, prompt, seed):
        """Populate only image-dependent caches. No guide or target noise."""
        from lightx2v.utils.utils import seed_all

        frames = self.execution.get("precompute_frames")
        seed_all(seed)
        self.input_info = self.prepare_request(
            {
                "task": "ref2av",
                "image_path": padded,
                "prompt": prompt,
                "size": [padded.height, padded.width],
                "num_frames": frames or 22,
                "seed": seed,
            }
        )
        try:
            self._resolve_request_geometry()
            refs = self._prepare_references()
            output = self.run_text_encoder(self.input_info, references=refs)
            self._encode_references(refs)
            if self.conditions and frames:
                self.execution_stats["warm_layout"] = self.conditions.warm(
                    self, output["text_token_tags"], refs
                )
        finally:
            self.clear_warmup_state()

    def _conditioner_key(self, input_info, references):
        if (
            self.reference
            or self.execution.get("no_cache")
            or not references
            or len(references) != 1
            or references[0].kind != "image"
        ):
            return None
        # One entry, scoped to these exact model weights. Guides never enter
        # Qwen's presentation. Hash the actual post-resize RGB, never its path.
        return input_info.prompt, image_key(references[0].image)

    def _cached_conditioner(self):
        self.conditioner_hit = True
        result = {
            name: tensor.to(device, copy=True)
            for name, (tensor, device) in self.cached_tensors.items()
        }
        if self.conditions:
            result["faceswap_refined"] = self.conditions.refined
        return result

    def run_text_encoder(self, input_info, keyframes=None, references=None):
        self.conditioner_hit = False
        key = None if keyframes else self._conditioner_key(input_info, references)
        if key is None:
            return super().run_text_encoder(input_info, keyframes, references)
        if key == self.cached_key:
            return self._cached_conditioner()
        result = super().run_text_encoder(input_info, keyframes, references)
        cached = {
            name: (tensor.detach().to("cpu", copy=True), tensor.device)
            for name, tensor in result.items()
        }
        if self.conditions:
            result["faceswap_refined"] = self.conditions.refine(
                self.model, result["prompt_embeds"]
            )
        self.cached_tensors = cached
        self.cached_key = key
        return result

    def run_segment(self, segment_idx=0):
        if self.reference:
            observe = (
                self.trace.observe_reference(self.scheduler)
                if self.trace
                else nullcontext()
            )
            with observe:
                return super().run_segment(segment_idx)
        if self.parallel_dit is not None:
            return self.parallel_dit.denoise(
                self, KEYFRAME_NOISE_AUG, CONDITION_AUDIO_TIMESTEP
            )
        from .offload import prepare_residency

        self.denoise_stats = prepare_residency(self)
        scope = nullcontext({"enabled": False})
        if self.execution.get("no_cache") and self.execution.get(
            "target_only_last_block"
        ):
            from .invariants import online_attention

            scope = online_attention(self.model)
        elif self.execution.get("reuse_invariants"):
            from .invariants import reuse_invariants

            scope = reuse_invariants(
                self.model,
                self.conditions,
                self.inputs["text_encoder_output"] if self.conditions else None,
            )
        projections = nullcontext()
        if self.execution.get("bf16_gemm"):
            from .gemm import projection_scope

            projections = projection_scope(self)
        elif self.execution.get("adaptive_ffn"):
            from .placement import adaptive_ffn

            projections = adaptive_ffn(self)
        with projections, scope as counts:
            self.denoise_stats["invariants"] = counts
            return denoise(self, KEYFRAME_NOISE_AUG, CONDITION_AUDIO_TIMESTEP)


def load_runner(
    model_path, recipe, reference, *, preload=False, adaln=False, execution=None
):
    config = build_startup_config(
        {
            "model_cls": "minimax_h3",
            "model_variant": "ref2av",
            "task": "ref2av",
            "model_path": str(model_path),
            **deepcopy(recipe),
        }
    )
    config["video_codec_options"] = {"crf": "12"}
    if config["parallel"] or config.get("dit_quantized"):
        raise ValueError("Expected single-device, unquantized H3")
    torch.set_grad_enabled(False)
    context = nullcontext({})
    if preload and not reference:
        config["dit_prepost_resident"] = True
        if adaln and not (execution or {}).get("no_cache"):
            from .adaln import precompute_adaln

            context = precompute_adaln(config)
    with context as stats:
        runner = FaceSwapRunner(config, reference)
        if not reference and execution:
            runner.execution = execution
        runner.init_modules()
    runner.adaln_stats = stats
    if not reference and execution:
        from .offload import _install_optional, configure_execution

        tp, sp = execution.get("dit_tp", 1), execution.get("dit_sp", 1)
        if tp * sp > 1:
            from .parallel import ParallelDiT

            runner.parallel_dit = ParallelDiT(
                runner.model,
                tp,
                sp,
                transport=execution.get("dit_sp_transport", "torch"),
                algorithm=execution.get("dit_sp_algorithm", "ulysses"),
            )
            if preload:
                runner.parallel_dit.preload()
            runner.execution_stats = dict(execution)
        else:
            runner.execution_stats = configure_execution(runner.model, execution)
        if execution.get("exact_vae_encoder") or execution.get("fused_vae_encoder"):
            encoder = _install_optional(
                runner.video_vae,
                "vae_encoder",
                fused=execution.get("fused_vae_encoder", False),
            )
            runner.execution_stats["exact_vae_encoder"] = encoder
            if execution.get("fused_vae_encoder"):
                runner.execution_stats["fused_vae_encoder"] = bool(
                    encoder and encoder.get("resnet")
                )
        if execution.get("fused_vae_decoder"):
            runner.execution_stats["fused_vae_decoder"] = _install_optional(
                runner.video_vae, "vae_decoder"
            )
        if execution.get("gpu_guide"):
            from .guide import exact_rgb_supported

            runner.execution_stats["gpu_guide"] = (
                runner.video_vae.sensitive_layer_dtype == torch.float32
                and exact_rgb_supported(torch.cuda.current_stream().device)
            )
        if hasattr(runner.model, "pin_stats"):
            runner.execution_stats["pinned_load"] = runner.model.pin_stats
        if execution.get("stage_conditioner"):
            runner.execution_stats["conditioner_staging_bytes"] = runner.staging_bytes
        if execution.get("reuse_conditions"):
            from .conditions import ConditionTables

            if (
                not runner.model.prepost_resident
                or not runner.model._faceswap_invariants
            ):
                raise ValueError(
                    "Condition reuse requires resident, fixed H3 input weights"
                )
            runner.conditions = ConditionTables(execution)
            runner.execution_stats["vae_rope"] = runner.conditions.install_decoder(
                runner.video_vae
            )
    return runner
