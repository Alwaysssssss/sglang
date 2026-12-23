# SPDX-License-Identifier: Apache-2.0
"""Request-local H3 Qwen3-VL work that can precede the 4B description."""

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter

import torch

from .conditioner import PeerLayer, PeerSlots
from .pipeline import image_key

logger = logging.getLogger(__name__)
_GIB = 1 << 30
# Account for guide tiles, peer activations and allocator fragmentation in
# addition to the VAE replicas and graphs already allocated by the runner.
_RESERVE = 3 * _GIB


def _stream(runner, rank):
    streams = vars(runner).setdefault("_vl_streams", {})
    if rank not in streams:
        streams[rank] = torch.cuda.Stream(device=rank)
    return streams[rank]


def _vision(runner, encoder, padded, rank):
    from lightx2v.models.networks.minimax_h3.packing_ref2av import (
        DEFAULT_REFERENCE_IMAGE_RESIZE_MODE,
        prepare_reference_image,
        resolve_reference_image_size,
    )

    image = runner._load_rgb_image(padded)
    height, width = resolve_reference_image_size(
        *image.size,
        target_width=padded.width,
        target_height=padded.height,
        mode=runner.config.get(
            "reference_image_resize_mode", DEFAULT_REFERENCE_IMAGE_RESIZE_MODE
        ),
    )
    inputs = encoder.processor.image_processor(
        images=[prepare_reference_image(image, height, width)], return_tensors="pt"
    )
    pixels, grid = inputs["pixel_values"], inputs["image_grid_thw"]
    tower = encoder.vision_encoder
    dtype = next(tower.parameters()).dtype
    # Functional execution keeps the host checkpoint in place on both
    # success and failure, and avoids an extra full-tower copy back to CPU.
    state = {
        name: value.to(rank, non_blocking=True)
        for entries in (tower.named_parameters(), tower.named_buffers())
        for name, value in entries
    }
    features, deepstack = torch.func.functional_call(
        tower, state, (pixels.to(rank, dtype), grid.to(rank)), strict=True
    )
    return pixels, grid, features.cpu(), [x.cpu() for x in deepstack]


def _stage_vision(runner, plan, padded, rank, free):
    cache = getattr(runner, "input_cache", None)
    if runner.execution.get("no_cache"):
        cache = None
    if cache is not None:
        key = image_key(padded)
        plan.vision = cache.get("vision", key)
    plan.stats["vision_cache_hit"] = plan.vision is not None
    if plan.vision is not None:
        return

    size = sum(t.nbytes for t in plan.encoder.vision_encoder.parameters())
    if free <= _RESERVE + size + _GIB // 2:
        return
    with torch.cuda.device(rank), torch.cuda.stream(_stream(runner, rank)):
        plan.vision = _vision(runner, plan.encoder, padded, rank)
    plan.stats["vision_device"] = rank
    if cache is not None:
        cache.put("vision", key, plan.vision)


def _vision_result(encoder, vision, ids, pixels, grid, video, video_grid):
    # Always let the release processor build the real prompt, IDs, tags,
    # reference presentation and rotary positions after description finishes.
    expected_pixels, expected_grid, features, deepstack = vision
    if (
        video is not None
        or video_grid is not None
        or pixels is None
        or grid is None
        or pixels.dtype != expected_pixels.dtype
        or not torch.equal(grid, expected_grid)
        or not torch.equal(pixels, expected_pixels)
    ):
        return None
    token = encoder.tokenizer.convert_tokens_to_ids
    mask = ids == token("<|image_pad|>")
    if int(mask.sum()) != len(features) or (ids == token("<|video_pad|>")).any():
        return None
    return mask.cpu(), features, deepstack


def _placements(budgets, layer_bytes, limit):
    """Fill a prefix in logical order, always choosing the most headroom."""
    remaining = dict(budgets)
    for index in range(limit):
        rank = max(remaining, key=remaining.get)
        if remaining[rank] < layer_bytes:
            break
        remaining[rank] -= layer_bytes
        yield index, rank


@dataclass
class VLPlan:
    encoder: object
    vision: tuple | None = None
    layers: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)

    def clear(self):
        self.layers.clear()
        self.vision = None


@torch.no_grad()
def prefetch(runner, padded):
    """Run on the prepare worker after graph capture, before H3 encoding."""
    opts = runner.execution
    degree = opts.get("dit_tp", 1) * opts.get("dit_sp", 1)
    if not opts.get("prefetch_vl") or degree < 2 or runner.reference:
        return None
    encoder = runner.text_encoders[0]
    backbone = encoder.text_encoder
    tower = encoder.vision_encoder
    if (
        not encoder.block_offload
        or encoder.tensor_parallel
        or encoder.release_block_offload_buffers
        or encoder.config.get("text_encoder_quantized")
        or backbone is None
        or backbone.offload_manager is None
        or tower is None
        or tower.training
        or encoder.processor is None
    ):
        return None
    start = perf_counter()
    plan = VLPlan(encoder)
    plan.stats.update(vision_hit=False, layer_bytes=0, layers_by_device=[0] * degree)
    try:
        peers = range(1, degree)
        free = {rank: torch.cuda.mem_get_info(rank)[0] for rank in peers}
        rank = max(free, key=free.get)
        _stage_vision(runner, plan, padded, rank, free[rank])
        plan.stats["vision_s"] = perf_counter() - start

        # The tower's transient allocations are now reusable on the same
        # stream. The primary stays available for the independent 4B model.
        limit = min(opts.get("vl_prefetch_layers", 8), backbone.num_layers)
        layer_bytes = sum(t.nbytes for t in backbone.layers[0].state_dict().values())
        budgets = {rank: value - _RESERVE for rank, value in free.items()}
        for index, rank in _placements(budgets, layer_bytes, limit):
            stream = _stream(runner, rank)
            try:
                with torch.cuda.device(rank), torch.cuda.stream(stream):
                    layer = PeerLayer(backbone, index, stream)
            except torch.cuda.OutOfMemoryError:
                # An early guide can grow between the estimate and the copy.
                # Continue with the completed vision work and native layers.
                plan.layers.clear()
                plan.stats.update(
                    layer_fallback="cuda_oom",
                    layer_bytes=0,
                    layers_by_device=[0] * degree,
                )
                break
            plan.layers[index] = layer
            plan.stats["layer_bytes"] += layer.nbytes
            plan.stats["layers_by_device"][rank] += 1
        for stream in {layer.stream for layer in plan.layers.values()}:
            stream.synchronize()
    except Exception as exc:
        # No live model slots have been modified. Let native conditioning
        # handle unsupported layouts and recoverable allocation failures.
        logger.warning("H3 VL prefetch skipped (%s)", exc)
        plan.clear()
        return None
    if not plan.layers and plan.vision is None:
        return None
    plan.stats["prefetch_s"] = perf_counter() - start
    return plan


@contextmanager
def activate(runner):
    """Install request-local hooks only around the actual H3 text call."""
    plan = getattr(runner, "vl_plan", None)
    if plan is None or runner.text_encoders[0] is not plan.encoder:
        yield
        return
    encoder = plan.encoder
    backbone = encoder.text_encoder
    native = backbone.offload_manager
    encode = encoder._encode_vision
    original = vars(encoder).get("_encode_vision")

    def reuse(*args):
        result = _vision_result(encoder, plan.vision, *args)
        plan.stats["vision_hit"] = result is not None
        return result if result is not None else encode(*args)

    try:
        if plan.vision is not None:
            encoder._encode_vision = reuse
        if plan.layers:
            backbone.offload_manager = PeerSlots(native, plan.layers)
        yield
    except torch.cuda.OutOfMemoryError:
        # A serial retry by the runner must use only the native slots.
        plan.clear()
        raise
    finally:
        backbone.offload_manager = native
        if original is None:
            vars(encoder).pop("_encode_vision", None)
        else:
            encoder._encode_vision = original


def discard(runner):
    plan = getattr(runner, "vl_plan", None)
    if plan is not None:
        runner.vl_plan = None
        plan.clear()
