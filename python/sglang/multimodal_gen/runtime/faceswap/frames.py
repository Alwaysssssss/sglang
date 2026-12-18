# SPDX-License-Identifier: Apache-2.0
"""FaceSwap source lengths and the corresponding H3 inference buckets."""

from typing import Literal, get_args

FrameStrategy = Literal["pad_reflect", "chunk_pad_reflect", "truncate"]
FRAME_STRATEGIES = get_args(FrameStrategy)
DEFAULT_FRAME_STRATEGY: FrameStrategy = "pad_reflect"
BUCKETS = range(22, 363, 17)
MAX_FRAMES = BUCKETS[-1]


def validate_frames(num_frames: int | str, strategy: FrameStrategy) -> None:
    if strategy not in FRAME_STRATEGIES:
        raise ValueError(f"frame_strategy must be one of {', '.join(FRAME_STRATEGIES)}")
    if num_frames == "auto":
        return
    if type(num_frames) is not int or num_frames < 1:
        raise ValueError("num_frames must be auto or a positive integer")
    if strategy == "pad_reflect" and num_frames > MAX_FRAMES:
        raise ValueError(
            f"pad_reflect supports at most {MAX_FRAMES} frames. "
            'Use frame_strategy="chunk_pad_reflect" to process longer videos.'
        )
    if strategy == "truncate" and num_frames not in BUCKETS:
        raise ValueError("num_frames must be auto or 17k+5 in [22, 362]")


def source_length(
    available: int, num_frames: int | str, strategy: FrameStrategy
) -> int:
    """Return the number of real frames to keep, before any guide padding."""
    validate_frames(num_frames, strategy)
    if isinstance(num_frames, int):
        n = num_frames
    else:
        n = available
        if strategy == "truncate":
            # Preserve the original rejection of out-of-range aligned lengths.
            n -= (n - 5) % 17
        validate_frames(n, strategy)
    if n > available:
        raise ValueError(f"Cannot use {n} H3 frames from {available} source frames")
    return n


def frame_buckets(n: int) -> list[int]:
    """Plan buckets for an already validated source length."""
    if n < 1:
        raise ValueError("Expected at least one source frame")
    full, tail = divmod(n, MAX_FRAMES)
    buckets = [MAX_FRAMES] * full
    if tail:
        buckets.append(next(size for size in BUCKETS if size >= tail))
    return buckets


def reflect_frames(frames, bucket):
    """Reflect indices within this chunk, including repeated bounces on short clips."""
    import numpy as np

    n = len(frames)
    if n == bucket:
        return frames
    indices = np.pad(np.arange(n), (0, bucket - n), mode="reflect" if n > 1 else "edge")
    return frames[indices]
