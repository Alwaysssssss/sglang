# SPDX-License-Identifier: Apache-2.0
"""Temporal unions for the binary mask of a single erase batch."""

import torch


@torch.no_grad()
def stabilize_mask_(
    mask: torch.Tensor, *, overlap: int, length: int, union: bool, shape: bool
) -> None:
    """Update valid NCHW frames in place, leaving context and tail padding intact."""
    start = max(0, overlap)
    valid = mask[start : start + max(0, length)]
    if valid.size(0) <= 1:
        return

    # The batch union takes precedence when both options are requested.
    if union:
        valid.copy_(valid.amax(dim=0, keepdim=True))
    elif shape:
        # Read every neighbor from the original mask so the union spreads
        # at most two frames in either direction. Clipped windows give the
        # same maximum as replicating the boundary frames.
        out = valid.clone()
        for offset in (1, 2):
            torch.maximum(out[offset:], valid[:-offset], out=out[offset:])
            torch.maximum(out[:-offset], valid[offset:], out=out[:-offset])
        valid.copy_(out > 0)
