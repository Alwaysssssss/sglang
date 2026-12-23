# SPDX-License-Identifier: Apache-2.0
"""An optional CUDA copy of the single-device Qwen face describer."""

import copy
import gc
import logging
from itertools import chain

from .frames import frame_buckets


def _cuda_copy(describer):
    """Copy module structure without allocating a second host set of weights."""
    import torch

    model = describer.model
    if model.training:
        raise ValueError("Expected an inference-only face describer")
    # Tensor aliases (including tied embeddings) must survive the deep copy.
    # Include non-persistent buffers omitted from state_dict, e.g. RoPE tables.
    memo = {}
    for tensor in chain(model.parameters(), model.buffers()):
        if tensor.device.type != "cpu":
            raise ValueError("Expected CPU face describer weights")
        if id(tensor) not in memo:
            value = tensor.detach().to("cuda:0")
            if isinstance(tensor, torch.nn.Parameter):
                value = torch.nn.Parameter(value, requires_grad=False)
            memo[id(tensor)] = value
    replica = copy.copy(describer)
    replica.model = copy.deepcopy(model, memo)
    return replica


def _fits(frames, free_bytes):
    # Leave space for H3 activations, conditioning and resident blocks. Check
    # after uploading the replica so the budget already excludes Qwen weights.
    if not frames or frames > 90:
        return False
    bucket = frame_buckets(frames)[0]
    return free_bytes >= (14 << 30) + bucket * (96 << 20)


class DescriberReplica:
    """Owned by the serial model worker, independently of the description LRU."""

    def __init__(self):
        self.device_copy = None
        self.disabled = False
        self.frames = None
        self.stats = {}

    def _release(self):
        import torch

        self.device_copy = None
        gc.collect()
        torch.cuda.empty_cache()

    def select(self, frames, *, generating=False):
        """Recheck even on a text cache hit before an unrelated long request."""
        import torch

        self.stats = {"reused": False, "resident": False}
        self.frames = frames
        # A new portrait can still use the resident copy once for a long
        # clip. The generation path releases it before handing off to H3.
        if self.device_copy is not None and not generating:
            if (
                frames
                and frames <= 90
                and not _fits(frames, torch.cuda.mem_get_info(0)[0])
            ):
                torch.cuda.empty_cache()
            if _fits(frames, torch.cuda.mem_get_info(0)[0]):
                self.stats["resident"] = True
            else:
                self._release()

    def generate(self, host, image, seed):
        """Return None for the original transfer path if cloning isn't supported."""
        import torch

        if self.disabled:
            self.stats["fallback"] = "unsupported"
            return None
        if self.device_copy is None:
            try:
                self.device_copy = _cuda_copy(host)
            except torch.cuda.OutOfMemoryError:
                self.stats["fallback"] = "cuda_oom"
            except Exception:
                logging.getLogger(__name__).warning(
                    "Cannot replicate Qwen. Falling back to module transfers.",
                    exc_info=True,
                )
                self.disabled = True
                self.stats["fallback"] = "unsupported"
            if self.device_copy is None:
                self._release()
                return None
        else:
            self.stats["reused"] = True
        try:
            result = self.device_copy(image, seed)
        except BaseException:
            self._release()
            raise
        torch.cuda.empty_cache()
        self.stats["resident"] = _fits(self.frames, torch.cuda.mem_get_info(0)[0])
        if not self.stats["resident"]:
            self._release()
        return result
