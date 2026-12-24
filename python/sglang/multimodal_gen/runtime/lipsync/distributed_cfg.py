import logging

log = logging.getLogger(__name__)


class DistributedCFG:
    """One request's CFG dispatch on SGLang's three worker ranks."""

    def __init__(self, model_fn, device, cpu_group):
        import torch.distributed as dist

        self.model_fn = model_fn
        self.device = device
        self.cpu_group = cpu_group
        self.rank = dist.get_rank()
        self.condition_sources = None
        self.conditions = None
        self.steps = 0

    def _command(self, command):
        import torch.distributed as dist

        message = [command]
        dist.broadcast_object_list(message, src=0, group=self.cpu_group)
        return message[0]

    def __call__(self, **inputs):
        import torch

        from sglang.multimodal_gen.runtime.lipsync.parallel_cfg import (
            CFG_INPUTS,
            split_cfg_conditions,
        )

        sources = tuple(inputs[key] for key in CFG_INPUTS)
        tensors = {key: inputs[key] for key in ("latents", "timestep")}
        new_window = self.condition_sources is None or any(
            before is not after
            for before, after in zip(self.condition_sources, sources)
        )
        if new_window:
            split_cfg_conditions(inputs)
            tensors.update(zip(CFG_INPUTS, sources))
        options = {
            key: inputs[key]
            for key in (
                "use_motion_latents",
                "motion_latents_num_frames",
                "rope_precision",
                "rope_real",
            )
            if key in inputs
        }
        # Allocate writable collective buffers even when infer_clip is in inference mode.
        with torch.inference_mode(False):
            tensors = {
                key: tensor.clone(memory_format=torch.contiguous_format)
                for key, tensor in tensors.items()
            }
            specs = {
                key: (tuple(tensor.shape), tensor.dtype)
                for key, tensor in tensors.items()
            }
            self._command((specs, options))
            predictions, error = self._step(options, tensors, inputs["dit"])
        if error == "gpu_out_of_memory":
            raise torch.cuda.OutOfMemoryError(error)
        if error:
            raise RuntimeError(error)
        self.condition_sources = sources
        return predictions

    def _step(self, options, tensors, dit):
        import torch
        import torch.distributed as dist

        from sglang.multimodal_gen.runtime.lipsync.parallel_cfg import CFG_INPUTS

        for tensor in tensors.values():
            dist.broadcast(tensor, src=0)
        prediction, error = None, None
        try:
            if "ref_latents" in tensors:
                self.conditions = {
                    key: tensors.pop(key)[self.rank : self.rank + 1].clone()
                    for key in CFG_INPUTS
                }
            with torch.inference_mode():
                prediction = self.model_fn(
                    dit=dit, **tensors, **self.conditions, **options
                )
            prediction = prediction.contiguous()
            if prediction.shape != tensors["latents"].shape:
                raise RuntimeError(
                    f"Unexpected CFG prediction shape: {prediction.shape}"
                )
        except Exception as exc:
            log.exception("X-Dub CFG rank %d failed", self.rank)
            error = (
                "gpu_out_of_memory"
                if isinstance(exc, torch.cuda.OutOfMemoryError)
                else f"X-Dub CFG rank {self.rank} failed: {exc}"
            )

        # Exchange status before prediction tensors, so a failed branch cannot strand its peers.
        status = [None] * 3
        dist.all_gather_object(
            status, (error, None if error else prediction.dtype), group=self.cpu_group
        )
        for branch_error, _ in status:
            if branch_error:
                return None, branch_error
        if any(dtype != prediction.dtype for _, dtype in status):
            return None, "X-Dub CFG prediction dtypes differ between ranks"
        gathered = [torch.empty_like(prediction) for _ in status]
        dist.all_gather(gathered, prediction)
        self.steps += 1
        return (torch.cat(gathered, dim=0) if self.rank == 0 else None), None

    def serve(self, dit):
        import torch

        with torch.inference_mode(False):
            while (command := self._command(None)) is not None:
                specs, options = command
                tensors = {
                    key: torch.empty(shape, dtype=dtype, device=self.device)
                    for key, (shape, dtype) in specs.items()
                }
                self._step(options, tensors, dit)

    def finish(self):
        self._command(None)
