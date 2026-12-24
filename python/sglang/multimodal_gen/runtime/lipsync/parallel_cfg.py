"""在三张 CUDA 卡上并行执行三个 CFG 分支。"""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
import logging
import os
from pathlib import Path

import torch

log = logging.getLogger(__name__)
CFG_INPUTS = ("ref_latents", "context", "audio_feats")


def split_cfg_conditions(inputs):
    if inputs["latents"].shape[0] != 1 or any(inputs[k].shape[0] != 3 for k in CFG_INPUTS):
        raise RuntimeError("CFG 拆分需要一个共享 latent 和三路条件")
    if any(inputs.get(k) is not None for k in ("tea_cache", "tea_cache_calibration")):
        raise RuntimeError("CFG 拆分要求禁用 TeaCache")
    # 按生产顺序返回：无条件、仅参考、参考加音频。
    return [{k: inputs[k][i : i + 1] for k in CFG_INPUTS} for i in range(3)]


def load_parallel_dits(pipe, devices, checkpoint):
    from sglang.multimodal_gen.runtime.lipsync.diffsynth.models.model_loader import ModelPool

    models = [pipe.dit]
    for device in devices[1:]:
        pool = ModelPool()
        config = pool.default_vram_config()
        config.update(computation_dtype=pipe.torch_dtype, computation_device=str(device))
        pool.auto_load_model(str(checkpoint), vram_config=config)
        dit = pool.fetch_model("wan_video_dit")
        if pipe.compile_dit:
            pipe.compile_dit_blocks(dit, device)
        models.append(dit)
        log.info("副卡 %s 已加载 CFG DiT", device)
    return models


@contextmanager
def parallel_cfg(pipe):
    devices = [torch.device(f"cuda:{i}") for i in range(3)]
    checkpoint = Path(os.environ.get("LIP_CHECKPOINTS_DIR", "checkpoints")) / "X-Dub_model.safetensors"
    models = load_parallel_dits(pipe, devices, checkpoint)
    for device in devices[1:]:
        torch.cuda.synchronize(device)
    original = pipe.model_fn
    with ThreadPoolExecutor(max_workers=3) as executor:
        pipe.model_fn = ParallelCFG(original, models, devices, executor)
        try:
            yield
        finally:
            pipe.model_fn = original


class ParallelCFG:
    def __init__(self, model_fn, models, devices, executor):
        self.model_fn = model_fn
        self.models = models
        self.devices = devices
        self.executor = executor
        self.root = devices[0]
        self.streams = [torch.cuda.Stream(device=self.root) for _ in devices]
        self.compute_streams = [self.streams[0]] + [
            torch.cuda.Stream(device=device) for device in devices[1:]
        ]
        self.sources = None
        self.conditions = None

    @contextmanager
    def window(self):
        try:
            yield
        finally:
            self.sources = self.conditions = None

    def __call__(self, **inputs):
        parts = split_cfg_conditions(inputs)
        sources = tuple(inputs[k] for k in CFG_INPUTS)
        if self.sources is None or any(a is not b for a, b in zip(sources, self.sources)):
            self.conditions = parts
            self.sources = sources
        shared = {k: v for k, v in inputs.items() if k not in CFG_INPUTS and k != "dit"}
        consumer = torch.cuda.current_stream(self.root)
        ready = consumer.record_event()
        futures = [self.executor.submit(self.run_branch, i, shared, ready) for i in range(3)]
        wait(futures)
        predictions = [future.result() for future in futures]
        for prediction in predictions:
            prediction.record_stream(consumer)
        return torch.cat(predictions, dim=0)

    def run_branch(self, i, shared, ready):
        device, stream, compute = self.devices[i], self.streams[i], self.compute_streams[i]
        try:
            with torch.inference_mode(), torch.cuda.stream(stream), torch.cuda.stream(compute):
                stream.wait_event(ready)
                # 两端使用分支专用流，副卡拷贝不必等待主卡的 DiT 前向。
                part = self.conditions[i]
                for k, v in part.items():
                    part[k] = v.to(device, non_blocking=True)
                local = {
                    k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                    for k, v in shared.items()
                }
                prediction = self.model_fn(dit=self.models[i], **local, **part)
                return prediction.to(self.root, non_blocking=True)
        finally:
            compute.synchronize()
