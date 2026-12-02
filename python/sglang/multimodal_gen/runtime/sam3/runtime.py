"""常驻模型所有者：把模型生命周期与每张图片/每段视频的任务状态分开。"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class RuntimeConfig:
    checkpoint: Path
    device: str = "cuda"
    compile: bool = False
    threads: int = 8
    seed: int = 0
    offload_video_to_cpu: bool = True


class RuntimeOwner:
    """同一服务进程共享一个 Owner；任务结束只释放任务状态，不销毁模型。

    构造函数不访问 GPU。initialize()/warm_up() 才会加载模型并执行预热。
    当前版本串行使用模型：图片实例预测器内部有临时可变状态，因此用同一把
    RLock 覆盖初始化、预热和业务调用。将来接 API 时也通过 locked() 调用。
    不把 Owner 传到另一个进程；每个服务 worker 创建自己的 Owner。
    """

    def __init__(self, config: RuntimeConfig):
        self.config = config
        self.image_model: Any = None
        self.image_processor: Any = None
        self.video_predictor: Any = None
        self._torch: Any = None
        self._lock = threading.RLock()
        self._warmed: set[str] = set()
        self._closed = False
        self.events: list[dict] = []

    @contextmanager
    def locked(self) -> Iterator[None]:
        with self._lock:
            if self._closed:
                raise RuntimeError("RuntimeOwner 已关闭，请新建实例")
            yield

    def synchronize(self) -> None:
        """只在阶段边界等待 GPU；传播时不额外逐帧主动同步。"""
        if self._torch is not None and self.config.device == "cuda":
            self._torch.cuda.synchronize(0)

    def initialize(self, suites: set[str]) -> None:
        """幂等加载所需模型。图片概念/实例共用一份支持实例能力的图片模型。

        视频实例的框/框+点初始化需要图片实例分割，因此它也会加载图片模型。
        所有 GPU 索引都是进程内逻辑 0；物理 GPU 在启动前由
        CUDA_VISIBLE_DEVICES 选择，避免在 CUDA 初始化以后修改设备映射。
        """
        with self.locked():
            from .inputs import SUITES

            if not suites or not suites <= set(SUITES):
                raise ValueError(f"未知业务路径：{sorted(suites)}")
            if not self.config.checkpoint.is_file():
                raise FileNotFoundError(self.config.checkpoint)
            if self._torch is None:
                import torch

                if self.config.device == "cuda" and not torch.cuda.is_available():
                    raise RuntimeError("此业务入口需要 CUDA，请在合适的 GPU 空闲时运行")
                if self.config.device == "cuda":
                    torch.cuda.set_device(0)
                torch.set_num_threads(self.config.threads)
                torch.manual_seed(self.config.seed)
                self._torch = torch
            need_image = (
                any(s.startswith("image") for s in suites) or "video_instance" in suites
            )
            if need_image and self.image_model is None:
                from .upstream.model.sam3_image_processor import Sam3Processor
                from .upstream.model_builder import build_sam3_image_model

                started = time.perf_counter()
                self.image_model = build_sam3_image_model(
                    checkpoint_path=str(self.config.checkpoint),
                    load_from_HF=False,
                    # 当前 SAM3 构造器仅在 device == "cuda" 时迁移模型。
                    # 逻辑设备已在上面设为0，物理卡由 CUDA_VISIBLE_DEVICES 隔离。
                    device=self.config.device,
                    enable_inst_interactivity=True,
                    compile=self.config.compile,
                )
                self.image_processor = Sam3Processor(
                    self.image_model, device=self.config.device
                )
                self.synchronize()
                self.events.append(
                    {
                        "phase": "model_initialize",
                        "model": "image",
                        "seconds": time.perf_counter() - started,
                    }
                )
            if (
                any(s.startswith("video") for s in suites)
                and self.video_predictor is None
            ):
                from .upstream.model.sam3_video_predictor import Sam3VideoPredictor

                started = time.perf_counter()
                self.video_predictor = Sam3VideoPredictor(
                    checkpoint_path=str(self.config.checkpoint),
                    device=self.config.device,
                    compile=self.config.compile,
                    # 原生 TorchCodec 后台解码，不等待整个视频解码完成再开始推理。
                    video_loader_type="torchcodec",
                    async_loading_frames=True,
                )
                self.synchronize()
                self.events.append(
                    {
                        "phase": "model_initialize",
                        "model": "video",
                        "seconds": time.perf_counter() - started,
                    }
                )

    def warm_up(self, suites: set[str]) -> None:
        """每条业务路径在当前 Owner 内只预热一次；新任务不重复预热。"""
        with self.locked():
            self.initialize(suites)
            from .warmup import warm_up_suite

            for suite in sorted(suites - self._warmed):
                started = time.perf_counter()
                warm_up_suite(self, suite)
                self.synchronize()
                self._warmed.add(suite)  # 只在成功后记录，避免失败后误报 ready。
                self.events.append(
                    {
                        "phase": "model_warmup",
                        "suite": suite,
                        "seconds": time.perf_counter() - started,
                    }
                )

    def status(self) -> dict:
        """纯状态查询；不会为了查询 ready 而访问 GPU。"""
        return {
            "image_loaded": self.image_model is not None,
            "video_loaded": self.video_predictor is not None,
            "warmed_suites": sorted(self._warmed),
            "closed": self._closed,
            "events": list(self.events),
        }

    def encode_image(self, image):
        torch = self._torch
        with (
            torch.inference_mode(),
            torch.autocast(
                self.config.device,
                dtype=torch.bfloat16,
                enabled=self.config.device == "cuda",
            ),
        ):
            return self.image_processor.set_image(image)

    def image_concept(
        self, image: Any, prompt: dict, threshold: float = 0.5, *, state=None
    ) -> dict:
        """先组齐初始文本/示例框，再执行一次 grounding；不生成中间修正结果。"""
        with self.locked():
            self.initialize({"image_concept"})
            import numpy as np

            torch = self._torch
            started = time.perf_counter()
            with (
                torch.inference_mode(),
                torch.autocast(
                    self.config.device,
                    dtype=torch.bfloat16,
                    enabled=self.config.device == "cuda",
                ),
            ):
                if state is None:
                    state = self.encode_image(image)
                self.synchronize()
                encoded = time.perf_counter()
                try:
                    # public set_text_prompt/add_geometric_prompt 每次都会推理。
                    # 这里集中适配当前版本的状态接口，先装配全部提示，再推理一次。
                    text = prompt.get("text") or "visual"
                    state["backbone_out"].update(
                        self.image_model.backbone.forward_text(
                            [text], device=self.config.device
                        )
                    )
                    geometry = self.image_model._get_dummy_prompt()
                    for item in prompt.get("boxes", []):
                        x0, y0, x1, y1 = item["box"]
                        box = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
                        geometry.append_boxes(
                            torch.tensor(box, device=self.config.device).view(1, 1, 4),
                            torch.tensor(
                                [item["label"] == 1], device=self.config.device
                            ).view(1, 1),
                        )
                    state["geometric_prompt"] = geometry
                    self.image_processor.confidence_threshold = threshold
                    self.image_processor._forward_grounding(state)
                    self.synchronize()
                    predicted = time.perf_counter()
                    result = {
                        "masks": state["masks"].squeeze(1).cpu().numpy().astype(bool),
                        "boxes": state["boxes"].float().cpu().numpy(),
                        "scores": state["scores"].float().cpu().numpy(),
                    }
                    result["ids"] = np.arange(
                        1, len(result["masks"]) + 1, dtype=np.int64
                    )
                finally:
                    state.clear()  # 清图片特征和提示，保留 Owner 中的模型权重。
            result["timings"] = {
                "image_encode_seconds": encoded - started,
                "prompt_predict_seconds": predicted - encoded,
            }
            return result

    def image_instances(
        self, image: Any, objects: list[dict], multimask: bool = False, *, state=None
    ) -> dict:
        """同图多个目标共用一次编码；每个对象只进行一次初始提示预测。

        multimask=True 时，每组提示可能有多个候选，按质量分数选一个；
        候选属于同一对象，不将它们误当成不同实例。
        """
        with self.locked():
            self.initialize({"image_instance"})
            import numpy as np

            torch = self._torch
            width, height = image.size
            started = time.perf_counter()
            masks, scores, ids, choices = [], [], [], []
            with (
                torch.inference_mode(),
                torch.autocast(
                    self.config.device,
                    dtype=torch.bfloat16,
                    enabled=self.config.device == "cuda",
                ),
            ):
                if state is None:
                    state = self.encode_image(image)
                self.synchronize()
                encoded = time.perf_counter()
                try:
                    with self.image_model.instance_predictor(state) as predictor:
                        for obj in objects:
                            points = obj.get("points")
                            points = (
                                np.asarray(points, dtype=np.float32) * [width, height]
                                if points
                                else None
                            )
                            box = obj.get("box")
                            box = (
                                np.asarray(box, dtype=np.float32)
                                * [width, height, width, height]
                                if box
                                else None
                            )
                            prediction, quality, _ = predictor.predict_tensors(
                                point_coords=points,
                                point_labels=np.asarray(
                                    obj["point_labels"], dtype=np.int32
                                )
                                if points is not None
                                else None,
                                box=box,
                                multimask_output=multimask,
                                normalize_coords=True,
                            )
                            quality = quality.reshape(-1).float()
                            prediction = prediction.reshape(-1, height, width)
                            if quality.numel() > 1:
                                prediction = prediction.index_select(
                                    0, quality.argmax().view(1)
                                )
                            masks.append(prediction[0].cpu().numpy())
                            quality = quality.cpu().numpy()
                            best = int(np.argmax(quality))
                            scores.append(float(quality[best]))
                            ids.append(obj["id"])
                            choices.append(
                                {
                                    "id": obj["id"],
                                    "selected_candidate": best,
                                    "candidate_scores": quality.tolist(),
                                }
                            )
                    self.synchronize()
                    predicted = time.perf_counter()
                finally:
                    state.clear()
            masks_array = np.stack(masks)
            # 实例接口返回 mask；统一从 mask 计算原图像素 XYXY 输出框。
            boxes = []
            for mask in masks_array:
                xs = np.flatnonzero(mask.any(axis=0))
                ys = np.flatnonzero(mask.any(axis=1))
                boxes.append(
                    [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1]
                    if len(xs)
                    else [0, 0, 0, 0]
                )
            return {
                "masks": masks_array,
                "boxes": np.asarray(boxes, dtype=np.float32),
                "scores": np.asarray(scores, dtype=np.float32),
                "ids": np.asarray(ids, dtype=np.int64),
                "candidates": choices,
                "timings": {
                    "image_encode_seconds": encoded - started,
                    "prompt_predict_seconds": predicted - encoded,
                },
            }

    @contextmanager
    def video_session(self, path: str) -> Iterator[str]:
        """每个视频一个 session。finally 清任务，Owner 继续持有视频模型。"""
        if self.video_predictor is None:
            raise RuntimeError("请先 initialize 对应的视频业务")
        response = self.video_predictor.handle_request(
            {
                "type": "start_session",
                "resource_path": path,
                "offload_video_to_cpu": self.config.offload_video_to_cpu,
                "offload_state_to_cpu": False,
            }
        )
        sid = response["session_id"]
        try:
            yield sid
        finally:
            self.video_predictor.handle_request(
                {"type": "close_session", "session_id": sid}
            )

    def close(self) -> None:
        """服务退出/测试总进程结束时调用，不在每个业务任务后调用。"""
        with self._lock:
            if self._closed:
                return
            try:
                if self.video_predictor is not None:
                    self.video_predictor.shutdown()
            finally:
                self.video_predictor = None
                self.image_processor = None
                self.image_model = None
                self._warmed.clear()
                self._closed = True

    def __enter__(self) -> RuntimeOwner:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
