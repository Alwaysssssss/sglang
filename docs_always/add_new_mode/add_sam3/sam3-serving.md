# 在 SGLang 中运行 SAM3

部署人员见[容器启动与镜像交付](docker.md)，应用开发者见[完整 SAM3 HTTP 接口与实际效果图](api.md)。

本服务使用本地 SAM3 源码版本 `ae8591cc61ee4582f8ba7b0ed07f78de376e2462` 的图像模型和视频 tracker。模型代码、BPE 词表和服务适配代码一起打包在 `sglang.multimodal_gen.runtime.sam3` 中，权重由部署方提供。GPU 服务使用 SGLang 多模态 scheduler 和一个推理 worker。

首次部署从[开发者快速上手](README.md)开始。日常操作可查阅 [CLI 与请求示例](cli.md)、[环境与依赖](env.md) 和 [Docker 部署](docker.md)。

## 安装与启动

在仓库根目录、已具备相应 CUDA/PyTorch 和 FFmpeg 动态库的环境运行：

```bash
python -m pip install -e 'python[diffusion]'
sglang serve --model-path resources/sam3/checkpoints/sam3.pt --num-gpus 1 --port 30000
```

GPU 请求通过标准 scheduler 和 `GPUWorker` 执行。离线 CPU 回归可使用下文的 `--cpu-checkpoint` 命令。

VideoEdit 和 SAM3 都使用标准多模态服务启动流程。VideoEdit 由模型目录的 `model_index.json` 选择 `WanVideoEditPipeline`，修复接口定义在已有的视频 API 路由中。SAM3 根据权重文件名选择 `Sam3Pipeline`。`http_server.py` 的 `create_app` 调用 SAM3 管线配置提供的 `create_http_router`，将五个兼容接口注册到当前应用的根路径。SAM3 的接口实现和视频任务状态都在 `runtime/sam3/api.py` 中。

worker 从同一个 `sam3.pt` 分别加载图像模型和视频模型。CUDA 启动时预热四条推理路径。服务就绪后 `GET /healthz` 返回 JSON 字符串 `"OK"`。多个图像请求依次执行。有视频正在处理时，另一视频提交返回 `code=2`。

本地输出根目录使用 `SGLANG_SAM3_OUTPUT_DIR`，默认为 `outputs/sam3`。HTTP 进程和 worker 需要共享该目录及输入媒体。新模式的本地文件产物通过返回的路径读取，使用对象存储时返回对象 key。HTTP 层以 SQLite 保存每次受理的图片和视频任务。GPU worker 使用工作目录接收取消信号并发布进度。[本地任务库](docker.md#本地任务库)

## 五个推理阶段

| 阶段 | 图像 | 视频 |
|---|---|---|
| `PrepareInputs` | 读取 RGB 图片，将原图像素坐标归一化 | 读取视频元数据，按绝对帧号整理提示 |
| `EncodeMedia` | 计算一次图像特征，供所有对象共用 | 打开原生 predictor 会话，读取实际帧数并确定场景区间。原生模型在传播时按需计算帧特征 |
| `SegmentPrompts` | 执行概念检测或实例分割 | 在第一个场景提交概念提示或首组关键帧提示 |
| `PropagateVideo` | 直接通过 | 按场景和关键帧传播，逐帧写入请求的产物，更新进度并检查取消标记 |
| `ExportMasks` | 编码 RLE，按需写出 NPZ、PNG 或预览图 | 返回已写出的文件、帧数与原始尺寸 |

## 接口

| 路径 | 请求和响应 |
|---|---|
| `POST /imageMask` | 同步。省略 `mode` 使用 SAM2 单目标协议；新模式返回 `size`、`score_kind`、`objects` 和 `artifacts`。 |
| `POST /videoMask` | 异步。提交返回 `code`、`msg`。新模式通过 `taskId` 查询或接收回调。 |
| `GET /videoMask/{taskId}` | 返回 `status`、`progress`；成功包含 `artifacts`，失败包含 `reason`。 |
| `DELETE /videoMask/{taskId}` | 发起取消。运行中可见 `cancelling`，worker 终止和清理后变为 `cancelled`。 |
| `GET /healthz` | 健康检查。 |

### 旧客户端

旧图片请求原样提交 `kind`、`imageBase64`、`maskType`、`bboxs`、`pos_points`、`neg_points`，成功响应保留顶层 `code/msg/size/counts`。mask 使用压缩 COCO RLE，尺寸顺序为高、宽。

旧视频请求保留 `kind=videoMask`、`taskId`、`videoUrl`、`input` 和 `scenes`。`videoUrl` 是 bucket 内的对象 key。`input` 中每项包含绝对帧号 `frame`、`size` 和 `counts`，同一目标 ID 为 0。每个场景使用左闭右开区间。只有所选场景参与输出，缺少提示的场景逐帧返回空 mask 和零框。至少一个所选场景需要有效提示。

旧产物沿用原视频 key 前缀，文件后缀为 `_mask.json` 和 `_bbox.csv`。回调使用 `status/progress/reason/output`，最终 `output` 是可再次解析的 JSON 字符串，包含 `masks` 和 `bboxs`。旧协议的取消终态在回调中映射为 `failed`，原因是 `Task cancelled`。

`minioConfig` 可指定 `endpoint`、`bucket_name`、`access_key`、`secret_key`、`secure` 和 `region`。省略时按 `storage` 读取 `config/mos.json` 或 `config/cos.json` 的 `mos` 配置节。`SGLANG_SAM3_STORAGE_CONFIG_DIR` 可覆盖配置目录。旧请求省略 `callbackUrl` 时沿用原 FlowCut 回调地址模板，可用 `SGLANG_SAM3_CALLBACK_TEMPLATE` 覆盖。新模式按请求中的 `callbackUrl` 回调。

### SAM3 图片

下面的请求寻找与正示例框匹配的车辆，返回每个实例的 RLE、bbox、分数和预览图。

```json
{
  "mode": "concept",
  "imagePath": "resources/sam3/assets/images/truck.jpg",
  "prompt": {"text": "truck", "boxes": [{"box": [40, 120, 480, 310], "label": 1}]},
  "threshold": 0.5,
  "outputs": ["rle", "overlay"]
}
```

媒体来源从 `imagePath`、`imageBase64`、`imageUrl` 选一项。`imageUrl` 指对象 key。`concept` 支持文本、正负示例框及组合。`instance` 使用 `objects` 数组，每项包括正整数 `id`、`box` 或 `points` 与对应的 `point_labels`，同一对象可同时提供框和点。标记 1 代表目标，0 代表背景。一张图片只编码一次。图片实例可选 `multimask: true`，按原始算法从同一目标的多个候选中选择质量分数最高的 mask。视频实例通过框初始化时也支持此选项。

所有输入点和 XYXY 框使用原图像素坐标。新模式默认返回 RLE；可选 `rle`、`npz`、`png`、`overlay`。PNG 按对象保存，NPZ 保留原始 mask、对象 ID、像素 XYXY 框及分数。概念分数表示检测置信度，图片实例分数表示预测 mask 质量。

### SAM3 视频

```json
{
  "taskId": "clip-17",
  "mode": "instance",
  "videoPath": "resources/sam3/assets/videos/bedroom.mp4",
  "scenes": [[0, 48]],
  "objects": [
    {"id": 1, "frame": 5, "box": [40, 120, 180, 300]},
    {"id": 2, "frame": 5, "points": [[220, 150]], "point_labels": [1]},
    {"id": 1, "frame": 25, "mask_path": "resources/sam3/assets/masks/first.png"}
  ],
  "outputs": ["rle", "csv", "npz", "overlay"]
}
```

`videoPath` 表示本地路径，`videoUrl` 表示对象 key，二选一。省略 `scenes` 则处理全片。`instance` 的对象提示在各自的 `frame` 生效，该字段默认 0。可用内联 `mask: {"size": [...], "counts": "..."}`、本地二值 PNG 的 `mask_path` 或对象 key `maskUrl` 初始化。PNG 应与原始帧等大，取值为 0/1 或 0/255。每个场景的第一个提示可向前补齐场景开头，后续提示在相应帧更新跟踪。场景切换时清空跟踪状态。视频 `concept` 支持文本、单个视觉示例框或两者组合，在各场景起点提交。固定版本的原生视频模型只接受一个初始视觉框，多框请求会在提交时返回 HTTP 422。图片概念提示支持多个正负框，视频实例提示可给每个对象各自的框。视频 `threshold` 按原始接口传给 predictor 的 `output_prob_thresh`。此固定版本的 SAM3 视频模型会忽略该可选参数，仍使用其原生检测阈值。图片概念模型支持按请求调整阈值。

默认输出 `rle` 和 `csv`。新模式的 RLE 保留每帧每个对象的 ID、mask、bbox 和分数。CSV 每行对应一个帧和对象。可选 `npz` 为 ZIP，内含按绝对帧号命名的 NPZ；`overlay` 是所选帧的 MP4 预览。导出逐帧进行。原生 TorchCodec 加载器会缓存缩放后的输入帧，长视频容量需要按主机内存测量。

## 原始算法对齐

比较工具以原始 `deploy` 用例的 `case.json`、`summary.json`、图片 NPZ 和逐帧 NPZ 为基准，通过五个接口中的提交/查询路径获取新产物。按绝对帧号和对象 ID 配对，核对 mask 尺寸、最小 IoU、差异像素数、最大框坐标差和最大分数差。默认要求完全相等。

在只有 CPU 的环境，可在独立进程使用原始源码产生 FP32 基准，再用同一 checkpoint 验证迁移后的 HTTP 路径。以下命令在仓库根目录运行。`ORIGINAL` 指向另行准备的原始 SAM3 源码，用于生成新的 CPU 基准。直接复测已保存的 CPU 基准时，在 PyTorch 2.11.0 环境中执行最后一条命令，并将 `--reference` 指向 `resources/sam3/reference/cpu-torch2.11`。

```bash
export CUDA_VISIBLE_DEVICES=""
export CHECKPOINT="$PWD/resources/sam3/checkpoints/sam3.pt"
export ASSETS="$PWD/resources/sam3/assets"
export CASES="$PWD/resources/sam3/reference/gpu"
python scripts/sam3_cpu_reference.py \
  --original "$ORIGINAL" --assets "$ASSETS" --checkpoint "$CHECKPOINT" --cases "$CASES" \
  --case truck_concept_text_box --case truck_instance_box_points \
  --case bedroom_concept_text --case bedroom_instance_box \
  --output outputs/sam3-reference
python scripts/sam3_alignment.py \
  --cpu-checkpoint "$CHECKPOINT" --assets "$ASSETS" \
  --reference outputs/sam3-reference --output outputs/sam3-alignment
```

参考脚本在独立进程中调用原仓库的 `deploy.tasks.run_case`，将 CUDA 张量分配、锁页及 BF16 传输适配为 CPU/FP32，并为无检测帧的空连通域返回对应形状的空张量。上述 `--cpu-checkpoint` 模式通过同一个 HTTP router 和五个推理阶段执行。将它替换为 `--url http://127.0.0.1:30000` 可通过已启动的 GPU 服务验证实际 HTTP 链路。GPU 路径同时覆盖标准 scheduler 和 worker。跨精度对照可显式设置 `--min-iou`、`--max-box-delta` 和 `--max-score-delta`。

### GPU 验证记录

同一张 L40S 上的图片延迟、视频吞吐及计时口径见[单卡 GPU 性能对比](performance.md)。

2026-11-30 将服务适配代码和模型源码合并到 `runtime/sam3` 后，在同一台机器的两张 NVIDIA L40S 上分别运行原始 SAM3 和 SGLang。两边均使用 PyTorch 2.9.1+cu128、CUDA/BF16、TorchCodec 0.9.1、同一份 `sam3.pt` 和相同的媒体及提示。原始端直接调用原仓库的 `deploy.tasks.run_case` 生成新基准。SGLang 端从标准 CLI 启动，经 HTTP、scheduler 和 `GPUWorker` 执行五个阶段，模型和词表从 `runtime/sam3/upstream` 加载。

| 用例 | 帧数 | 按帧累计实例数 |
|---|---:|---:|
| 卧室视频，文本概念提示 | 16 | 32 |
| 卧室视频，实例框初始化 | 16 | 16 |
| 卧室视频，文本加框并指定阈值 | 2 | 4 |
| 卧室视频，双实例分别用 mask 和点初始化 | 2 | 4 |
| 卡车图片，文本加框 | 1 | 1 |
| 卡车图片，实例框加点 | 1 | 1 |
| 卡车图片，双车轮、多候选 mask | 1 | 2 |

七例共 39 帧、60 个按帧累计的实例。帧号及对象 ID 全部一致，逐对象最低 IoU 为 1.0，差异像素数为 0，最大 XYXY 框坐标差和分数差均为 0。卧室概念视频第 15 帧（从 0 计数）中，ID 0 的框右边界两端均为 294 px。

使用原始 GPU 输出重放对比时，`REFERENCE` 指向包含各用例子目录的目录。服务进程和比较脚本需能访问相同的媒体及产物路径。

```bash
export ASSETS="$PWD/resources/sam3/assets"
export REFERENCE="$PWD/resources/sam3/reference/gpu"
python scripts/sam3_alignment.py --url http://127.0.0.1:30000 \
  --assets "$ASSETS" --reference "$REFERENCE" --output outputs/sam3-gpu-alignment
```

### CPU 验证记录

2026-11-29 使用 PyTorch 2.11.0 和同一份 `sam3.pt` 运行原始实现与迁移实现。权重 SHA-256 为 `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`。表中四个用例均通过 `sglang serve` 的真实 HTTP 服务、ZMQ scheduler 和 CPU worker 重放。表中实例数按帧累计，同一视频对象出现 16 帧计 16 次。

| 原始业务用例 | 帧数 | 实例数 | CPU 对 CPU 最小 IoU | 差异像素 | 最大框偏差（px） | 最大分数差 |
|---|---:|---:|---:|---:|---:|---:|
| truck_concept_text_box | 1 | 1 | 1.0 | 0 | 0 | 0 |
| truck_instance_box_points | 1 | 1 | 1.0 | 0 | 0 | 0 |
| bedroom_concept_text | 16 | 32 | 1.0 | 0 | 0 | 0 |
| bedroom_instance_box | 16 | 16 | 1.0 | 0 | 0 | 0 |

另用原始实现生成三组补充基准。卡车的两个车轮同时使用框和点，启用 `multimask` 后，两个实例的输出均精确对齐。卧室视频分别用二值 PNG 和正点初始化 ID 4 和 9，前两帧的四个实例也精确对齐。以文本和单框提交 `threshold=0.99` 的视频概念请求，前两帧共四个实例均与该版本原始 predictor 一致。PNG、RLE、CSV 与 NPZ 中对应的 mask、框和分数通过交叉核对，MP4 预览可解码为两帧 960×540 图像。

两段 16 帧视频的每个 RLE 解码后均与同帧 NPZ mask 完全一致。旧版视频请求另测了 RLE 在非首帧初始化、第二个关键帧修正以及跨场景清空，使用真实权重和本地对象存储、回调替身。另通过真实 SGLang 服务和 boto3 客户端连接本地 S3 协议测试服务，验证了图片下载、NPZ/PNG/预览图上传和返回的对象 key。

另用同四组 CPU 输出对照原仓库保存的 CUDA/BF16 业务产物（`20261126_business_smoke/run02`）。四组的帧号和对象 ID 均相同，跨精度的严格相等检查未通过。

| 用例 | 最小 IoU | 差异像素 | 最大框偏差（px） | 最大分数差 |
|---|---:|---:|---:|---:|
| truck_concept_text_box | 0.999447 | 353 | 0.347351 | 0.000043 |
| truck_instance_box_points | 0.999306 | 442 | 0 | 0.001413 |
| bedroom_concept_text | 0.984084 | 1726 | 17 | 0.002063 |
| bedroom_instance_box | 0.987872 | 660 | 1.000031 | 0 |

17 像素的最大偏差出现在卧室概念视频的第 15 帧（从 0 计数），对象 ID 0 的右边界在原始 GPU 产物中为 294，在 CPU 输出中为 311。

2026-11-30 恢复公共 scheduler 和平台探测文件后，使用当时的 SAM3 专用 CPU 入口启动实际 HTTP 服务，重新检查了图像概念、图像实例、视频概念和视频实例四条路径。两个视频用例各取 2 帧。与独立原始 CPU 基准比较，所有对象 ID、mask 像素、框和分数均一致。本地 S3 协议的下载和上传也通过回归。
