# SAM3 infra 性能基线 v1

当前默认配置为 `cases_v1.json`：7种任务 ×（3张图片＋2个视频），共35个独立用例。
主入口为 `benchmark.py`；无参数只显示帮助，不默认遍历用例。
`bench_image.py`、`bench_video.py`保留为按媒体筛选的入口。

## 任务与审核对象

| task | 路径 | 规模 |
|---|---|---|
| concept_text | 文本概念 | 自动检测 |
| concept_box | 单个视觉示例框 | 自动检测同类 |
| instance_point | 单个前景点 | 1个对象 |
| instance_box | 单个实例框 | 1个对象 |
| concept_text_box | 文本＋视觉示例框 | 自动检测 |
| instance_box_posneg | 单框＋正点＋负点 | 1个对象 |
| instance_multi_box | 两个实例框 | 2个对象 |

| sample | 输入 | 主目标 / 第二目标 |
|---|---|---|
| truck | truck.jpg，1800×1200 | 后轮 / 前轮；所有路径概念统一为 wheel |
| groceries | groceries.jpg，800×534 | 最左纸袋 / 最右纸袋；概念 paper bag |
| test_image | test_image.jpg，1280×720 | 最左红衣人物 / 最右蓝衣人物；概念 child（准确类别：儿童） |
| bedroom | bedroom.mp4，200帧，30FPS | 左侧男孩 / 右侧女孩；概念 person |
| dancer | dancer.mp4，270帧，30FPS | 前景白衣人物 / 右侧紫衣人物；概念 person |

单点、单框、框＋正负点选择同一主目标。正点在目标内，负点在目标外；多框选择两个不同实例。
单点位置经过实际mask复核：车轮点击轮胎、纸袋点击袋身下部、儿童点击裤腿，避免只选出轮毂、相邻袋或背心。
视频只在第0帧初始化，每种任务都跑完整视频。所有坐标均为原图像素。
精确框、点、正负标签、对象说明及审核注释保存在 `cases_v1.json` 的 samples 中，cases 是冻结的展开结果。
审核图位于 `resources/sam3/benchmarks/prompt_audit/v1/`。审核图仅用于检查提示，不作为视频推理输入。

结果校验会检查首帧：mask非空、实例ID完整、包含各自前景锚点、排除背景点及其他选定实例的锚点。
概念结果至少应覆盖主目标锚点。锚点是提示语义检查，不是人工像素真值评分。

## 环境与计时口径

- 测试当前服务版的 HTTP 路径；服务常驻图片、视频两份模型，复用worker。
- 权重：`resources/sam3/checkpoints/sam3.pt`。素材：`resources/sam3/assets/`。
- 单卡、单worker、请求串行；在空闲GPU6或7启动服务。
- BF16、compile=false、seed=0、threads=8。图片概念阈值0.5；视频沿用模型内部阈值。
- 视频为MP4＋TorchCodec异步解码，边产出结果边处理，不预拆成图片序列。
- 每个用例先执行1次不计时请求；正式图片10次、视频3次，报告中位数和范围。
- 计时输出固定为 `["rle"]`，包含解码、推理及服务端RLE编码/写出。
- 客户端mask校验、复制、预览在计时外。首帧是worker内部就绪时间，端到端视频时间以查询到成功终态为止。
- 显存为worker的PyTorch allocator口径：包含两份常驻模型，报告allocated/reserved峰值及allocated增量。

模型初始化和启动预热在worker启动阶段完成；新的请求创建新图片/视频状态。
服务启动前设置 `SGLANG_SAM3_BENCHMARK_METRICS=1`，正式运行加 `--require-metrics`。
已有的分阶段计时不会增加CUDA同步。传播耗时包含写出；`frame_write_seconds`是子项，不再相加。
运行记录保留用例、素材/权重哈希、代码树、软件环境、显存和对象数。`--service-container`还会记录镜像ID和挂载。

## 单用例操作

以下命令在 **Linux服务器终端**执行。`PY`仅为CPU客户端解释器，不调用原始SAM3模型。
客户端依赖httpx、NumPy、Pillow、OpenCV、pycocotools，不需要导入Torch或SGLang。

```bash
cd /data/cheze/sam3
PY=/data/cheze/sam3_origin/.venv/bin/python
E=python/sglang/multimodal_gen/runtime/sam3/evaluation

$PY "$E/benchmark.py" --list-tasks
$PY "$E/benchmark.py" --list-cases --task instance_box_posneg
$PY "$E/benchmark.py" --task instance_box_posneg --sample dancer --dry-run
```

服务与客户端共享同一路径时可直接使用绝对素材路径。Docker启动示例中容器根为`/work`、输出根为`/results`，
客户端通过显式映射定位输入、checkpoint和产物。下面假设服务端口31001，输出挂载到宿主机`service_outputs_v1`：

```bash
$PY "$E/benchmark.py" --task instance_box_posneg --sample truck \
  --url http://127.0.0.1:31001 --label baseline_v1 --require-metrics \
  --path-map /work=/data/cheze/sam3 \
  --path-map /results=/data/cheze/sam3/resources/sam3/benchmarks/service_outputs_v1 \
  --service-container sam3-benchmark-v1
```

也可用完整 `--case image_instance_box_posneg_truck`。一次命令只选择一个用例。
客户端先校验原始尺寸/帧数/FPS；RLE解码也按相同尺寸、绝对帧号和对象ID检查。
视频POST的code=0只是受理，客户端会轮询到succeeded。失败或超时即停，超时仅取消本次UUID任务，不自动重试。

## 显式清单执行与预检

`plan_v1.json`明确列出已批准的35个case ID。只有传入清单和phase才会顺序执行；不提供默认全跑入口。
先跑首帧质量预检，再跑正式全长基线：

```bash
$PY "$E/run_plan.py" --plan "$E/plan_v1.json" --phase preflight \
  --output resources/sam3/benchmarks/preflight_v1 \
  --url http://127.0.0.1:31001 --label preflight_v1 --require-metrics \
  --path-map /work=/data/cheze/sam3 \
  --path-map /results=/data/cheze/sam3/resources/sam3/benchmarks/service_outputs_v1

$PY "$E/run_plan.py" --plan "$E/plan_v1.json" --phase measure \
  --output resources/sam3/benchmarks/infra_v1 \
  --url http://127.0.0.1:31001 --label baseline_v1 --require-metrics \
  --path-map /work=/data/cheze/sam3 \
  --path-map /results=/data/cheze/sam3/resources/sam3/benchmarks/service_outputs_v1
```

预检每例只执行一次，视频只取第0帧，其状态为`preflight_passed`，不能冻结为性能基线。
正式阶段使用完整图片/视频和默认重复次数。`progress.json`记录已完成项；断点恢复显式加`--resume`，
要求清单、提示配置和phase不变。预检会汇总mask语义校验失败；服务或传输错误立即停。正式阶段任何错误立即停，修复原因后再显式恢复。
默认保留首个正式重复的独立RLE产物，其他重复保留请求、响应和测量记录；`--keep-artifacts all`可全部保留。

## 保存与后续对比

输出位置：

- 测量：`resources/sam3/benchmarks/runs/`，显式清单的run位于其output/runs下。
- 冻结：`resources/sam3/benchmarks/baselines/`，禁止覆盖同名基线。
- 可视化：`resources/sam3/benchmarks/previews/`，与测量分开。
- 按任务分类的汇总：清单output下的`SUMMARY.md`。

```bash
$PY "$E/freeze_baseline.py" --run <完成的run目录> --name <唯一名称>
$PY "$E/compare.py" --reference <冻结目录> --candidate <新run目录> --output <对比.json>
$PY "$E/preview.py" --run <完成的run目录>
```

图片预览为叠加PNG；视频默认预览首/中/末帧，原MP4按需读取这些帧。可用`--frames`指定其他帧。
回归对比默认要求mask逐像素、ID及顺序、框和分数一致，并核对用例/素材/权重身份。
如需改变允许误差，显式记录阈值；同一用例比较优化前后的性能。

历史 `cases.json` 与 `bench_plain.py` / `plain_runner.py` 保留旧NPZ协议，历史结果不改写。
需要重放旧HTTP用例时，显式使用 `--manifest <evaluation/cases.json>`。
`compare.py`和`freeze_baseline.py`兼容旧NPZ/ZIP与新RLE，跨格式用例不会混作同一基线。

## 原版同协议对照

`bench_native_rle.py`从`sam3_origin`加载模型与现有deploy适配层，复用同一份`cases_v1.json`。
初始化与启动预热只执行一次；图片10次、视频3次，逐例另有1次不计时预热。视频仍使用TorchCodec异步拆帧。
原版与服务版以`runtime_seconds`比较：任务准备至RLE写出完成，会话清理在其外。
原版直接调用总耗时和服务版HTTP端到端耗时分别记录。

```bash
# 单用例：先用CPU核对配置，再在匹配的Torch/CUDA环境中运行。
$PY "$E/bench_native_rle.py" --case video_instance_box_posneg_bedroom \
  --origin-root /data/cheze/sam3_origin --repo-root /data/cheze/sam3 \
  --output resources/sam3/benchmarks/origin_one --dry-run

# 测量结束后，直接将保存的原始RLE渲染为PNG或完整MP4，不调用模型。
$PY "$E/render_outputs.py" --run <完成的run目录> --output <可视化目录>
```

完整原版清单显式使用`--plan "$E/plan_v1.json"`。本轮使用与服务版相同镜像中的
Torch 2.9.1+cu128 / TorchCodec 0.9.1；实际包路径由结果目录的`native_entry.sh`指定，
启动参数保存在`container.json`。原版仓库只读挂载，输出中保留原始mask及ID。
