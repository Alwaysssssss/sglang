# SAM3 标准评测工具

统一入口：`evaluate.py`。它负责选择用例、自动启动Docker服务、等待初始化、执行评测、关闭服务、生成汇总和原始输出可视化。
以下命令均在 **Linux GPU服务器终端**执行，宿主机只需要Python 3.10+、Docker和NVIDIA Container Toolkit。
HTTP客户端、RLE解码和视频编码依赖直接使用Docker镜像中的环境，不依赖`sam3_origin`的虚拟环境。

## 快速运行

```bash
cd /data/cheze/sam3
E=python/sglang/multimodal_gen/runtime/sam3/evaluation
P="$E/profiles/docker_35.json"

# 查看固定用例；不启动服务。
python3 "$E/evaluate.py" list --profile "$P"

# 先检查本次选择、路径及协议；不访问GPU、不启动Docker。
python3 "$E/evaluate.py" run --profile "$P" \
  --task instance_box_posneg --sample bedroom --dry-run

# 单用例：自动选空闲卡、启动服务、测量、释放GPU、保存完整输出。
python3 "$E/evaluate.py" run --profile "$P" \
  --task instance_box_posneg --sample bedroom --label baseline_box_posneg

# 指定多个任务与素材，执行它们的组合，共4个用例。
python3 "$E/evaluate.py" run --profile "$P" \
  --task instance_point instance_box --sample bedroom dancer --label baseline_instances

# 显式运行配置文件列出的完整35项。
python3 "$E/evaluate.py" run --profile "$P" --label baseline_v1
```

无参数只显示帮助。也可用`--case image_instance_box_truck`选择确切case ID，或用`--media image/video`筛选。
输出目录自动带北京时间、标签及短ID；`--output <新目录>`可显式指定位置，已有目录不会覆盖。

## SAM2 兼容接口评测

在仓库根目录运行以下命令。它复用 profile 指定的本地镜像、当前工作树源码、权重和选卡机制。所有兼容请求均省略 `mode`。

```bash
E=python/sglang/multimodal_gen/runtime/sam3/evaluation
python3 "$E/evaluate.py" sam2 --profile "$E/profiles/docker_35.json"
```

| 接口 | 用例与校验 |
|---|---|
| `GET /healthz` | 检查 HTTP 成功及返回值 `"OK"` |
| `POST /imageMask` | 3 张固定图片分别用框、单正点、正负点分割。检查成功码、原始尺寸、可解码的 RLE 和提示位置。逐个省略必填字段检查 422，另查错误 kind 和损坏图片的兼容错误响应 |
| `POST /videoMask` | 用图片接口实际返回的关键帧 RLE 跟踪 bedroom 完整 200 帧和 dancer 完整 270 帧。两段素材另测第 3、5 帧修正、向前后传播及无提示场景 |
| 视频产物和回调 | 逐帧检查绝对帧号、尺寸、对象 ID 0 和非空目标；无提示场景应为空。由掩码计算像素框并对照 CSV，核对上传 key、进度 99 和终态回调 |
| 任务查询、取消与错误 | 检查未知任务、忙时拒绝、主动取消、终态重复取消、复用 taskId，以及输入对象缺失、RLE 损坏或尺寸错误、场景重叠和场景内无关键帧 |

视频请求通过 `minioConfig` 和 `callbackUrl` 指向隔离容器内的回环 HTTP 测试端点。服务使用实际 SDK 下载视频、上传产物并发送回调。生产 MOS/COS 的鉴权、TLS 和网络延迟需在对应部署环境另测。

默认图片每例预热 1 次、正式 10 次，视频每例预热 1 次、正式 3 次，均取自 profile 的 `protocol`。图片记录同步 HTTP 时长，视频记录从提交到首次查询到终态的时长，包含本地存储传输。旧协议没有返回模型阶段耗时或显存指标。

命令打印独立的本轮输出目录，可用 `--output <新目录>` 指定。在目录中打开 `README.md` 查看各场景的中位数，`results.xml` 查看逐项通过或失败原因，`runs/` 查看逐次耗时、图片响应、视频种子、上传的 JSON/CSV 和回调。任一测试失败都会返回非零退出码。

## 默认协议

| 项目 | 默认值 |
|---|---|
| 用例 | 7种任务 ×（3张图片＋2个视频），35项 |
| 图片重复 | 每例1次预热＋10次正式测量 |
| 视频重复 | 每例1次预热＋3次正式测量 |
| 视频范围 | bedroom完整200帧；dancer完整270帧，30FPS |
| 输出 | RLE；原始mask、ID、框和分数保持原样 |
| 并发 | 单GPU、单服务、请求串行；整组复用常驻模型 |
| 视频加载 | MP4＋TorchCodec异步拆帧；不预拆成图片序列 |
| 模型参数核对 | compile=false、threads=8、seed=0、offload_video_to_cpu=true |
| 结果展示 | 第一次正式输出直接生成图片PNG / 完整视频MP4 |
| 校验 | 默认只检查尺寸、帧号、ID等结构；空输出在报告中标注 |

7种任务：文本概念、示例框概念、单点实例、单框实例、文本＋示例框、框＋正负点、双框双实例。
坐标、正负标签和目标说明固定在`cases_v1.json`；完整选择清单为`plan_v1.json`。
单点、单框、框＋正负点在同一素材上选同一主目标，双框增加第二个实例。

模型初始化与启动预热由服务worker完成；每次请求使用独立任务状态。
表中的`runtime_seconds`从任务准备到RLE写出完成；HTTP端到端耗时另列，包含轮询和会话清理。
可视化在测量后执行，先关闭GPU服务，再启动CPU容器编码。传播耗时已包含RLE写出，不重复相加。

## 镜像、权重与选卡

首次评测前，在仓库根目录执行 `bash scripts/build_sam3_image.sh` 构建默认镜像 `sglang-sam3:local`。每次运行保存实际镜像 ID，恢复时复用该 ID。
服务入口沿用镜像的`/work/serve.sh`及SGLang CLI；服务层和模型代码不由评测工具改写。
客户端会读取实际服务进程的Python包/动态库路径，避免混用镜像中的不同Torch环境。

默认权重：`resources/sam3/checkpoints/sam3.pt`；默认素材：`resources/sam3/assets/`。
这两处可在profile中修改，数据和源码均以只读方式挂载。模型对应包资源仍从现有项目与镜像加载。

只在GPU6/7中选卡：连续两次检查利用率为0、显存占用不超过100MiB，并为本工具设置选卡锁。
默认无空闲卡立即结束并保存状态；可显式等待或指定其中一张：

```bash
python3 "$E/evaluate.py" run --profile "$P" --label baseline_v1 --wait-gpu 600
python3 "$E/evaluate.py" run --profile "$P" --label candidate_v1 --gpu 7
```

显存报告包含worker中已常驻的图片、视频模型，分别记录peak allocated、peak reserved和分配增量。
每组只操作自己创建并标记的容器，正常退出、失败和Ctrl+C都会执行关闭流程。

## 输出目录

默认位于`resources/sam3/benchmarks/standard/<时间_标签_ID>/`：

```text
suite.json                 运行状态、源码/模型/素材身份、Docker及GPU记录
profile.json / cases.json   本轮冻结的配置与用例
source_snapshot.tar.gz     本轮SAM3代码快照
progress.json              已完成、失败和当前用例；恢复依据
runs/                      每例的请求、原始响应、逐次测量和代表RLE
service_outputs/           服务写出的原始结果、缓存
report/README.md           主要耗时、显存、对象数和输出入口
report/DETAILS.md          HTTP完成、首帧、传播、写出、FPS等逐项指标
report/results.json        机器可读汇总；保留重复测量的统计值
report/rle/                代表原始RLE副本
report/previews/           原始输出的PNG/完整MP4
service.log / measure.log / render.log
```

模型初始化/启动预热事件、软件环境和真实运行参数保存在原始measurement及汇总JSON中。
不默认做人工质量审核或重复输出的像素审核；需要时使用显式对比命令。

## 恢复与重新汇总

```bash
RUN=resources/sam3/benchmarks/standard/<本轮目录>

# 中断后只重跑未完成/失败用例，已经完成且产物完整的用例跳过。
python3 "$E/evaluate.py" resume --run "$RUN" --wait-gpu 600

# 只重新汇总已有测量，不运行模型、不访问GPU。
python3 "$E/evaluate.py" report --run "$RUN" --visualization none

# 补齐原始输出可视化，在CPU容器执行，不重新推理。
python3 "$E/evaluate.py" report --run "$RUN" --visualization full
```

恢复会核对源码、镜像、素材、权重和测量协议。修改优化代码后，用新标签创建新评测。
每例失败保留日志与原始返回；默认失败即停。`protocol.fail_fast=false`可继续其他用例。
重复次数可通过`--image-repeats`、`--video-repeats`和`--warmup`显式覆盖，实际值会写入本轮配置。

## 对比基线

```bash
python3 "$E/evaluate.py" compare \
  --reference <基线评测目录> --candidate <优化后评测目录> \
  --output resources/sam3/benchmarks/comparisons/opt_v1

# 可选：同时检查完整代表输出的mask、ID顺序、框和分数，使用CPU容器。
python3 "$E/evaluate.py" compare \
  --reference <基线评测目录> --candidate <优化后评测目录> \
  --output resources/sam3/benchmarks/comparisons/opt_v1_pixels --check-masks
```

默认比较共同用例的`runtime_seconds`和显存，列出两边对象数。素材、权重或请求不同的项标为不可比。
`--check-masks`默认要求完全一致；发现差异时保存明细并返回非零退出码。
性能汇总支持此前的`run_plan.py`、原版对照输出以及单个case目录；历史结果保持原样。

## 文件职责与旧入口

- `evaluate.py`：宿主机入口、运行快照、恢复与报告调度。
- `suite_config.py` / `profiles/docker_35.json`：配置、用例选择和协议。
- `suite_docker.py`：空闲卡选择、容器生命周期、CPU后处理。
- `suite_worker.py`：容器内HTTP测量和原始RLE可视化，复用`runner.py`。
- `suite_report.py`：统一Markdown/JSON指标与跨版本性能汇总。

旧的`benchmark.py`、`run_plan.py`、`bench_native_rle.py`等保留兼容；使用说明见[LEGACY.md](LEGACY.md)。
本工具的改动限定在`python/sglang/multimodal_gen/runtime/sam3/evaluation/`；模型、素材和实验结果放在`resources/sam3/`。
