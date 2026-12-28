# 在 SGLang Diffusion 中运行视频擦除

`VideoErasePipeline` 支持 Wan2.2 和 LTX-Video-0.9.5。调用方继续使用 V3 的 `POST /generate`。服务按实例选择模型，两个模型可以分别部署在不同端口。

本次[验收记录](RESULTS.md)列出了 16 个请求的逐条耗时、精度校验、冷启动和主存峰值。

以下命令在含有 `deploy_erase_sglang.md` 的工作区根目录执行。脚本也支持从其他目录调用，默认用 SGLang 仓库的父目录作为工作区。

## 构建与启动

需要 Linux x86_64、uv、支持 BuildKit 命名上下文的 Docker、NVIDIA Container Toolkit 和支持控制端 CUDA 13 的驱动。本地已有基础镜像 `hub.imgo.tv/argon/video_inpainting:0.2.7-slim` 时，Docker 构建阶段可以断网。首次准备控制端和对象存储依赖需要 uv 缓存或可用的软件源。

```bash
bash sglang/benchmark/erase/build.sh

# 选用对应实例，下面的命令分别占用两张 GPU
bash sglang/benchmark/erase/run.sh serve wan2.2
PORT=7786 bash sglang/benchmark/erase/run.sh serve ltx

docker logs -f sglang-erase-wan2.2
curl -fsS http://127.0.0.1:7785/healthz
curl -fsS http://127.0.0.1:7786/healthz
```

构建脚本将控制端、SGLang 源码及运行脚本写入本地镜像 `hub.imgo.tv/argon/video_inpainting:0.2.7-slim-sglang`。控制端复用 [FaceSwap 锁定的依赖](../../../benchmark/faceswap/controller-py312.lock)，默认缓存目录为 `~/.cache/sglang/faceswap-controller-py312`，可用 `SGLANG_CONTROLLER_ROOT` 指定。构建时不复制业务配置、模型或样例。

| 脚本参数 | 模型版本 | 默认物理 GPU | 宿主机权重目录 |
| --- | --- | --- | --- |
| `wan2.2` | `wan2.2` | 0、3 | `code_online/checkpoint-step00105000` |
| `ltx` | `ltx0.9.5` | 6、7 | `LTX-Video-0.9.5` |

运行时脚本将 `code_online/wan_erase_v2` 只读挂载到 `/app`，将上表相应的权重只读挂载到 `/app/weight`。需要保留该目录的 V3 代码、`third_party`、`ffmpeg-linux-x64` 和线上所需配置。默认绑定 `127.0.0.1`，请在可信网络内提供访问并为控制接口配置鉴权。

| 环境变量 | 用途 |
| --- | --- |
| `ERASE_WORKSPACE`、`ERASE_ROOT`、`WEIGHTS` | 覆盖工作区、V3 源码、模型目录，使用宿主机绝对路径 |
| `IMAGE`、`NAME`、`GPU` | 覆盖镜像标签、容器名、物理卡号列表。每个容器独占选中的卡 |
| `BIND`、`PORT` | 默认 `127.0.0.1` 和 `7785`，容器端口始终为 `7785` |
| `SEED`、`NUM_INFERENCE_STEPS` | 服务级随机种子和采样步数，默认 `42` 和 `50` |
| `PIN_MEMORY` | 默认 `true`，将静态权重保存在锁页主存。主机内存有限时可设为 `false`，权重换出开销会增加 |
| `ENVIRONMENT` | `dev` 使用 V3 测试回调地址，其他值沿用生产地址。显式 `callbackUrl` 优先 |
| `CASES`、`OUT`、`REPLAY_TIMEOUT` | 回放编号、结果目录和回放客户端单条等待上限，默认全部、`output/sglang_<模型>` 和 7200 秒 |

停止实例并释放卡后再运行同一组卡的回放。

```bash
docker stop sglang-erase-wan2.2 sglang-erase-ltx
docker rm sglang-erase-wan2.2 sglang-erase-ltx
```

## V3 接口

[请求模型](../../../python/sglang/multimodal_gen/runtime/erase/protocol.py) 保留 V3 的 34 个字段、拼写、类型和默认值。必填项为 `taskId`、`videoUrl`、`masks`、`bboxs` 和 `scenes`。视频、掩码和边界框使用对象存储键，场景采用左闭右开的帧区间。下面只展示请求格式，线上调用需换成实际对象键并设置回调。

```json
{
  "taskId": "example",
  "videoUrl": "example/input.mp4",
  "masks": "example/mask.json",
  "bboxs": "example/bbox.csv",
  "scenes": [[0, 121]],
  "prompts": ["A wooden desk in a quiet room."],
  "callbackUrl": "https://example.invalid/tasks/example/callback"
}
```

- `minioConfig` 优先。缺省时按 `storage` 读取 V3 的 `config/mos.json` 或 `config/cos.json`。服务端下载输入、上传同目录的 `*_result_<毫秒时间戳>.<原扩展名>`，并在回调中返回对象键。
- `prompts` 按场景顺序传入。线上留空会按 V3 配置调用外部描述服务。请求 `seed` 原样接收，推理处理器按 V3 行为用服务级 `SEED` 初始化。
- 可继续使用 `mask_union`、`ref_frame_idx`、`ref_overlap_frames`、`overlap_frames` 以及原版的膨胀、颜色校正、动态 CFG 和 TeaCache 字段。双向推理先处理较长片段，另一段复用重叠帧，合并后恢复原音轨。
- 接收成功立即返回 `{"code":0,"msg":""}`。初始化存储失败返回 `code=1`，实例忙或已停用返回 `code=2`。缺少必填字段返回 HTTP 422。一个实例同时接受一项任务。
- 回调包含 `status`、`progress`、`reason`、`output`。状态为 `running`、`failed` 或 `succeeded`，成功时 `output` 为 JSON 字符串，解码后取 `gen_video_url`。成功回调会重试至收到 2xx。
- `GET /healthz` 返回 `"OK"`。`GET /kill`、`GET /start`、`GET /restart` 分别停止、启动、重启模型组，保留 HTTP 服务。成功返回 `1`，失败返回 `0`，控制冲突返回 `2`。

## 断网回放与比对

`replay` 在禁用外网的容器中启动同一个 SGLang 服务。客户端直接提交 `data_online/<编号>_*/request.json` 的原始字节。只有回放服务启用 `ERASE_ARCHIVE=/data`，按任务 ID 和三个对象键匹配输入，使用本地视频、掩码和边界框。请求无提示词时读取归档的 `prompt.txt`。回放不会向原业务地址发请求。

按本次 V3 基线的卡组分配，可在两个终端各运行一组命令。

```bash
# 终端一
GPU=0,3 CASES=01,02,03,04,05,08 bash sglang/benchmark/erase/run.sh replay wan2.2
```

```bash
# 终端二，依次运行
GPU=6,7 bash sglang/benchmark/erase/run.sh replay ltx
GPU=6,7 CASES=06,07 bash sglang/benchmark/erase/run.sh replay wan2.2
```

结果在 `output/sglang_wan2.2` 和 `output/sglang_ltx`。每条包含 `result.mov` 或 `result.mp4` 和记录模型、卡号、步数、种子、时间的 `run.json`。脚本将服务日志写入 `output/logs`，回放结束后清理容器。已完成且配置相符的样本会跳过。更换模型文件、输入或代码后要重新计时，请用新的 `OUT` 目录。

对照目录为 `output/origin_wan2.2` 和 `output/origin_ltx`。在安装了 FFmpeg、ffprobe 和 Python 3 的宿主机执行以下命令。

```bash
python3 -B sglang/benchmark/erase/verify.py --csv output/sglang_verify.csv
python3 -B sglang/benchmark/erase/verify.py --model wan2.2 --cases 01,02
```

校验器核对模型、种子、卡数和步数，比较整个文件的 SHA-256，并按原像素格式解码比较每帧、时间戳、音频包及流属性。保留高位深 ProRes 的透明通道。媒体不一致时退出码非零。加速比用原版累计时间除以 SGLang 累计时间。两端均从模型就绪后开始计时，包含本地输入准备、推理、混流和写出，排除容器启动、模型加载、外部描述服务和云存储网络传输。

单独测试线上接口流程可以用下面的命令。`smoke` 在断网容器内用回环地址模拟对象存储与回调，以 LTX 运行 3 步，检查双向推理、掩码合并、并发拒绝、回调、音频、帧数和模型启停。该测试单独使用空闲卡，耗时不计入 50 步对照。

```bash
GPU=6,7 bash sglang/benchmark/erase/run.sh smoke ltx

docker run --rm --network none --entrypoint /sglang/controller/bin/python3 \
  hub.imgo.tv/argon/video_inpainting:0.2.7-slim-sglang \
  -B /sglang/python/sglang/multimodal_gen/test/unit/test_erase_pipeline.py -v
```

## 调度与计算边界

[服务入口](../../../benchmark/erase/serve.py) 通过 `launch_server` 显式选择 [VideoErasePipeline](../../../python/sglang/multimodal_gen/runtime/pipelines/video_erase_pipeline.py)，不改变通用 Wan、LTX 或 FaceSwap 模型的匹配。SGLang 控制端运行 Python 3.12、PyTorch 2.14.1 和 CUDA 13.0，负责 HTTP 接入、任务互斥、进度、取消和流水线调度。调度器配置 `num_gpus=1`，每个实例管理一个模型组。

[流水线](../../../python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/erase.py) 分成准备、推理和混流三步。模型组用基础镜像的 Python 3.11、PyTorch 2.5.1、CUDA 12.4 和 FlashAttention，每张选中 GPU 驻留一个进程，运行 V3 的模型装配器、预处理、采样与后处理。进程组用 torch.distributed 和 xDiT，实际并行度取 `GPU` 列表长度。`RAY_WORLD_SIZE` 沿用 V3 参数名，运行时无需启动 Ray 集群或原版 HTTP 服务。

首个模型进程统一生成掩码边界框和高分辨率分块信息，各卡共用结果。模型对象只初始化一次，使用 V3 的锁页权重选项减少反复换出，按窗口保留原版重叠逻辑和采样计算。混流优先使用 V3 附带的 FFmpeg，复制视频流和原始可选音轨。
