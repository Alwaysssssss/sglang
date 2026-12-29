# 在 SGLang Diffusion 中运行视频擦除

`VideoErasePipeline` 支持 Wan2.2、LTX-Video-0.9.5 和 [Wan DMD 四步蒸馏模型](DMD.md)。调用方继续使用 V3 的 `POST /generate`。服务按实例选择模型，各实例可以分别部署在不同端口。

业务接入请阅读 [视频擦除 API 文档](API.md)，其中包含请求字段、视频和掩码格式、对象存储、回调接收示例及错误处理。也可导入 [OpenAPI 3.1 接口定义](openapi.yaml)。

模型、推理代码、掩码处理、分块、双向合成和 TeaCache 系数随 SGLang 镜像交付。构建和运行都无需原工程源码。镜像构建时卸载基础环境里的 Ray、xfuser 和 yunchang。两个 Python 环境均不依赖 xDiT。

[Wan2.2 与 LTX 验收记录](RESULTS.md)列出了 16 个请求的逐条耗时、精度校验、冷启动和主存峰值。[DMD 部署与验收](DMD.md)介绍了两套生成器权重、原始算法复现、全片回放和逐帧 SSIM 校验。

以下命令在含有 `deploy_erase_sglang.md` 的工作区根目录执行。脚本也支持从其他目录调用，默认用 SGLang 仓库的父目录作为工作区。

## 构建与启动

需要 Linux x86_64、uv、支持 BuildKit 命名上下文的 Docker、NVIDIA Container Toolkit 和支持控制端 CUDA 13 的驱动。本地已有基础镜像 `hub.imgo.tv/argon/video_inpainting:0.2.7-slim` 时，Docker 构建阶段可以断网。首次准备控制端、DMD 和对象存储依赖需要 uv 缓存或可用的软件源。

构建需要两个可在基础镜像内直接运行的 Linux x86_64 工具 `ffmpeg` 和 `ffprobe`，版本为 7.1。构建脚本从 `ERASE_FFMPEG_DIR` 复制这两个文件，默认位置为 `${XDG_CACHE_HOME:-$HOME/.cache}/sglang/ffmpeg-7.1`，本机已就绪。验收所用工具的 SHA-256 如下。

| 工具 | SHA-256 |
| --- | --- |
| `ffmpeg` | `689d0354daed48eb79e6b6f983884d5e03709f13fcf0fbe5a214cfe986dd4701` |
| `ffprobe` | `4392c58541303b043611341bcfe215b131ef97abd4984d6171b36ed763a343cd` |

混流阶段使用镜像内 `/opt/ffmpeg-7.1/ffmpeg` 复制音视频流，支持 MP4 内的 PCM 音轨。模型内部使用基础镜像的 FFmpeg 编解码，运行容器无需另外挂载工具。

服务使用 `libx264` 写出 H.264 视频。若输入为帧内编码且输出为 H.264，服务使用 `g=1`、`crf=14`，其他情况沿用源视频的码率。若编码器在启动阶段写入失败，服务会尝试用 `libx264` 和 `crf=18` 重试一次，重放已缓存的帧。回退后的视频编码格式可能与源文件不同。

```bash
bash sglang/benchmark/erase/build.sh
python3 -B sglang/benchmark/erase/check_runtime.py

# 选用对应实例，下面的命令分别占用两张 GPU
bash sglang/benchmark/erase/run.sh serve wan2.2
PORT=7786 bash sglang/benchmark/erase/run.sh serve ltx

docker logs -f sglang-erase-wan2.2
curl -fsS http://127.0.0.1:7785/healthz
curl -fsS http://127.0.0.1:7786/healthz
```

构建脚本将控制端、SGLang 源码及运行脚本写入本地镜像 `hub.imgo.tv/argon/video_inpainting:0.2.7-slim-sglang`。控制端复用 [FaceSwap 锁定的依赖](../../../benchmark/faceswap/controller-py312.lock)，默认缓存目录为 `~/.cache/sglang/faceswap-controller-py312`，可用 `SGLANG_CONTROLLER_ROOT` 指定。构建时不复制业务配置、模型权重或样例。[镜像检查脚本](../../../benchmark/erase/check_runtime.py) 在断网、无源码挂载的容器中检查两个解释器中不可用的旧依赖，并核对镜像与工作区中擦除代码、系数文件的 SHA-256。可以在回放运行中增加 `--replay 容器名`，同时检查网络模式、挂载目录和读写权限。

| 脚本参数 | 模型版本 | 默认物理 GPU | 宿主机权重目录 |
| --- | --- | --- | --- |
| `wan2.2` | `wan2.2` | 0、3 | `code_online/checkpoint-step00105000` |
| `ltx` | `ltx0.9.5` | 6、7 | `LTX-Video-0.9.5` |
| `dmd` | `dmd` | 0 | Wan2.2 基础组件和 `code_online/dmd/database_onlygen_step600` |
| `dmd-try4` | `dmd-try4` | 3 | Wan2.2 基础组件和 `code_online/dmd/try4_step600` |

运行时只读挂载所选的权重目录到 `/weights`，可写结果目录为 `/results`。Wan2.2 默认路径中的 `code_online` 只用于定位权重，用 `WEIGHTS` 可指定其他目录。DMD 还会只读挂载所选生成器目录到 `/dmd`，可用 `DMD_ROOT` 覆盖默认的 `code_online/dmd` 根目录。离线回放额外只读挂载归档数据到 `/data`。在线服务按需只读挂载配置到 `/etc/sglang/erase`，例如 `ERASE_CONFIG_DIR=/srv/erase/config bash sglang/benchmark/erase/run.sh serve wan2.2`。默认绑定 `127.0.0.1`，请在可信网络内提供访问并为控制接口配置鉴权。

| 环境变量 | 用途 |
| --- | --- |
| `ERASE_WORKSPACE`、`WEIGHTS` | 覆盖工作区、权重目录，使用宿主机绝对路径 |
| `ERASE_CONFIG_DIR` | 只在 `serve` 模式使用。可按需提供 `mos.json`、`cos.json` 和 `openai.json`，保留 V3 的 JSON 结构 |
| `QUANT_ATTN_PROCESSOR` | Wan2.2 和 LTX 默认启用 SageAttention FP8 自注意力。设为 `false` 使用 FlashAttention，数值和计时可能变化 |
| `IMAGE`、`NAME`、`GPU` | 覆盖镜像标签、容器名、物理卡号列表。每个容器独占选中的卡 |
| `BIND`、`PORT` | 默认 `127.0.0.1` 和 `7785`，容器端口始终为 `7785` |
| `SEED`、`NUM_INFERENCE_STEPS` | 服务级随机种子和采样步数。Wan2.2 和 LTX 默认 `42` 和 `50`。DMD 种子默认 `24`，固定 `4` 步 |
| `PIN_MEMORY` | Wan2.2 和 LTX 默认 `true`，将静态权重保存在锁页主存。主机内存有限时可设为 `false`，权重换出开销会增加 |
| `ENVIRONMENT` | `dev` 使用 V3 测试回调地址，其他值沿用生产地址。显式 `callbackUrl` 优先 |
| `CASES`、`OUT`、`REPLAY_TIMEOUT` | 回放编号、结果目录和回放客户端单条等待上限，默认全部、`output/sglang_<模型>` 和 7200 秒 |

停止实例并释放卡后再运行同一组卡的回放。

```bash
docker stop sglang-erase-wan2.2 sglang-erase-ltx
docker rm sglang-erase-wan2.2 sglang-erase-ltx
```

## V3 接口

初次联调可从 [快速接入](API.md#快速接入) 开始。提交前请先登记任务并配置[回调接收地址](API.md#任务回调)。回调体不含 `taskId`，建议将任务 ID 放在回调 URL 中。

[请求模型](../../../python/sglang/multimodal_gen/runtime/erase/protocol.py) 的 36 个字段沿用 V3 的拼写、类型和默认值。必填项为 `taskId`、`videoUrl`、`masks`、`bboxs` 和 `scenes`。视频、掩码和边界框使用对象存储键，场景采用左闭右开的帧区间。下面只展示请求格式，线上调用需换成实际对象键并设置回调。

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

- `minioConfig` 优先。缺省时按 `storage` 读取独立配置目录内的 `mos.json` 或 `cos.json`。服务端下载输入、上传同目录的 `*_result_<毫秒时间戳>.<原扩展名>`，并在回调中返回对象键。
- `prompts` 按场景顺序传入。线上留空时从 `openai.json` 读取描述服务配置，依次尝试 `openai`、`openai_bak`、`huoshan4o` 和其余有效配置。请求自带 `prompts` 和 `minioConfig` 时，启动不需要配置目录。请求 `seed` 原样接收，推理处理器按 V3 行为用服务级 `SEED` 初始化。
- 可继续使用 `mask_union`、`ref_frame_idx`、`ref_overlap_frames`、`overlap_frames` 以及原版的膨胀、颜色校正、动态 CFG 和 TeaCache 字段。双向推理先处理较长片段，另一段复用重叠帧，合并后恢复原音轨。
- [掩码稳定](API.md#掩码裁剪与合成)默认关闭。`stabilize_mask_shape` 使用 5 帧滑动并集，`stabilize_mask_union` 使用整个推理窗口的有效帧并集。两项同时开启时只使用后者。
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

结果在 `output/sglang_wan2.2` 和 `output/sglang_ltx`。每条包含 `result.mov` 或 `result.mp4` 和记录引擎标识、注意力量化选项、模型、卡号、步数、种子、时间的 `run.json`。脚本将服务日志写入 `output/logs`，回放结束后清理容器。已完成且配置相符的样本会跳过。缺少 `engine=sglang-erase` 标识的旧结果会触发配置不匹配提示。更换模型文件、输入或代码后要重新计时，请用新的 `OUT` 目录。

对照目录为 `output/origin_wan2.2` 和 `output/origin_ltx`。在安装了 FFmpeg、ffprobe 和 Python 3 的宿主机执行以下命令。

```bash
python3 -B sglang/benchmark/erase/verify.py --csv output/sglang_verify.csv
python3 -B sglang/benchmark/erase/verify.py --model wan2.2 --cases 01,02
```

校验器核对模型、种子、卡数和步数，比较整个文件的 SHA-256，并按原像素格式解码比较每帧、时间戳、音频包及流属性。保留高位深 ProRes 的透明通道。媒体不一致时退出码非零。加速比用原版累计时间除以 SGLang 累计时间。两端均从模型就绪后开始计时，包含本地输入准备、推理、混流和写出，排除容器启动、模型加载、外部描述服务和云存储网络传输。

单独测试线上接口流程可以用下面的命令。`smoke` 在断网容器内用回环地址模拟对象存储与回调，以 LTX 运行 3 步，检查双向推理、掩码合并、并发拒绝、回调、音频、帧数和模型启停。该测试单独使用空闲卡，耗时不计入 50 步对照。

```bash
GPU=6,7 bash sglang/benchmark/erase/run.sh smoke ltx

# CPU 测试覆盖接口、掩码稳定、编码回退、DMD 采样和双进程 Gloo 通信
docker run --rm --network none --entrypoint /sglang/controller/bin/python3 \
  hub.imgo.tv/argon/video_inpainting:0.2.7-slim-sglang \
  -B -m unittest discover -s /sglang/python/sglang/multimodal_gen/test/unit -p 'test_erase_*.py' -v
```

## 调度与计算边界

[服务入口](../../../benchmark/erase/serve.py) 通过 `launch_server` 显式选择 [VideoErasePipeline](../../../python/sglang/multimodal_gen/runtime/pipelines/video_erase_pipeline.py)，不改变通用 Wan、LTX 或 FaceSwap 模型的匹配。SGLang 控制端运行 Python 3.12、PyTorch 2.14.1 和 CUDA 13.0，负责 HTTP 接入、任务互斥、进度、取消和流水线调度。调度器配置 `num_gpus=1`，每个实例管理一个模型组。

[流水线](../../../python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/erase.py) 分成准备、推理和混流三步。每张选中 GPU 驻留一个[模型进程](../../../python/sglang/multimodal_gen/runtime/erase/worker.py)。DMD 在单卡上使用控制端的 Python 3.12 和独立依赖目录。Wan2.2 和 LTX 使用基础镜像中的 Python 3.11、PyTorch 2.5.1 和 CUDA 12.4，保留已验证的 BF16、W8A8 文本编码与 FP8 注意力计算。控制端通过本机管道传递任务、进度和错误。工作进程只从镜像内的 `sglang/multimodal_gen/runtime` 导入擦除包。脚本根据 `GPU` 列表设置 `ERASE_WORLD_SIZE`。

[并行实现](../../../python/sglang/multimodal_gen/runtime/erase/engine/parallel.py) 直接使用 `torch.distributed`。Wan2.2 和 LTX 默认使用双卡序列并行，按视频 token 维切分潜变量、条件和位置编码，文本在各卡保留完整副本。自注意力用 NCCL `all_to_all_single` 交换序列和注意力头分片，使每卡计算一部分头的完整序列，再反向交换。去噪结束后用 `all_gather` 恢复整段潜变量。默认动态 CFG 分支在每卡本地执行。Gloo 用于 CPU 数据和双向片段控制消息。

第一个进程直接根据 COCO 游程编码计算每帧外接框，按需生成高分辨率分块信息，各卡共用。双向推理在本地完成切片、倒放、裁去上下文和拼接。每个窗口保留原采样顺序、重叠策略和校准系数。模型常驻，锁页主存减少权重往返 GPU 时的开销，常驻对象从周期性垃圾回收扫描中移出。总耗时对照包含这些改动，未单独测量每项优化的贡献。
