# Wan2.1 14B VSR 使用与验证

本模型的基础组件目录是 `model_path`，teacher merged 是 `base_transformer`，student adapter 是 `lora_dir`。默认原比例 2K 桶，不是固定 ×4。原生模型实现保留源自定义 DiT/VAE；PP、其他 sampler/CFG、通用缓存、量化与优化不在该入口范围。DiT 权重使用框架现有 LayerwiseOffloadManager，Python/CLI 默认开启；`--no-dit-layerwise-offload` 关闭，`--dit-offload-prefetch-size` 与通用参数语义相同。VAE 因果缓存的 park/load 独立保留。

## 推理权重大小

2026-11-30 按本机推理配置核对，启动时读取的 12 个 `.safetensors` 文件共 **58.78 GB（54.74 GiB）**。下表路径对应服务示例中的容器挂载点，大小按文件字节数统计，1 GB = 10⁹ 字节。[权重目录配置](benchmark_dual.sh#L8-L11)

| 组件 | 权重位置 | 文件数 | 字节数 | 大小 |
| --- | --- | ---: | ---: | ---: |
| VSR DiT 主干（已合并的 teacher，step 2600） | `/models/teacher/transformer/` | 4 | 32,848,285,288 | 32.85 GB |
| UMT5 文本编码器 | `/models/wan21/text_encoder/` | 5 | 22,723,671,744 | 22.72 GB |
| Student LoRA（`dmd_v4_euler_step300`） | `/models/student/lora/adapter_model.safetensors` | 1 | 1,436,660,704 | 1.44 GB |
| CLIP 视觉编码器 | `/models/wan21/image_encoder/` | 1 | 1,264,217,760 | 1.26 GB |
| Wan VAE（编码和解码共用） | `/models/wan21/vae/` | 1 | 507,591,892 | 0.51 GB |
| **合计** | | **12** | **58,780,427,388** | **58.78 GB** |

DiT 主干和 Student LoRA 两项合计 **34.28 GB**。启动时程序从 teacher 目录加载 DiT 并合入 LoRA，基础 Wan 目录只提供表中的三个编码器组件及其配套文件。UMT5 生成提示词嵌入后即释放，显存峰值需按运行配置单独测量。[DiT 与 LoRA 加载逻辑](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py#L507-L522) · [UMT5、VAE 与 CLIP 加载逻辑](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py#L753-L769)

## 环境

开发容器使用 `/workspace/sglang/python`，设置：

```sh
export PYTHONPATH=/workspace/sglang/python
export NUMPY_MADVISE_HUGEPAGE=0
export LD_LIBRARY_PATH=/opt/conda/lib/python3.11/site-packages/nvidia/cu13/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
```

保留参考 torch 2.11.0+cu128 / diffusers 0.36.0 / transformers 4.57.3。额外依赖见 `wan21_14b_runtime_extra.txt`；其中 CUDA13 库用于加载 SGLang kernel wheel，源模型仍使用 cu128 PyTorch。无需修改原参考容器。`Dockerfile.wan21_14b` 从仓库根构建，基础镜像必须事先在本地存在；构建与发布状态以结果报告为准。

从 SGLang 仓库根目录构建，只传入代码和依赖文件：

```sh
tar -cf - python \
  docs_always/add_new_mode/add_vsr/wan21_14b/Dockerfile.wan21_14b \
  docs_always/add_new_mode/add_vsr/wan21_14b/wan21_14b_runtime_extra.txt \
  | docker build -t sglang-vsr-wan21-14b:20261125 \
      -f docs_always/add_new_mode/add_vsr/wan21_14b/Dockerfile.wan21_14b -
```

以下为本机路径的 R1 服务示例；选择有足够显存的 GPU，并为单 worker 预留最多 128 GiB 主存。模型目录和输入只读挂载，镜像内已包含推理代码：

```sh
mkdir -p output_results/wan21-service
docker run --rm --name wan21-vsr-service --gpus '"device=0"' --ipc=host \
  -p 127.0.0.1:5411:30000 \
  -v /afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers:/models/wan21:ro \
  -v /afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/outputs_wan21/teachers/sr_ar_mix_r128_sta_s06_degE__step_2600__lora:/models/teacher:ro \
  -v /afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/ckpts/dmd_v4_euler_step300:/models/student:ro \
  -v /afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/test-data-v1:/workspace/vsr-source/test-data-v1:ro \
  -v "$PWD/output_results/wan21-service":/output \
  sglang-vsr-wan21-14b:20261201-vae \
  python -m sglang.multimodal_gen.runtime.wan21_vsr.cli serve \
  --model-path /models/wan21 --lora-dir /models/student/lora \
  --base-transformer /models/teacher --train-args /models/student/train_args.json \
  --dit-layerwise-offload --dit-offload-prefetch-size 1 \
  --vae-stream-tiling decode --vae-cache-offload cpu \
  --host 0.0.0.0 --port 30000 --output /output
```

本机示例使用 12 月 1 日版。R1 的启用条件和验收结果见[已实现的无损加速](opt/已实现的无损加速.md)，早期迁移结果见[验证报告](wan21_14b_results.md)。

## CLI 与 Python

### L40S 的 DiT 启动配置

采用 Wan21 的默认策略：DiT 逐层卸载，常驻 0 层，预取 1 层。`restore` 和 `serve` 的显式参数为 `--dit-layerwise-offload --dit-offload-prefetch-size 1`。若启动环境沿用了之前的实验配置，在启动 worker 前清除以下覆盖项；使用 Docker 时，从容器的 `-e` 参数或 env 文件中去掉相应覆盖。

```sh
unset SGLANG_VIDEOEDIT_RESIDENT_LAYERS SGLANG_VIDEOEDIT_OVERLAP_PREFETCH SGLANG_VIDEOEDIT_AUTO_RESIDENCY
```

worker 启动日志中可核对 `num prefetched layer: 1`、`resident_layers=0` 和 `overlap_prefetch=False`。

### 单张 L40S 的 R1 加速配置

逐位对齐的单卡配置使用窗内条件 K/V 缓存、DiT 输入和残差缓冲复用，以及 VAE 解码预取。第一批冻结源码为 596.56 秒/片。增加 DiT K/V 权重拆包的配置在同一主片测得 587.53 秒/片，两端逐位对齐。实验配置另启全层 FP8 FFN、融合 Norm1、末窗速度复用、VAE decoder 静态编译和 CLIP 提前返回。每次用独立容器或独立 shell 启动新 worker，并只载入一份 env。下面用 Bash 子 shell 清除可能继承的 VSR 实验覆盖项，再加载无损配置。测试实验组合时可将文件名改为 `r1_single_experimental.env`。[单卡无损拆包配置](opt/r1_single_split_kv.env) · [拆包和留卡实测](opt/single_kv_tile_results.md) · [第一批配置](opt/r1_single.env) · [单卡实验配置](opt/r1_single_experimental.env) · [冻结源码的测量记录](opt/dit_batch_r1_20261201.md) · [实验组合的整片时间与画质](opt/single_combined_results.md)

```bash
(
  for setting in "${!SGLANG_WAN21_VSR_@}" "${!VSR_FLEX_@}" "${!VSR21_@}"; do
    unset "$setting"
  done
  unset VSR_X264_PRESET SGLANG_VIDEOEDIT_RESIDENT_LAYERS SGLANG_VIDEOEDIT_OVERLAP_PREFETCH SGLANG_VIDEOEDIT_AUTO_RESIDENCY
  set -a
  source docs_always/add_new_mode/add_vsr/wan21_14b/opt/r1_single_split_kv.env
  set +a
  python -m sglang.multimodal_gen.runtime.wan21_vsr.cli restore \
    --model-path /models/wan21 --base-transformer /models/teacher \
    --lora-dir /models/student/lora --train-args /models/student/train_args.json \
    --vae-stream-tiling decode --vae-cache-offload cpu --vae-tile 960 --vae-tile-overlap 128 \
    --input /workspace/vsr-source/test-data-v1/wechat_20260806_140526.mp4 \
    --output /output/single.mp4 --x264-preset "${VSR_X264_PRESET:-slow}"
)
```

Docker 可用 `--gpus device=5 --env-file <配置文件>` 启动 worker。x264 是请求参数，实验配置对应 Python 的 `restore(..., x264_preset="fast")` 或 HTTP 请求体的 `"x264_preset": "fast"`。无损配置使用 `slow`。两档均使用 CRF 12。末窗复用保留了全部三个 Euler 积分区间，121 帧样例的第 15 个区间沿用第 14 次 DiT 的速度输出。

### 两张 L40S 的阶段重叠与固定 tile 解码

使用含本仓库当前 Wan21 runtime 的环境，保留一个 SGLang worker。以下 Bash 示例从仓库根目录启动，模型路径沿用上文的容器挂载。Docker 启动时可用 `--gpus '"device=4,6"'` 暴露两张卡，此时容器内使用编号 0、1。直接在宿主机运行时，先将模型和输入输出参数改为宿主路径，并设置 `CUDA_VISIBLE_DEVICES=4,6`。已准入的双卡请求由第一张卡运行 DiT，第二张卡运行 VAE 和 CLIP。[两卡完整配方](opt/r1_stage_overlap.env)

先准备公共参数，并加载已验收的 960/128、五窗组合。`restore` 每次创建新 worker；HTTP 服务需在改变环境后重启进程。

```bash
set -a
. docs_always/add_new_mode/add_vsr/wan21_14b/opt/r1_stage_overlap.env
set +a
cli=(python -m sglang.multimodal_gen.runtime.wan21_vsr.cli restore
     --model-path /models/wan21 --base-transformer /models/teacher
     --lora-dir /models/student/lora --train-args /models/student/train_args.json
     --vae-stream-tiling decode --vae-cache-offload cpu --vae-tile 960 --vae-tile-overlap 128
     --input /workspace/vsr-source/test-data-v1/wechat_20260806_140526.mp4)
```

| 调度 | 启动命令 | 实际行为 |
| --- | --- | --- |
| DiT/VAE 阶段重叠 | `SGLANG_WAN21_VSR_DUAL_TILE=0 "${cli[@]}" --output /output/overlap.mp4` | 将准入的 5 个窗口全部编码后，DiT 运算下一窗时，另一卡解码上一窗。 |
| 全片预编码，双卡各解码 3 个 tile | `SGLANG_WAN21_VSR_STAGE_OVERLAP=0 SGLANG_WAN21_VSR_DUAL_TILE=1 "${cli[@]}" --output /output/tiles.mp4` | 1440×2560 生成网格、960/128 分块，离线组容量要覆盖本片全部窗口。示例 121 帧正好 5 窗。每张卡持有一份 decoder 权重，并保留三个 tile 各自的因果历史。 |
| 恢复双卡逐窗串行 | `SGLANG_WAN21_VSR_STAGE_OVERLAP=0 SGLANG_WAN21_VSR_DUAL_TILE=0 SGLANG_WAN21_VSR_OFFLINE_WINDOWS=0 "${cli[@]}" --output /output/serial.mp4` | 每窗在两卡间交接，单个 VAE 卡完成解码。 |
| 恢复单卡逐窗 | `env -u SGLANG_WAN21_VSR_VAE_DEVICE SGLANG_WAN21_VSR_STAGE_OVERLAP=0 SGLANG_WAN21_VSR_DUAL_TILE=0 SGLANG_WAN21_VSR_OFFLINE_WINDOWS=0 "${cli[@]}" --output /output/single.mp4` | 当前可见的第一张卡承载 DiT、CLIP 和 VAE。 |

生产双卡入口的实测几何条件为横屏生成高×宽 1440×2560、裁切输出 1440×2508、121 帧和 960/128 解码分块。每窗 9 个 latent，五窗的起点依次为 0、7、14、21、28，后四窗各携带 2 个前缀。双卡配方使用两张 L40S、BF16、显式 CPU VAE 缓存、DiT 逐层卸载并预取一层、28,800 token 分块和原生 decoder forward。阶段重叠及双卡 tile 均要求离线组覆盖全片；同时启用两个开关会采用阶段重叠。使用表中的第三行可在合格桶上显式选择同步分卡。

竖屏、其他生成或裁切尺寸、帧数或窗数组不同、组容量不足，以及不满足上述设备或运行配方的请求，均由该 worker 将 VAE、FP32 CLIP 放至 DiT 主卡，按请求的原尺寸、帧数、种子逐窗处理。后续请求会重新判定。sidecar 的 `configured_vae_device`、`vae_device`、`stage_fallback_reason`、`offline_group_size` 和两组 `*_requested` / `*_active` 字段记录实际调度。单卡回退时 `stage_transferred_bytes=0`，该计数只含阶段间的激活传输；`dual_tile_bytes` 单列双卡 tile 搬运。完整验收记录列出实测素材和种子。[按请求准入与回收](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py) · [逐帧及整片验收](opt/parallel_execution_results.md)

### 35 GiB 显存预算下的历史对照

在镜像 `sglang-vsr-wan21-14b:20261130` 中，两组在同一张 L40S 顺序运行，各跑一次同一段 50 帧、两个窗口的视频，生成画幅为 2560×1440。下表取两个窗口的 PyTorch 峰值分配显存，耗时为两窗合计。

| 指标 | 常驻 0 层、解码块 960 | 常驻 20 层、解码块 1440 |
| --- | ---: | ---: |
| DiT 峰值 / GiB | 19.14 | 34.19 |
| DiT 每窗口权重加载次数 / CPU 到 GPU 传输量 | 121 次 / 91.03 GiB | 81 次 / 60.94 GiB |
| DiT 耗时 / 秒 | 220.77 | 225.83 |
| VAE 每窗口解码块数 | 6 | 2 |
| VAE 解码峰值 / GiB | 15.83 | 28.10 |
| VAE 解码耗时 / 秒 | 57.60 | 42.78 |
| 请求耗时（不含模型加载）/ 秒 | 325.13 | 315.76 |

35 GiB 是这组输入的调参目标。显存随尺寸和配置变化。改变解码块会改变画面，两组视频编码前的 8 位 RGB 通道平均绝对差为 0.185，最大绝对差为 26，PSNR 为 54.93 dB。需要复现原 R1 解码网格时使用块长 960。本次两组均采集了原始 RGB，各一次计时，仅供比较。[测量汇总](../../../../output_results/vsr_wan21_14b/stage-budget-r1-mPPmM4/comparison.json)

### 保留 960 分块的解码加速

保留 `--vae-stream-tiling decode --vae-tile 960 --vae-tile-overlap 128 --vae-cache-offload cpu`。通过 worker 的环境变量 `SGLANG_WAN21_VSR_DECODE_OPT` 选择模式，Docker 通过 `-e` 传入。2026-12-01 版默认使用 `terminal`，11 月 30 日镜像默认使用 `none`。

| 值 | 分块解码行为 |
| --- | --- |
| `none` | 每窗计算融合权重，按原顺序搬运该块的因果卷积缓存。 |
| `terminal` | 沿用 `none` 的融合与串行读取。使用 CPU 缓存卸载时，末窗每个空间块用完即释放该块的解码状态，省去最后一次回存。 |
| `blend` | 首窗计算 6 块的融合权重和逐像素权重和，后续同尺寸窗口复用。乘法和加法仍分别执行，复用临时张量的存储。 |
| `prefetch` | 在 `blend` 基础上，从第二窗开始，在当前块解码时将下一块的锁页 CPU 缓存搬入 GPU。最后一窗解完每块后释放该块的卷积状态。预取需要开启 CPU 缓存卸载与 CUDA 分块解码。 |

在同一张 L40S 上用真实 121 帧视频的五个 student 输出窗口交错重放，固定 1440×2560、BF16、块长 960 和重叠 128。下表解码时间排除哈希和回读，显存取仅加载 VAE 的回放进程的 PyTorch 分配峰值。全部测量轮次的 121 帧 FP32 RGB 均逐帧匹配基线。[回放程序](benchmark_decode_replay.py) · [三轮耗时与显存](../../../../output_results/vsr_wan21_14b/decode-replay-BOcXs6/summary.json)

| 指标 | 原始解码 | `prefetch` |
| --- | ---: | ---: |
| 三次热态解码耗时 / 秒 | 131.48、114.11、117.69 | 113.26、111.34、114.65 |
| 热态中位数 / 秒 | 117.69 | 113.26 |
| 末窗耗时中位数 / 秒 | 5.55 | 3.55 |
| 缓存双向搬运总量 / GiB | 219.18 | 194.83 |
| 独立解码器峰值 / GiB | 11.62 | 15.46 |

热态解码中位数下降 **3.77%**，末窗中位数下降 **35.94%**。宿主机存在共享负载，三轮用时均保留。单独使用 `blend` 的两轮为 114.95 秒和 134.04 秒，尚未观察到稳定提速。末窗后资源记录中的活动因果缓存会减少，锁页缓冲区可以保留到请求结束。[逐窗记录](../../../../output_results/vsr_wan21_14b/decode-replay-BOcXs6/final-record.json) · [补充交错对照](../../../../output_results/vsr_wan21_14b/decode-replay-BOcXs6/extra-record.json)

另在一张 L40S 上先后启动两个独立 worker，走完整推理、校色、编码和封装流程。两次编码前的 121 帧 RGB 哈希全部匹配，成品 MP4 的 SHA256 相同。全流程峰值分配显存从 34.15 GiB 变为 34.18 GiB。两次 Decode 合计分别为 165.54 秒和 136.13 秒，差异主要来自首窗，评估常规收益请使用上表的三轮热测。两次请求均成功写出，关闭 worker 时均触发了退出超时后的强制回收。[全流程对照](../../../../output_results/vsr_wan21_14b/decode-e2e-TFIMdA/comparison.json)

本机镜像为 `sglang-vsr-wan21-14b:decode-prefetch-20261130`。启动容器时传入 `-e SGLANG_WAN21_VSR_DECODE_OPT=prefetch`，服务参数沿用上面的 960 分块配置。该镜像内 Wan21VSR 的 58 项单测在 L40S 上全部通过。[镜像标识](../../../../output_results/vsr_wan21_14b/decode-e2e-TFIMdA/package-image-id.txt) · [镜像内测试](../../../../output_results/vsr_wan21_14b/decode-e2e-TFIMdA/packaged-unit.log)

### 调用示例

```sh
python -m sglang.multimodal_gen.runtime.wan21_vsr.cli restore \
  --model-path /models/wan21 \
  --lora-dir /models/student/lora \
  --base-transformer /models/teacher \
  --train-args /models/student/train_args.json \
  --input /workspace/vsr-source/test-data-v1 \
  --output /output/restored-r1 \
  --dit-layerwise-offload --dit-offload-prefetch-size 1 --vae-cache-offload cpu \
  --vae-stream-tiling decode --vae-tile 960 --vae-tile-overlap 128
```

R0 使用 `--vae-stream-tiling none`，与 R1 分目录记录，不自动回退。CLI 的 `--output-format`、Python 的 `output_format` 和 HTTP JSON 的 `output_format` 均接受 `source`（默认）或 `mp4`。

| 设置 | 输入 `clip.mov` | 输入 `clip.webm` |
| --- | --- | --- |
| `source` | `clip.mov` | `clip.webm` |
| `mp4` | `clip.mp4` | `clip.mp4` |

单文件保留指定的输出文件名主体，按所选模式设置后缀。例如 `--input clip.mov --output restored.mp4` 默认写出 `restored.mov`，加 `--output-format mp4` 则写出 `restored.mp4`。目录输入对每个文件单独选择容器并保留相对目录，目标路径冲突会提前报错。支持 MP4、MOV、M4V、MKV、WebM、AVI、FLV、TS、MPG、MPEG、WMV。已知后缀用于选取容器，单文件或 URL 缺少可识别后缀时从媒体内容探测。画面经过超分后重新编码，例如 WebM 使用 VP9。音轨默认优先复制，必要时按目标容器转码。

已提交且可读取的输出默认跳过，`--overwrite` 显式重做。每项结果输出 JSON，任一项失败时 CLI 退出码为 1。

2026-11-25 的结果使用源卸载器和 Gloo，属于历史基线；恢复默认通信并复用框架卸载后的结果见 [组件复用验证](component_reuse.md)。

```python
from sglang.multimodal_gen.configs.pipeline_configs.wan21_vsr import Wan21VSRPipelineConfig
from sglang.multimodal_gen.runtime.wan21_vsr.api import Wan21VSR

config = Wan21VSRPipelineConfig(
    lora_dir="/models/student/lora",
    base_transformer="/models/teacher",
    train_args="/models/student/train_args.json",
    vae_stream_tiling="decode", vae_cache_offload="cpu",
)
with Wan21VSR("/models/wan21", config, "/output") as model:
    path = model.restore("/input/video.mp4", "/output/video.mp4")
```

Python 可通过 `Wan21VSR(..., dit_layerwise_offload=True, dit_offload_prefetch_size=1, pin_cpu_memory=True)` 设置通用卸载选项。Python/CLI 都经过 scheduler/worker，返回原生 pipeline 完成的文件，不再次编码。MP4 对应 `video.json`，其他格式对应 `video.mov.json` 等带容器后缀的旁侧文件。它们保存实际尺寸、帧数、FPS、配方、窗口资源和耗时。诊断可显式使用 `target_size="320x576"`、`max_frames=33`，但这些输出不作为正式 2K 验收。

## HTTP

```sh
python -m sglang.multimodal_gen.runtime.wan21_vsr.cli serve \
  --model-path /models/wan21 --lora-dir /models/student/lora \
  --base-transformer /models/teacher --train-args /models/student/train_args.json \
  --vae-stream-tiling decode --vae-cache-offload cpu \
  --host 0.0.0.0 --port 30000 --output /output/http-r1
```

上述部署示例宿主映射 `127.0.0.1:5411`；验收期间 R0/R1 独立容器分别使用 5412/5413。健康检查 `GET /health`。服务实例固定 student 与 R0/R1 模式，单任务接单。

`POST /v1/videos/restorations` 示例：

```json
{"taskId":"example-r1","video_input_path":"/workspace/vsr-source/test-data-v1/wechat_20260806_140526.mp4","timeout":3600}
```

也可将本地路径换成 `videoUrl`（二选一），下载后记录 SHA256。支持请求级 `target_size`（H×W，兼容 `target_resolution`）、`scale`、`max_frames`、`seed`、`color_fix`、`color_fix_max_gain`、`crf`、`video_bitrate`、`x264_preset`、`preserve_audio`、`output_format`。模型、文本/CFG、步网格、精度、卸载和解码模式固定在启动级；旧 VSR tile/color_ref 等字段明确拒绝。

提交响应 `{code,message,id}`：接受为 0，参数/重复 ID 为 1，忙碌为 2。已接受任务中的坏输入、下载或执行失败进入 `failed`。

- `GET /v1/videos/{id}`：复用原视频响应，返回状态、尺寸、文件路径或 URL；不新增模型专属字段。
- `GET /v1/videos/{id}/progress`：单调进度、终态及回调结果。
- `GET /v1/videos/{id}/content`：所选容器的视频文件；存储上传后使用返回的 URL。
- `DELETE /v1/videos/{id}`：标记取消，等待 worker 退出和资源清理后释放接单槽。

状态为 queued → running → completed/failed；取消期间为 cancelling，完成清理后以 failed 终结，沿用共享 API 的 `Request timed out.` 终因。timeout=-1 不限时，0 或小于 -1 拒绝；正值从接受提交起计，覆盖下载、推理、封装与上传完成检查。CUDA kernel 不会瞬间抢占，取消至少在每次 forward、解码/写帧、封装边界生效；FFmpeg pipe/wait 可中断。存储 SDK 正在执行的调用会在返回后检查取消和超时。

`callbackUrl`、`minioConfig`、`output_object_key`、`output_bucket` 使用共享视频存储/回调组件。回调失败独立记录，不改视频成功状态。真实外部服务集成与本地测试分开报告。

## 可重复检查

独立运行 `runtime/wan21_vsr/run_reference.py` 可以在不导入 SGLang 的情况下为源实现安装观测 tap。`VSR21_TRACE_DIR` 保存流式 RGB 和中间 tensor SHA256；原生按 request ID/输出 stem 分子目录，每个运行应使用新目录。正式性能测量关闭 tap。

`VSR21_TRACE_TENSORS=vae_encode,velocity,bridge_step` 可选择额外保存浮点 tensor，特殊选择器 `vae_decode_first` 只存每窗解码的前五帧。`VSR21_TRACE_MAX_BYTES` 控制整个进程的 dump 总量（默认 1 GiB）。比较器在两侧有相应 dump 时报告 MAE、RMSE、最大误差及位置、相对误差分位数，仍按原零误差门禁判定。

`verify_suite.py reference|native --decode none|decode --cases diagnostics,full,repeat --output ...` 包含短片边界、A→B→A、坏输入后恢复和完整视频。参考分支直接导入源仓库；原生分支使用 Python facade。

服务就绪后，在同一容器运行 `verify_http.py --prefix UNIQUE_ID --output /output/http-check --metadata-dir /output/http-r1/wan21-vsr --cases lifecycle,full`。脚本的本地 HTTP fixture 提供原视频字节、慢下载、失败下载、回调及 S3 协议 mock；后者不是实际外部云存储。完整测试包含本地路径和 URL 各一次 121 帧请求，失败后再测小尺寸恢复。隔离验收设备上可以显式增加 `--oom-reserve-gib 16`：辅助进程临时占用 16 GiB 显存，检查真实 OOM 终态，释放后再请求并核对状态恢复。

`verify_suite.py native --decode none|decode --cases benchmark --no-trace --output ...` 关闭所有对齐 tap，执行一次完整预热和三次完整计时；`benchmark.json` 保存均值、标准差、最小/最大耗时，每次结果记录编译缓存新增文件。模型冷启动和请求计时分开保存。

```sh
python python/sglang/multimodal_gen/runtime/wan21_vsr/compare.py REF_TRACE CAND_TRACE --output trace-comparison.json
python python/sglang/multimodal_gen/runtime/wan21_vsr/compare.py REF.mp4 CAND.mp4 --media --output media-comparison.json
```

`--media --media-pixels` 额外量化最终 MP4 解码 RGB 的逐帧 MAE/MSE/max/PSNR/SSIM。SSIM 使用 RGB 三通道平均、11×11 Gaussian（sigma=1.5）、population variance，并裁掉滤波边缘。

比较器采用预先冻结的同模式零误差门禁，返回非零表示失败。不得截齐不同帧数再比较。正式视频应为 2508×1440、121 帧、24 FPS、AAC 音轨；容器/音频时长略长于视频是源行为。
