# P1 单卡扩展优化

2026-12-19，MiniMax-H3 换脸，NVIDIA L40S，1024×576，seed 42。使用 `faceswap-l40s:service`，PyTorch 2.5.1+cu124、Triton 3.1.0、FlashAttention 2.7.0.post2。每个任务只使用一张卡。详见[测量结果和原始记录位置](H3_DIT_EXTENDED.json)。

**73 帧可优先试用 `DIT_OPT=extended`，90 帧可继续用 `DIT_OPT=tuned`。** 73 帧实测完整单步缩短 2.11%，90 帧未观察到稳定提速。频繁重启可单独启用启动缓存。只有允许直接复用相同请求的 H3 视频时，才启用结果缓存。

## 开启、覆盖与关闭

在 `sglang/` 执行。首次使用或从旧版升级时构建一次新版库。下列启动命令各选一条。修改选项后按[部署手册](cli/DEPLOY.md)重启。将 `--print` 放到 `P1` 前可以只查看命令。

```bash
bash benchmark/faceswap/sm89/build.sh
serve=docs_always/add_new_mode/add_faceswap/cli/serve.sh

# 试用扩展组合
GPU=0 DIT_OPT=extended CACHE_ENTRIES=2 bash "$serve" P1

# 以往的按形状调优组合，加上提前生成头像描述和跨进程启动缓存
GPU=0 DIT_OPT=tuned CACHE_ENTRIES=2 EARLY_DESCRIPTION=1 STARTUP_CACHE=all bash "$serve" P1

# 允许浮点差异时，单独测试第一层分段注意力与宽松归一化
GPU=0 DIT_OPT=extended STATIC_ATTENTION=1 RELAXED_NORM=1 bash "$serve" P1

# 关闭这一组扩展和以往的 DiT 预设，恢复原 P1
GPU=0 DIT_OPT=0 CACHE_ENTRIES=1 STARTUP_CACHE=off RETAIN_DESCRIBER=0 \
  EARLY_DESCRIPTION=0 CONTENT_CACHE=0 RESULT_CACHE_ENTRIES=0 bash "$serve" P1
```

[启动脚本](cli/serve.sh)默认保持原 P1。所有新增选项均可独立控制，详见[参数表](cli/cli_parameters.md#41-p1-扩展选项)。`DIT_OPT=0` 忽略内核覆盖项，启动、预处理和结果缓存分别控制。保留 `DIT_OPT=1` 与 [`DIT_OPT=tuned`](DIT_TUNED.md)。本版内核选项只适用于单卡 BF16。只使用启动或服务侧选项无需构建 SM89 库。

## 完整推理保留什么

在一次新的 H3 计算中，保留 29 次前向与调度更新、50 个 Transformer 块、BF16 权重、完整 K/V、原始画布和帧数。没有使用量化、近似跳步或稀疏注意力。已有的 AdaLN 表按层和时间索引，RoPE 按实际位置索引。每层各自的 Q/K 和随时间变化的调制仍然计算。算子分块、归约顺序或中间舍入可能造成浮点差异。

### `extended` 在 `tuned` 基础上开启的四项

| 开关 | 计算与回退 |
|---|---|
| `SM89_VARIANT=no_lse` | 继续计算全局 softmax，省掉推理时不使用的 LSE 写回。缺少符号或自检不通过时保留 FA2。可用 `base` 还原 |
| `INPLACE_QK=1` | Q/K 归一化和旋转直接写入投影结果。只允许已核实的独立 MMWeight 输出。共享、视图或不符合布局时另分配输出 |
| `FFN_EPILOGUE_MID=1` | 24,576 至 32,767 行额外启用融合上投影与 SwiGLU，行分组 48。按实际行数判断，普通层和末层可不同。21,991 行的单层对照慢 1.13%，未纳入 |
| `DYNAMIC_PREFIX=1` | 估算剩余显存，按前缀、首层固定媒体 QKV、可选的静态注意力顺序使用预算。保留 4 GiB 加每行 152 KiB 工作区，缓存上限 6 GiB。预算包含 PyTorch 池内未分配部分。关闭时使用原 256 MiB 前缀和 1 GiB QKV 门槛 |

### 需要显式开启的实验

- `STATIC_ATTENTION=1` 仅在第 0 层、同一请求内、RoPE 相同且 AdaLN 后的固定媒体行逐元素一致时使用。动态查询仍看全部 K/V。固定媒体查询分别计算对固定媒体和其余行的注意力，用 FP32 的 log-sum-exp 加权合并。分段输出已舍入至 BF16，会引入浮点差异。常见的 29 步中，第一步记录 QKV，第二步建立静态贡献，其余 27 步复用。预算不足、固定输入改变或 FA2 布局不兼容时走完整计算。
- `RELAXED_NORM=1` 允许 Q/K 与融合归一化采用不同的浮点求和顺序，保留 BF16 转换。90 帧的单步没有稳定加速。
- `SM89_VARIANT=prefetch SM89_WIDE_KV=32` 在 256×32 分块下双缓冲预取 K/V。其余分块按 `no_lse` 执行。合成输入上，362 帧普通层及末层对相同分块的静态基准分别节省 0.54% 和 1.04%，各 7/7 对更快。256×64 的 `no_lse` 普通层节省 0.32%，少写 27.28 MiB。比较使用同分块基准，不能据此推断 256×32 优于 256×64。
- `SM89_VARIANT=head_major` 支持直接写按头连续的 K，并整理 V。`grouped` 调整查询块调度顺序。两者未见稳定正收益。
- `FUSED_RESIDUAL_GEMM=1` 在注意力输出和 FFN 下投影融合门控残差。以第 0 层未合并 LoRA 的权重和随机 BF16 输入测试，90、362 帧注意力投影相关路径分别慢 0.36%、10.35%，下投影分别慢 11.02%、15.16%。22 帧实片调用 2,900 次且未回退。保留供单独复测。

### 服务与启动

| 配置 | 适合的工作负载与限制 |
|---|---|
| `EARLY_DESCRIPTION=1` | 解码首帧获取画布，将描述生成和 CPU 视频预处理重叠。首帧探测失败走完整解码，最终画布变化时重算 |
| `RETAIN_DESCRIBER=1` | 新头像频繁出现时保留 Qwen 的 GPU 副本。CPU 原件保留。仅在不超过 90 帧且上传后剩余显存至少为 14 GiB 加上帧桶长度乘以 96 MiB 时留存。长视频或低显存时释放 |
| `CONTENT_CACHE=1` | 同一可信实例内按已下载文件的内容、后缀及预处理参数匹配不同临时路径的独立视频。仍需下载，本地路径保持版本检查。素材缓存预算 128 MiB |
| `RESULT_CACHE_ENTRIES=2` | 同一可信进程内缓存已校验的 H3 输出视频。容量 0 至 32，合计最多 256 MiB。校验输入、实际引导视频、提示词、参考图、种子、帧计划、部署和采样设置。命中后在新目录写入独立副本，照常处理音频和交付。不同本地路径保持隔离 |
| `STARTUP_CACHE` 取 `adaln`、`lora` 或 `all` | 持久化 AdaLN 表或已合并的静态 LoRA 权重。默认 `off`。只在启动时读取，命中后不会再次叠加 LoRA |

**每个请求都必须实际跑 29 步时保持 `RESULT_CACHE_ENTRIES=0`。** 该选项和 `TRACE=1` 互斥。结果缓存命中时报告 `result_cache_hit=true`，实际前向次数和步数均为 0。服务不会把前次请求的耗时、目录或交付地址返回给本次请求。只在允许实例内共享输入的环境开启跨路径或结果复用。

持久化目录默认为 `${XDG_CACHE_HOME:-$HOME/.cache}/sglang/faceswap-h3`，可用 `FACESWAP_STARTUP_DIR` 指定本地高速盘。使用当前用户独占的 0700 目录。每套权重和配置使用约 39.2 GiB，旧版本需自行管理。按基础分片版本、LoRA 的顺序及系数、计算设置、实现版本和 AdaLN 配方隔离。写入临时目录、校验后发布，命中前检查各缓存文件的 SHA-256。损坏、缓存不可用或不匹配时重新计算。基础模型仍须存在。

## 实测

### 同一进程内的完整首步

用同一张卡、相同已合并 LoRA 的模型和第 0 步输入。分别预热一轮后，按 AB、BA 交替计时。CUDA Event 包含 50 层前向和权重等待。73 和 90 帧常驻 16 层，362 帧常驻 0 层。百分比按耗时中位数计算。不同实验的基准分别测量。

| 候选 | 对数 | `tuned` | 候选 | 候选更快 | 耗时变化 | 峰值已分配显存 GiB |
|---|---:|---:|---:|---:|---:|---:|
| 73 帧，`extended` | 6 | 10.507 s | 10.285 s | 6/6 | −2.11% | 28.29 → 27.55 |
| 90 帧，`extended` | 5 | 13.891 s | 13.943 s | 2/5 | +0.37% | 28.52 → 28.40 |
| 90 帧，另开 `RELAXED_NORM=1` | 5 | 13.541 s | 13.559 s | 1/5 | +0.13% | 28.52 → 28.40 |
| 362 帧，未缓存长片前缀 | 2 | 120.115 s | 119.371 s | 2/2 | −0.62% | 27.15 → 26.72 |

73 帧的中等长度 FFN 每步实际命中 49 层，FFN 中位耗时从 3.063 秒降到 2.896 秒。上表只有宽松归一化组的音视频目标预测发生变化，视频相对 L2 为 0.00832，音频为 0.01198。其余组两者最大绝对差均为 0。

前两组及 362 帧的成对测试使用修正前的预算估算，73、90 帧缓存已准入，362 帧因未计入分配器池内空闲显存而未准入。修正后另跑一次 362 帧冷首步，缓存了 665.20 MiB 前缀和 3.22 GiB 首层 QKV 等数据。音视频预测最大绝对差依旧为 0，已分配峰值 30.60 GiB，保留峰值 43.43 GiB，出现一次显存分配重试。该次含编译开销，不用于速度对照。**362 帧只测了真实模型首步，没有测 29 步成片或实际跨步命中率。**

合成 BF16 的第 0 层注意力另测了固定媒体命中的成本，包含张量重排。90 帧 12 对从 136.65 降到 110.43 ms，362 帧 6 对从 1853.64 降到 1583.01 ms。相对 L2 分别为 0.00219 和 0.00220。额外缓存分别约 228.1 MiB 和 880.5 MiB。该收益只影响 50 层中的第一层。

### 完整视频与服务

以下均扣除启动加载。各组完整视频各跑一次，使用不同物理卡或进程。耗时包含预处理、推理和后处理，受卡间频率、编译和共享主机负载影响。表中画质对照使用同一输入的 `tuned` 视频，另用每个样例的原版 A0 做独立验收。计时和[画质检查](../../../benchmark/faceswap/quality.py)分别记录。

| 帧数 | 配置 | 用时 | 29 步音视频指纹 | 相同文件数 | Y-PSNR / Y-SSIM |
|---:|---|---:|---|---:|---|
| 22 | `extended`，启动缓存命中 | 115.45 s | 全部一致 | 7/7 | ∞ / 1 |
| 22 | 另开 `head_major`、宽松归一化、静态注意力和门控残差融合 | 123.81 s | 第 1 步起不同 | 5/7 | 48.00 dB / 0.99127 |
| 73 | `extended`，中等长度 FFN 命中 1,421 次 | 341.62 s | 全部一致 | 7/7 | ∞ / 1 |
| 90 | `extended` 离线 | 467.79 s | 全部一致 | 7/7 | ∞ / 1 |
| 90 | `extended` 加宽松归一化、静态注意力和提前描述，SGLang 服务 | 435.44 s | 第 1 步起不同 | 5/7 | 48.45 dB / 0.99114 |

对照组中，22 帧的 `tuned` 用时 113.82 秒，73 帧为 355.93 秒，90 帧为 439.54 秒。90 帧离线单次用时较长。90 帧服务的静态贡献建立 1 次，命中 27 次，首层媒体 QKV 命中 28 次，SM89 调用 1,422 次，回退 0 次。宽松实验在 22 和 90 帧均通过画质门槛，输出视频与对照有差异。全部列出的成片通过 A0 检查。

**重复请求单独计时。** 原生服务使用 `DIT_OPT=tuned CACHE_ENTRIES=2 RETAIN_DESCRIBER=1 EARLY_DESCRIPTION=1 CONTENT_CACHE=1 RESULT_CACHE_ENTRIES=2 STARTUP_CACHE=all`。两次提交本地 `case1_022f`。首次用时 116.30 秒，第二次命中 H3 结果，准备 0.45 秒、推理阶段 0.05 秒、后处理 0.99 秒，合计 1.49 秒。两次 7 个文件的 SHA-256 全相同。这一组没有单独测量跨临时路径或更换头像的提速。

### 启动缓存对照

同卡连续启动新进程，读取 `launch-*/startup.json`。关闭持久化为 106.87 秒。首次生成并保存为 160.37 秒，其中已合并权重写盘用时 57.88 秒。再次启动命中为 64.48 秒，较关闭持久化减少 39.66%。各测一次，磁盘页缓存和负载会影响结果。关闭组使用首步基准入口，其余两次为离线整片。两次 22 帧成片的 29 步指纹和 7 个文件均相同。

观察启动时 `adaln.persistent_hit` 和 `execution.pinned_load.persistent_hit`。请求内查看 `metrics.json` 的 `denoise.invariants`、`denoise.ffn_epilogue.mid_calls`、`denoise.fused_residual_gemm`、`result_cache_hit` 和 `describer`。内核启用情况以自检和实际分派记录为准。

## 复测

从 `sglang/` 执行。单卡回归运行 333 项，332 项通过，需要两张可见 GPU 的测试类跳过。另用两卡复测并行套件，运行 67 项，其中 15 项按设备或长测条件跳过。原生服务注册与 HTTP 测试通过。三种内核基准可独立执行。

```bash
export GPU=0 FACESWAP_IMAGE=faceswap-l40s:service FACESWAP_CPU_THREADS=8
export OUT_ROOT=$(mktemp -d "$PWD/outputs/faceswap/dit-extended-XXXXXXXX")
run=benchmark/faceswap/run.sh
bash "$run" test
bash "$run" test-native
bash "$run" bench-sm89 --rows 33739 --suffix 15852 --width 32 --variants prefetch --samples 24 --seed 1788
bash "$run" bench-static-media --frames 90 362
bash "$run" bench-residual --rows 33739 127711 --samples 24
```

以下命令将候选与 `tuned` 在同一进程中交替比较。每次用全新的请求状态测第 0 步，因此只建立首层缓存。复现长片无前缀版时，从 `extra` 删除 `--dynamic-prefix`，将 `--samples` 改为 2。查看真实跨步命中次数要用 `batch` 或服务。

```bash
p1=(--preload --optimize --exact-only --cache --adaln --cache-guide
    --pin-before-merge --stage-conditioner --reuse-conditions --parallel-prepare
    --gpu-guide --overlap-encoders --fused-vae-encoder --fused-vae-decoder
    --parallel-post --event-offload --resident-blocks 16 --reuse-invariants
    --fused-norm --target-only-last-block --operator-fusion)
tuned=(--sm89-attention --sm89-static --sm89-wide-kv tuned --ffn-epilogue
       --ffn-epilogue-min-rows 32768 --ffn-epilogue-tuned --target-output)
extra=(--ffn-epilogue-mid --inplace-qk --dynamic-prefix --sm89-variant no_lse)
pair=(tune --kernel-step --kernel-baseline tuned "${p1[@]}" "${tuned[@]}" "${extra[@]}")
bash "$run" "${pair[@]}" --case case2_073f --samples 6
bash "$run" "${pair[@]}" --case case2_090f --samples 5
bash "$run" "${pair[@]}" --case case2_362f --samples 1

whole=(batch --case case2_073f --trace-latents --check-quality "${p1[@]}" "${tuned[@]}")
OUT_ROOT="$OUT_ROOT/base" bash "$run" "${whole[@]}"
OUT_ROOT="$OUT_ROOT/new" bash "$run" "${whole[@]}" "${extra[@]}"
```

实测时另设了 `--startup-cache all`。上面的复测命令默认不生成持久权重副本。用 [compare_trace.py](../../../benchmark/faceswap/compare_trace.py) 对比两个任务目录的逐步指纹，用 [quality.py](../../../benchmark/faceswap/quality.py) 检查解码后的视频。
