# 在 SGLang Diffusion 中运行 MiniMax-H3 换脸

部署和接口对接请先看[换脸服务接入与验收](SERVICE.md)，包括远程视频与头像、保留原声、源格式输出、COS/S3、回调、取消与容器预检。本文的本地请求和离线对照仍可使用。

保留全部 29 次模型前向时，先看[无损加速与下一步实验](LOSSLESS.md)。文中区分逐位一致和允许浮点舍入差异的路径，列出[短片、长片和多卡的优化顺序](LOSSLESS.md#下一步实验)及[复现与验收命令](LOSSLESS.md#复现与验收)。

单张 L40S 可用 `DIT_OPT=tuned` 启用 [P1 按形状调优](DIT_TUNED.md)，多个头像或视频交替出现时可独立设置 `CACHE_ENTRIES=2`。`DIT_OPT=1` 保留[上一版单卡组合](DIT_OPT.md)，`DIT_OPT=0 CACHE_ENTRIES=1` 恢复原 P1。默认关闭内核优化并保留单条缓存。仍支持单独启用 [SM89 Attention 和长序列 FFN](SINGLE_GPU_KERNELS.md)。

单卡新选项见 [P1 扩展优化与单卡对照](DIT_EXTENDED.md)。`DIT_OPT=extended` 保留完整推理。持久化启动缓存、提前生成头像描述和重复请求缓存分别独立开关。只有显式启用 `RESULT_CACHE_ENTRIES` 且完整匹配时才会直接复用 H3 视频。

需要按 2、4、8 卡选择整条流水线时，见 [DiT、视频 VAE 和 VL 联合部署](cli/PIPELINE.md)与[按帧数和画布自动选择 VAE 卡数](cli/PIPELINE_NEXT.md)。P 系列的新推理保留 29 次前向并拒绝近似采样请求。

若要进一步重叠 4B 描述、H3 视觉塔与引导 VAE、使用流式编码或运行多实例，请参阅[端到端流水线与实测](cli/PIPELINE_FLOW.md)。

同一个请求使用多张 L40S 时，参见 [DiT 并行选型与实测](PARALLEL.md)。`--dit-tp` 切分权重，`--dit-sp` 切分序列。默认都为 1。多卡可保留完整的 29 次 BF16 前向，也可使用 `fast` 或 `faster` 的预测校正。[查看 362 帧的整片耗时和画质](FAST.md#362-帧怎样验收)。

[用 15 张图读懂 H3 并行](PARALLEL_GUIDE.md)跟踪一个目标视频行和一个注意力头，在[可编辑总画布](parallel/00-h3-parallel.excalidraw)中展开 Ulysses、TP、混合并行与权重预取。也可以[交互查看每张卡的行和头](parallel/route.html)。

用 `--dit-sp-algorithm` 选择 `ulysses`（默认）、`hidden`（隐藏状态全收集）、`kv`（KV 全收集）、`ring`（Ring Attention）或 `usp`。四卡 USP 用 `--dit-sp 4 --dit-sp-algorithm usp`，在 TP1 下组合 Ulysses 2 × Ring 2。[五种算法的整片对照](SP_ALGORITHMS.md)固定 9 次前向，覆盖 90 和 362 帧。传输默认用 `torch`，纯 SP2、SP4、SP8 还可选 `--dit-sp-transport p2p`。[Ulysses 传输实测](SP_FAST.md)单独比较预热后的去噪耗时。

混合帧长和动态高宽可参考[单卡计算量与自适应 FFN](OPTIMIZATIONS.md#动态高宽与单卡上限)。`--no-cache --adaptive-ffn` 按实际打包行数和空闲显存选策略，保留 29 次前向。长序列分块允许 BF16 舍入差异，默认关闭。

直接查看[单卡服务配置](OPTIMIZATIONS.md#服务配置)、[原版与 SGLang 整片对照](OPTIMIZATIONS.md#90-帧的主要结论)、[严格无损分项实测](OPTIMIZATIONS.md#无损优化分项实测)和[视频 VAE 融合](OPTIMIZATIONS.md#视频-vae-融合)。已有数据可从[历史整片记录](H3_BENCHMARKS.csv)、[无损分项记录](H3_LOSSLESS_STAGES.csv)和[VAE 测试结果](H3_VAE_RESULTS.json)复核，无需启动模型。

面向单卡 L40S，使用 `faceswap-l40s:vsr-zy-v1`。默认服务调用 SGLang 原生 `launch_server`，离线 `--via-pipeline` 复用相同的三个 Stage。优先验收同模型、同 seed 的逐帧一致性，分别记录服务启动、就绪后的首请求和重复请求，便于核对把计算移到启动阶段的实际收益。

## 1. 启动和验收顺序

下文命令在 `sglang/` 仓库根目录执行。默认旁边有同级的 `faceswap/` 仓库。宿主机需要 Python 3.10+、FFmpeg、ffprobe 和可使用 NVIDIA runtime 的 Docker。首次准备 SGLang 调度环境需要 Linux x86_64 和 uv。离线测试按需选择，服务和离线模型不要同时占用同一张卡。

### 环境准备

```bash
export GPU=0 PORT=30000
export OUT_ROOT="$PWD/outputs/faceswap"
run=benchmark/faceswap/run.sh

# 只需构建一次。默认路径可由 run.sh 自动识别，其他路径请显式 export
export SGLANG_CONTROLLER_ROOT="${XDG_CACHE_HOME:-$HOME/.cache}/sglang/faceswap-controller-py312"
benchmark/faceswap/prepare_controller.sh "$SGLANG_CONTROLLER_ROOT"

# 宿主机预检数据、组件分片和 LoRA，不启动模型
"$run" check

# 在目标镜像检查 GPU、LightX2V、原生 Pipeline、FastAPI 导入和注册
"$run" doctor
```

### 复用历史产物验收

以下命令都跳过整片扩散采样。`replay` 回放已保存的人脸描述和 H3 中间视频，检查真实媒体处理。`verify-inputs` 加载 H3 内部 Qwen 和音视频 VAE，核对四种缓存状态下的编码张量。已有 90 帧任务可直接按[复核数据](OPTIMIZATIONS.md#复核数据)传入任务目录。

```bash
# 使用镜像内真实调度器做逐步张量对照，运行服务协议与比较器单测
"$run" test
"$run" test-native

# 在原版解释器里对照真实音频 VAE 和全部 AdaLN 投影
"$run" verify-silence --output "$OUT_ROOT/silence.json"
"$run" verify-adaln --output "$OUT_ROOT/adaln.json"

# 在已有 22 帧样例上验证原版 CLI 参数、前后处理和文件字节
recorded="$(realpath "${DATA_DIR:-../faceswap/datas/frame_lengths}/case1_022f/output")"
"$run" replay --case case1_022f --input-dir "$recorded" \
  --cache-guide --parallel-prepare --parallel-post

# 真实输入编码的串行和优化路径交替计时
"$run" verify-inputs --input-dir "$recorded" --samples 2 --include-no-cache

# 单独加载视频 VAE。编码对比上一版精确实现，解码对比原生实现
"$run" verify-vae --input-dir "$recorded" --samples 3
```

`verify-vae` 支持多个 `--input-dir`，每个目录只需包含 `guide.mp4`。`--component encoder` 或 `--component decoder` 可单测一个阶段。编码器核对潜变量逐字节相同，解码器检查压缩前 RGB 的相对 L2 误差不超过 0.001。两组都先预热，再交替计时。报告写入 `vae-*/case-*.json`。视频时长、编码器和封装造成的偏差另用整片回归核对。

### 可选的整片回归

已有独立原版基线时，`batch --reference-root` 只执行待测 SGLang 推理。下例复用已挂载的 90 帧原版目录，验证五个无损开关。首次请求处理新头像和视频，第二次请求检查复用。要验证无缓存路径，把 `--denoise-profile exact` 换成 `--denoise-profile exact --fused-norm --target-only-last-block --no-cache`。

```bash
REF="$OUT_ROOT/full29-20261213T144841-lp7c/baseline-k6x984vp"
"$run" batch --via-pipeline --preload --reference-root "$REF" \
  --case case2_090f --repeat 2 --denoise-profile exact --stage-conditioner \
  --parallel-prepare --gpu-guide --overlap-encoders \
  --exact-vae-encoder --parallel-post
```

在上述命令中，可将 `--exact-vae-encoder` 替换为 `--fused-vae-encoder`。若再加 `--fused-vae-decoder`，允许解码时的浮点舍入差异，应同时传入 `--check-quality`。两个开关都不需要量化或推理缓存。[VAE 融合实测](OPTIMIZATIONS.md#视频-vae-融合)列出分项与整片耗时。

没有可用基线时，`baseline` 只运行原版，`verify` 会依次运行原版和 SGLang。两者都会在 `OUT_ROOT` 下新建 `baseline-*` 目录。以下示例按需选一条。去掉 `verify` 的 `--case case1_022f` 会重新生成全部 21 个帧长的基线并执行完整回归。

```bash
"$run" baseline --case case1_022f
"$run" verify --via-pipeline --preload --case case1_022f --repeat 2
```

### 启动无损服务

启动原生服务，默认仅向宿主机回环地址发布端口。默认在 `/health` 成功之前完成模型加载、LoRA 合并、静音音频编码和时间相关预计算。部署时将健康检查的启动宽限期设得足够长，建议先参考第 6 节实测。

```bash
SERVER_CONTAINER=sglang-faceswap GPU=0 PORT=30000 benchmark/faceswap/run.sh serve --runtime sglang
```

对经常更换头像和视频的请求，可改用以下组合。默认 `exact` 允许精确缓存。若每个请求都必须重新计算条件，用 `--denoise-profile exact --fused-norm --target-only-last-block --no-cache --pin-before-merge` 替换 `--denoise-profile exact`。这两种配置均保留 29 次真实前向，使用原始精度。

```bash
SERVER_CONTAINER=sglang-faceswap FACESWAP_CPU_THREADS=8 \
  benchmark/faceswap/run.sh serve --runtime sglang \
  --denoise-profile exact --stage-conditioner \
  --parallel-prepare --gpu-guide --overlap-encoders \
  --exact-vae-encoder --parallel-post
```

如果知道常用参考图，可改用下面的命令。依次指定数据根目录下的图片、输出画布宽度、高度和 seed。输入视频仍在请求时提供。

```bash
SERVER_CONTAINER=sglang-faceswap GPU=0 PORT=30000 benchmark/faceswap/run.sh serve \
    --runtime sglang --precompute-head case1_022f/input/1.png 1024 576 42
```

另一个终端可先使用单例请求。两个终端使用同一 `PORT`、`DATA_DIR` 和 `OUT_ROOT`。

```bash
base=http://127.0.0.1:30000
curl -fsS "$base/health"
curl -fsS -H 'Content-Type: application/json' "$base/v1/videos/faceswaps" \
  -d '{"taskId":"demo_022","video_input_path":"case1_022f/input/input.mp4","head_image_path":"case1_022f/input/1.png","num_frames":"auto","seed":42}'
curl -fsS "$base/v1/videos/demo_022"
# 等到 status 为 completed 后下载
curl -fsS "$base/v1/videos/demo_022/content" -o demo_022.mp4
```

推荐在第二个终端设置同一个 `SERVER_CONTAINER`，这样脚本会通过 `docker exec` 将 HTTP 客户端、ffprobe、逐帧对比一起放到服务容器中运行。两个终端的输出和数据目录应一致。基线放在挂载的 `OUT_ROOT` 下。客户端遇忙时延时重试。要测首请求，启动服务后直接批测，跳过手动提交。

```bash
export SERVER_CONTAINER=sglang-faceswap
export OUT_ROOT="$PWD/outputs/faceswap"
benchmark/faceswap/run.sh bench --case case1_022f --repeat 2
# 只评估已有基线的 90 帧样例
REF="$OUT_ROOT/full29-20261213T144841-lp7c/baseline-k6x984vp"
benchmark/faceswap/run.sh bench --case case2_090f --reference-root "$REF" --repeat 2
```

### 完整 29 步的单卡对照

默认 `exact` 执行 29 次 H3 前向和 29 次调度更新。旧版 `full` 已移除，单卡可用 `--fused-norm` 和 `--target-only-last-block` 分别开启归一化融合和末层目标行计算。下例使用独立的服务进程，预热 90 帧样例的头像，复用已经生成的原版输出。切换前先停止上一实例。

```bash
export OUT_ROOT="$PWD/outputs/faceswap"
export SERVER_CONTAINER=sglang-faceswap-exact
GPU=0 PORT=30000 benchmark/faceswap/run.sh serve --runtime sglang \
    --denoise-profile exact --fused-norm --target-only-last-block --precompute-head case2_090f/input/2.png 1024 576 42
```

另开终端设置相同的 `OUT_ROOT` 和 `SERVER_CONTAINER`，待服务启动完成后执行下列命令。若自行生成基线，将 `REF` 换成 `baseline --case case2_090f` 打印的目录。

```bash
export SERVER_CONTAINER=sglang-faceswap-exact
export OUT_ROOT="$PWD/outputs/faceswap"
REF="$OUT_ROOT/full29-20261213T144841-lp7c/baseline-k6x984vp"
benchmark/faceswap/run.sh bench --case case2_090f --reference-root "$REF"
```

同时报告两种加速比。H3 用原版 `RUN pipeline` 除以 SGLang `pipeline_s`。端到端用原版墙钟时间减去同次 `Load models` 后，除以 SGLang `total_excluding_load_s`。`cli_to_client_ratio` 的分子含原版加载，分母含 HTTP 轮询，不能用作只扣模型加载的加速比。重复请求须单独标明头像和视频命中情况。

### 相同精度下的算子融合

使用 `--denoise-profile exact --target-only-last-block --operator-fusion` 开启额外融合。此开关不改变精度、模型前向次数或默认启动配置。要求开启事件卸载、固定输入复用、调制和块归一化优化。若镜像中的归一化自检不通过，服务保留分开计算的路径。

```bash
export SERVER_CONTAINER=sglang-faceswap-fused
FACESWAP_CPU_THREADS=8 GPU=6 PORT=30001 benchmark/faceswap/run.sh serve \
    --runtime sglang --denoise-profile exact --target-only-last-block --operator-fusion \
    --precompute-head case2_090f/input/2.png 1024 576 42
```

在另一个终端使用相同的 `SERVER_CONTAINER`、`OUT_ROOT` 和上一节的原版基线 `REF`，运行 `benchmark/faceswap/run.sh bench --case case2_090f --reference-root "$REF"`。下面两类低精度选项需要额外指定，按下一节的方式使用 `--check-quality`。分离融合收益时，应只切换 `--operator-fusion`，保持其余选项不变。

| 适用配置 | 参与融合的算子 | 可核对的指标 |
|---|---|---|
| 全部 | 把前一层 FFN 的门控乘法和残差加法推迟到下一层，与 RMSNorm、AdaLN 合并。首层没有前驱，最后一层在返回前完成残差 | `execution.cross_block` 和 `denoise.invariants.cross_block_hits`，50 层执行 29 步共 1,421 次 |
| 额外开启 `--fp8-projections` | 归一化和 SwiGLU 在写出 BF16 结果时同时计算局部绝对值峰值。随后只需归约小表再按原尺度转换。FFN 模式覆盖两次投影，all 模式也覆盖 QKV 共享输入 | `execution.fused_fp8_peaks` |
| 额外开启 `--sage-attention fp8` | 分块计算 V 的通道峰值，单个 Triton 内核完成转置、补齐、排列和直接 FP32 到 E4M3 转换。仅适用于验证过的 SM89 单序列布局，启动检查或形状不匹配时回退到原注意力 | `execution.fused_sage_v` 标识内核已安装，`denoise.invariants.sage_hits` 为注意力调用次数 |

可用合成输入复测单算子。以下命令会按交替顺序对同一输入计时，逐位比较结果和量化尺度，并在 `OUT_ROOT` 下生成 `fusion-33739.json`。行数表示 H3 打包后的序列长度。命令不执行完整视频推理。

```bash
GPU=6 benchmark/faceswap/run.sh bench-fusion --rows 33739 --samples 24
GPU=6 benchmark/faceswap/run.sh bench-fusion --rows 127711 --samples 8
```

### 保留 29 次前向的低精度实验

指定镜像的 L40S 单卡服务支持以下选项，默认全部关闭。精度由启动开关控制，可搭配任一采样策略。量化改变计算精度，可能放大局部误差。只接受常规 BF16 舍入差异时，请使用上一节的命令。

| 启动参数 | 计算范围 | 限制 |
|---|---|---|
| `--fp8-projections ffn` | 仅 FFN 上、下投影使用 E4M3FN | 需要事件卸载，不能启用 `--contiguous-blocks` |
| `--fp8-projections all` | 额外转换 Q、K、V 和注意力输出投影，QKV 共用一次输入量化 | 同上，省略参数值等价于 `all` |
| `--sage-attention mixed` | INT8 Q/K、FP16 V，PV 采用 FP16 与 FP32 混合累加 | 省略参数值等价于 `mixed` |
| `--sage-attention fp32` | INT8 Q/K、FP16 V，PV 采用 FP32 累加 | `fp32` 只指定累加方式 |
| `--sage-attention fp8` | INT8 Q/K、FP8 V，使用内核的 `fp32+fp32` 累加模式 | V 也发生量化 |

三种注意力模式都需要 `--reuse-invariants`，只替换等长自注意力，末层缩短查询时使用 FlashAttention 2。每种模式可与任一投影选项组合。

在 `case2_090f` 的单卡对照中，仅替换注意力的三种方案均通过现有画质校验。仅量化 FFN、量化全部投影，以及全部投影与混合累加或 FP8 V 的组合均未通过。不同片段需要重新校验。下例保留 BF16 投影，只量化注意力。

复用上一节的 `OUT_ROOT`、`REF`，每次切换配置都启动独立进程。脚本可选的 `FACESWAP_CPU_THREADS` 为正整数，设置容器内的 OMP 和 MKL 线程数，适用于多容器共享 CPU 时控制 LoRA 合并开销。

```bash
export SERVER_CONTAINER=sglang-faceswap-speed
FACESWAP_CPU_THREADS=8 GPU=6 PORT=30001 benchmark/faceswap/run.sh serve \
    --runtime sglang --denoise-profile exact --fused-norm --target-only-last-block --sage-attention fp8 \
    --precompute-head case2_090f/input/2.png 1024 576 42
```

另开终端，设置相同的 `SERVER_CONTAINER`、`OUT_ROOT` 以及原版输出目录 `REF`。

```bash
benchmark/faceswap/run.sh bench --case case2_090f --reference-root "$REF" --check-quality
```

服务预加载时在合并 LoRA 之后量化固定权重。推理时每个输入张量动态计算尺度，Triton 转换激活，矩阵乘输出 BF16。两个传输缓冲区按实际层号查权重尺度。镜像中的 SageAttention 2.2 使用默认 CUDA 流，调用前后用流间等待保护异步卸载。输出投影读完后再让默认流复用缓冲区。任一低精度选项开启时，每步检查目标视频和音频预测的有限性，出现异常则中止请求。

检查 `metrics.json` 中的 `execution.fp8_pack`、`denoise.invariants.sage_hits`、`denoise.model_evaluations` 和 `denoise.streamed_bytes_per_step`。未启用的选项可能没有对应字段。即使 HTTP 生成成功，画质校验未通过时 `bench --check-quality` 仍返回非零。切回 BF16 时移除两个低精度选项并重启。

### 减少模型前向次数的单卡服务

默认的 `--denoise-profile exact` 保留 29 次 H3 前向。允许近似采样时，可选 `--denoise-profile fast`（15 次）或 `--denoise-profile faster`（7 或 9 次）。启动参数设置默认值，请求中的 `denoise_profile` 和 `faster_steps` 可覆盖本次任务，见[按请求切换采样策略](SERVICE.md#按请求切换采样策略)。各模式的请求接口、模型、LoRA、画布和输出帧率一致。下例在两个终端使用相同的输出目录，原始 CLI 结果放在该目录下的 `baseline`，每个样例一个子目录。

```bash
export OUT_ROOT="$PWD/outputs/faceswap"
export SERVER_CONTAINER=sglang-faceswap-fast
GPU=0 PORT=30000 benchmark/faceswap/run.sh serve --runtime sglang \
    --denoise-profile fast --precompute-head case1_022f/input/1.png 1024 576 42
```

```bash
export OUT_ROOT="$PWD/outputs/faceswap"
export SERVER_CONTAINER=sglang-faceswap-fast
benchmark/faceswap/run.sh bench --check-quality --reference-root "$OUT_ROOT/baseline" \
    --case case1_022f --case case1_039f --case case2_056f
```

没有独立基线时，可用下面的离线命令在一张空闲卡上依次执行原版 CLI 和 SGLang，再做质量检查。

```bash
GPU=0 benchmark/faceswap/run.sh verify --via-pipeline --preload \
    --denoise-profile fast --check-quality --case case1_022f
```

`bench`、`batch` 和 `verify` 默认严格校验。显式传入 `--check-quality` 时仍报告严格校验结果，按第 4 节的画质阈值决定退出码。不能同时使用 `--benchmark-only`。服务只负责生成，在线推理不需要加载基线。质量不达标时，用 `--denoise-profile exact` 重启并重新提交。

### 单卡调优与精度复测

以下命令在空闲的单卡上按顺序执行。`REF` 需包含对应的 22 帧基线，不能沿用仅含 90 帧样例的目录。每次加载同一份权重，用 `--case` 指定测量输入。配对测量的 `--precompute-head` 应与样本的参考图、最终画布和 seed 一致。

```bash
REF="$OUT_ROOT/l40s-20261212T174538Z-gyaE/original22/baseline-qaspi1q7"
# 固定真实第 0 步输入，预热一次后统计三次中位数
"$run" tune --reference-root "$REF" --case case1_022f --samples 3 --counts 0 8 12 16 20 24 32 --profile-step

# 一个 worker 只加载一次权重，依次跑旧版预加载和新版，各跑两个完整请求
"$run" tune --paired --reference-root "$REF" --case case1_022f --samples 2 \
    --precompute-head case1_022f/input/1.png 1024 576 42

# 原版采样循环和最终配置独立运行，均先对原版 CLI 的 7 项产物做严格比对
"$run" batch --preload --reference --trace-latents --reference-root "$REF" --case case1_022f
"$run" batch --preload --trace-latents --reference-root "$REF" --case case1_022f
# 用两份 bench-*/case1_022f-1.json 中的 id 选择任务目录
python3 benchmark/faceswap/compare_trace.py "$OUT_ROOT/$ref_id" "$OUT_ROOT/$opt_id" \
    --output "$OUT_ROOT/$opt_id/compare.json"
```

`tune` 对每种设置逐字节核对视频、音频速度预测，记录 `sweep.json` 中实际常驻层数、单步中位数、建立常驻权重耗时和峰值显存。`--profile-step` 在指定的常驻层数额外运行一次前向，用 CUDA Event 统计各算子耗时，不计入中位数。扫描之后再跑一次完整 29 步检查产物。`metrics_including_sweep.json` 包含扫描，不能用作请求延迟。`tune --paired` 额外检查每次参考图描述、条件编码和参考图 VAE 是否均命中，将结果写入 `paired-*.json`。配对时加 `--trace-latents` 会自动比对两组每次请求的 29 步。

`--trace-latents` 只用于验收。`latents.json` 记录每一步更新后的目标视频和目标音频的形状、类型和原始字节 SHA-256。缺失、步数错误、格式错误和任意差异均会导致比较失败。采集需要同步并拷到 CPU，生产计时请关闭。

## 2. 服务与算法结构

参考 `vsr` 分支 `7f1fa82f28` 的 `WanVSRPipeline`、`WanVideoEditPipeline` 及 `add_vsr/scripts/serve_vsr.py`。沿用超分的显式选择、专用模型加载、按文件交付结果和单任务忙拒，沿用编辑任务的独立任务类型、请求级中间状态和分阶段执行。按当前分支的执行器要求安装组件驻留管理器，保留标准视频任务生命周期。

```text
serve_faceswap.py → ServerArgs + FaceSwapPipelineConfig → launch_server
    GPUWorker → MiniMaxH3FaceSwapPipeline.load_modules → FaceSwapEngine._preload → /health
    POST /v1/videos/faceswaps
    → 检查路径和 taskId → VIDEO_STORE / VIDEO_PROGRESS
    → build_sampling_params → prepare_request → Scheduler → GPUWorker
    → MiniMaxH3FaceSwapPipeline → SyncExecutor
        FaceSwapPrepareStage       源视频、参考图、Qwen3-VL-4B、prompt
        FaceSwapInferenceStage     H3 条件编码、29 步联合采样、双 VAE 解码、中间视频保存
        FaceSwapPostprocessStage   按源帧率重新编码、结果校验、预览、计时
    → OutputBatch.output_file_paths → GET /v1/videos/{id} 和 /content
```

以下路径相对 `python/sglang/multimodal_gen/`。

| 入口 | 作用 |
| --- | --- |
| `configs/task_type.py`、`configs/pipeline_configs/faceswap.py` | `FACE_SWAP` 视频任务、部署路径、单卡和关闭通用预热的约束 |
| `configs/sample/faceswap.py` | `FaceSwapSamplingParams` 校验，`runtime_job` 在同一请求的阶段间传递，依据真实 meta 返回尺寸和秒数 |
| `runtime/entrypoints/http_server.py`、`entrypoints/openai/faceswap_api.py`（位于 runtime 下） | 专用路由仅在选中换脸模型时挂载，复用视频查询、下载、取消和进度 |
| `runtime/pipelines/minimax_h3_faceswap_pipeline.py` | `EntryClass` 自动发现，显式选择 `MiniMaxH3FaceSwapPipeline`，保留普通 H3 的默认路由 |
| `runtime/pipelines_core/stages/model_specific_stages/faceswap.py` | 三个原生 Stage，采样进度回报和取消检查 |
| `runtime/faceswap/native.py`、`cli.py`、`pipeline.py` | 原生启动、离线入口、权重预检、单 worker 共享引擎和独立任务目录 |
| `runtime/faceswap/image_worker.py` | 在同一容器内复用镜像自带的模型解释器，通过私有套接字传递指令、进度和计时 |
| `runtime/faceswap/runner.py`、`sampling.py` | H3 runner 适配、静音与参考图编码缓存、采样系数和时间映射预计算 |
| `runtime/faceswap/adaln.py` | 从当前权重生成每层时间调制表，通过镜像原生加载器验证和读取 |
| `runtime/faceswap/offload.py`、`contiguous.py` | 双缓冲传输、分层驻留和可选的整块权重拷贝 |
| `runtime/faceswap/invariants.py`、`conditions.py` | 请求内文本、位置、序列长度及首层条件复用 |
| `runtime/faceswap/prepare.py`、`media.py` | 视频准备缓存、头像描述与视频准备并行、FFmpeg 编码及预览校验 |
| `runtime/faceswap/guide.py`、`vae_encoder.py` | 引导 RGB 按字节上传、VAE 编码器填充与数据布局转换 |
| 仓库根目录 `benchmark/faceswap/verify_inputs.py`、`replay.py` | 分别校验真实输入编码和历史媒体回放，均跳过 DiT |
| `runtime/faceswap/rotary.py`、`modulation.py`、`qk_norm.py`、`qk_rope.py`、`swiglu.py` | 与目标镜像逐位对齐的 Triton 算子和启动校验 |
| `runtime/faceswap/trace.py`、`benchmark/faceswap/{tune,compare_trace}.py`（仓库根目录） | 逐步采样检查、同卡调优和配对测试 |
| `runtime/models/schedulers/minimax_h3.py` | 从普通 H3 去噪实现提取的时间步展开和目标行更新，两条路径共用 |

SGLang 负责任务、调度、Stage、进度、结果管理及优化的去噪循环。镜像中的 LightX2V 提供原版模型构造、LoRA 合并、guide/ref 打包、Qwen 条件编码、DiT 内核、双 VAE 和 block offload。只有生成独立基线才调用完整的 `infer_headswap.py` CLI。默认后处理在子进程执行原版脚本。开启 `--parallel-post` 后由模型进程调度 FFmpeg，复用 `/app/headswap` 的视频探测和预览函数。

## 3. 镜像和权重

脚本按原版 `faceswap/run_frame_lengths.sh` 的约定使用镜像的 `/opt/conda/bin/python`、`/opt/conda/bin/ffmpeg`、`/app/lightx2v` 和 `/app/headswap`。把本地 `infer_headswap.py`、SGLang 源码、模型及输入只读挂载，允许写入独立输出目录。宿主 GPU 通过 `NVIDIA_VISIBLE_DEVICES` 选择，容器内部使用 `cuda:0`。

| 变量 | 默认值及说明 |
| --- | --- |
| `FACESWAP_ROOT` | 仓库同级的 `../faceswap` |
| `DATA_DIR` | `$FACESWAP_ROOT/datas/frame_lengths` |
| `OUT_ROOT` | `sglang/outputs/faceswap`，需与输入目录分离 |
| `MODEL_PATH` | `/afs-mt/shanhai-ai/zhouyang/model_weights/MiniMax-H3` |
| `QWEN_PATH` | `/afs-mt/shanhai-ai/zhouyang/model_weights/Qwen3-VL-4B-Instruct` |
| `LORA` | 优先 `$FACESWAP_ROOT/weights/pytorch_lora_weights.safetensors`。当前本地缺失，按原跑批脚本使用 `/afs-mt/shanhai-ai/zhouyang/test/faceswap/weights/pytorch_lora_weights.safetensors` |
| `SGLANG_CONTROLLER_ROOT` | 调度环境，只读挂载到 `/sglang/controller`。默认查找 `$XDG_CACHE_HOME/sglang/faceswap-controller-py312`，未设置 XDG 时使用 `$HOME/.cache` |
| `SGLANG_DEPS` | 可选，兼容镜像的补充 Python 包目录，挂载到 `/sglang/deps` |
| `SERVER_CONTAINER` | 可选。启动服务时指定容器名，批测时指定正在运行的服务容器名或 ID |
| `GPU`、`PORT` | 默认单卡 0，宿主端口 30000 |

在 `faceswap-l40s:vsr-zy-v1` 中实测，镜像原生 Python 3.11.10、Torch 2.5.1+cu124 和 FlashAttention 2.7.0.post2 可直接执行原版模型。当前分支的 SGLang 还需要额外依赖和较新的 Torch API。使用 `prepare_controller.sh` 与 `controller-py312.lock` 构建独立的 Python 3.12.16、Torch 2.14.1+cu130、sglang-kernel 0.4.11 调度环境。构建时需要能访问 uv 的 Python 发行包及锁定的 wheels。驱动需支持该调度环境。可用 `doctor` 验证两个解释器和 GPU。

原生服务和离线原生 Pipeline 在同一个容器内运行两个解释器。SGLang 调度进程在创建 Pipeline 时启动常驻模型进程，清除分布式环境变量，设置模型专用的 `PYTHONPATH`。三个 Stage 依次发送准备、推理和后处理指令。权重、GPU 张量与缓存始终留在原版模型进程，私有 socketpair 只传输 JSON，推理异常会关闭进程，下次准备时重新启动。保持原镜像及原版依赖不变。未设置 `SERVER_CONTAINER` 时，`bench` 客户端在宿主机运行。所有模型计算均在镜像内完成。

若镜像只能运行原版依赖，`serve --runtime direct` 提供同一提交、状态和下载协议的轻量 HTTP 服务。离线 `batch`、`verify` 省略 `--via-pipeline` 时直接调用同一引擎。这两种方式可单独隔离算法和依赖问题，绕过原生调度器。默认服务在原生导入失败时明确报错，避免误把直接模式计入 SGLang 服务性能。

## 4. 精度约束与优化

- 使用原始 `CONFIG_TEMPLATE`、`model_variant=ref2av` 和 `transformer_ref`。固定 LoRA strength 2.0、alpha 128，BF16 权重、FlashAttention 2、与镜像原生 RMSNorm、实数 RoPE 一致的运算与舍入顺序，保留视频/音频 flow shift 12/3。关闭 CFG、量化、特征缓存与编译。默认 exact 执行全部 29 次前向。
- 默认 `frame_strategy="pad_reflect"` 保留选定的源帧，超过 362 帧时报错。长视频分段需显式传 `"chunk_pad_reflect"`。复现原版截断行为时传 `"truncate"`。三种策略都按原版 1024×1024 上限、32 倍数画布处理，参考图等比例居中补边。测试集画布 1024×576。引导视频和原始生成视频为 24 fps，音频引导为静音。最终 `result.mp4` 恢复源帧率、无音轨。
- 保留原版单 CPU generator 的取样顺序，包括 guide、参考图、目标视频和目标音频。通用 H3 的参考条件布局和随机流不同，直接换成普通生成任务会破坏对齐。每个请求重新设 seed，默认 42。

### 启动时计算什么

下表描述默认预加载服务。动态输入可先用 `exact`。如需扩展条件复用，见[预计算与复用边界](PRECOMPUTE.md)。已知头像时可在 `--precompute-head` 后增加 `--precompute-frames 90` 预热对应布局。固定视频模板可额外使用 `--precompute-video`。`--no-cache` 保留模型预加载，跳过头像、引导、静音、采样表和 AdaLN 表的预计算。

| 模块 | 就绪前完成 | 请求阶段保留 |
| --- | --- | --- |
| 模型加载 | H3 DiT、文本编码器、视频与音频 VAE、LoRA 合并、前后投影常驻显存 | DiT 与文本编码器继续按块搬运 |
| Qwen3-VL-4B | 载入权重、图像处理器、聊天模板，模型放回主机内存 | 描述未命中才转入 GPU 并执行生成，随后转回 CPU |
| 静音引导 | 按 22–362 帧的 21 个长度，分别对完整双声道零波形执行真实音频 VAE 的 FP32 编码 | 根据实际帧长复制对应张量。音频源、非零偏移或不匹配的长度走原编码器 |
| 采样 | 29 步的 sigma、混合系数、FP32 唯一时间值和四类行的映射 | 按当前文本、音频与视频的实际布局展开索引。时间张量变化或缺失条件时重新计算 |
| AdaLN | 用给定权重计算时间嵌入、各层调制表和输出归一化表。原生 loader 需要两种 profile，共 58 个时间组 | 每次运行 DiT 按精确的 FP32 时间值取表 |
| 可选固定参考图 | 补边、原图与补边图 PNG 编码、4B 描述、构造提示词、H3 条件编码、参考图视频 VAE 编码 | 根据图像实际像素、提示词和 seed 校验缓存，不匹配即重新计算 |

- 参考图只通过显式 `--precompute-head` 传入。默认不扫描测试集。描述键包括补边图像模式、尺寸、像素 SHA-256 和 seed。H3 条件键包括缩放后的图像和完整提示词。参考图 VAE 使用原版独立固定随机种子，以实际缩放图像为键。三类缓存各保留最近一项，命中时复制张量。换权重需要重启。
- 静音编码器有边界效应，不截取最长序列。静音条件缓存约 1.64 MiB。动态引导视频、请求噪声、实际行布局和目标音视频解码都依赖本次输入。中间视频含模型生成的音轨，保留原始音频采样与解码才能通过音频校验。
- AdaLN 表使用原版 FP32 时间 MLP、SiLU 和 BF16 投影，逐组保留矩阵形状，使用进程专属临时目录，避免跨模型复用。镜像加载完成后删除临时文件。构建时需约 2 GB 可写临时空间，加载后的表占约 1.82 GiB 显存。LoRA 命中时间或归一化投影、配置不支持或构建失败时，记录原因并回退至在线计算。当前无量化、单卡、固定权重的配置经过实测。
- 每卡同时一个请求。预加载会增加服务就绪等待时间，避免首请求重新加载模型。主机需提供 H3、分块权重、4B 模型及临时缓冲区所需的内存。长视频注意显存余量，先使用与生产帧长一致的输入验证。

### 完整前向模式的计算边界

- `--fused-norm` 仅对指定镜像支持的 BF16 布局启用额外融合。第一处合并 RMSNorm 和 AdaLN，第二处再合并注意力残差门控。保留中间 BF16 舍入，均方接近 BF16 舍入边界时按该镜像 ATen 的归约顺序重算该行。启动自检失败、禁用归一化优化或尺寸不匹配时沿用已有路径。
- `--target-only-last-block` 在末层对连续的目标后缀计算查询输出、门控和前馈。全部 K/V 保留，目标行仍与所有条件行交互。仅省略后续不会读取的条件行计算。若矩阵形状改变引发常规浮点差异，仍需用实际成片验证。首次部署建议先用默认的严格对照。
- 可从 `metrics.json` 核对 `execution.fused_norm`、`denoise.model_evaluations`、`denoise.invariants.last_block_hits`。关闭相关内核时可能回退。两项开关默认关闭，要求单卡、启用调制优化且未使用 `--reference`。
- 超长输入的 SwiGLU 以完整行分块，避免门控张量超出有符号 32 位偏移范围。分块只影响逐元素激活，投影矩阵形状与 BF16 查表保持一致。

### 快速模式的预测和校正

参阅[图解 H3 fast 跳步原理](FAST.md)，跟着索引 5 到 8 手算一次外推与补偿，比较 TeaCache、Cache-DiT，并查看前向位置的画质对照。

`--denoise-profile fast` 和 `--denoise-profile faster` 仅用于 FaceSwap 的 29 步 `reference_blend`。视频与音频保留各自的原始 sigma 网格、全部状态更新、进度上报和取消检查。表中索引从 0 开始。`fast` 每个桶都跳过 14 次联合前向。新模式 `faster` 默认按帧数选表，也可追加 `--faster-steps 7` 或 `--faster-steps 9` 对所有帧数桶指定统一前向次数。

| 模式和默认输入帧数 | DiT 前向索引 | 次数 |
| --- | --- | ---: |
| `fast`，22 至 362 的全部 21 档 | 0、1、3、5、8、11、14、17、20、22、24、25、26、27、28 | 15 |
| `faster`，22 和 39 帧 | 0、1、8、15、21、26、28 | 7 |
| `faster`，56 至 362 帧 | 0、1、6、11、16、21、24、26、28 | 9 |

1. 在两次实际前向之间，用最近两次真实速度按 sigma 间隔做线性外推，斜率乘 0.35，抑制早期差分的波动。
2. 获得下一次真实预测后，对间隔内各步用两端速度做线性插值。将插值与外推之差乘以各步的 sigma 变化量求和，除以当前步的 sigma 变化量后加到当前速度。这补偿了前面数步的累计偏差。视频、音频分别计算。每种模态只保留本请求最近两次真实预测的目标行，校正后的速度不进入历史。
3. 最后一层在确认目标音视频行构成连续后缀时，FlashAttention 2 仅对目标查询计算输出。K/V 仍覆盖文本、条件和目标全序列。输出投影、门控与前馈网络只计算目标行，FP32 输出头保持原形状。布局或后端不匹配时执行完整层。
4. 查看任务 `metrics.json` 的 `denoise.model_evaluations`、`evaluation_indices`、`scheduler_steps` 和 `invariants.last_block_hits`。参数 `--reference`、`--no-optimize`、`--no-cache` 均与这两种预测模式互斥。快速模式可能改变生成细节，不能承诺逐像素一致。

**质量验收**使用 `benchmark/faceswap/quality.py`。输入视频、引导视频、补边参考图、描述和提示词保持严格校验。中间视频允许内容变化，但检查视频参数、音轨元数据与时序。最终视频的音轨仍需严格一致。逐帧解码最终 MP4 的 8 位 YUV420P 平面，使用整段亮度 MSE 计算 PSNR，SSIM 用 8×8 窗口、步幅 4，逐帧取均值。全部指标同时满足才通过。

| 亮度 PSNR | 平均亮度 SSIM | Y / UV 平均绝对误差 | 最差单帧 PSNR / SSIM | 最差 64×64 区域 Y RMSE | 相邻帧亮度差分的平均绝对误差 |
| --- | --- | --- | --- | --- | --- |
| ≥ 40 dB | `fast`、`faster` > 0.99，其他模式 ≥ 0.99 | 各 ≤ 1 灰阶 | ≥ 35 dB / ≥ 0.98 | ≤ 12 灰阶 | ≤ 1.5 灰阶 |

`fast` 和 `faster` 验收读取任务 `metrics.json` 的去噪模式。等于 0.99 也会失败。`fast` 沿用默认 H.264 编码，对照原版 CLI 的 29 次前向成片，[362 帧实测](FAST.md#362-帧怎样验收)平均 Y SSIM 为 **0.990925**，最低单帧为 **0.990011**，全部验收项通过。相同配置下的 `faster` 默认 9 次前向，平均 Y SSIM 为 **0.990276**，请求耗时从 658.38 秒降到 438.92 秒。[查看三档测量值](H3_FASTER.json)

这些阈值是工程验收假设。局部误差遍历所有位置，不依赖人脸检测器。指标无法保证身份、表情或口型完全相同。样例级 JSON 保留每帧指标、最差区域坐标和严格校验结果。核对新素材时应固定输入、种子、模型版本与解码器。

### 单卡推理路径

| 参数 | 默认预加载服务的行为 |
| --- | --- |
| `--event-offload`、`--resident-blocks 16` | 检查 LoRA 已合并且所有层都是 BF16。双缓冲通过 CUDA 事件协调拷贝和计算。50 层中均匀选择最多 16 层，在 29 步内驻留，解码前释放。每次按实际剩余显存预留 5 GiB 加每个打包行 256 KiB。分配失败时退回全量流式搬运 |
| `--reuse-invariants` | 一个请求内文本精炼和旋转位置表各计算 1 次、复用 28 次。FlashAttention 2 的累积长度数组构造 1 次、复用 1,449 次。请求结束释放 |
| `--exact-rope`、`--exact-qk-norm`、`--exact-qk-rope` | 保留实数 RoPE 的 FP32 运算次序和 Q/K 的 BF16 舍入、求和规约次序。两项均可用时合并成一次 GPU 计算，翻转符号位保留负零。传入 `--no-exact-qk-rope` 可单独测两项。保持原版投影与 FlashAttention 2 |
| `--exact-modulation`、`--exact-block-norm` | 按实际行索引读取 AdaLN 表，合并缩放、偏移与残差门控。支持的镜像再融合 RMSNorm 的缩放，保留 BF16 的 epsilon 舍入 |
| `--exact-swiglu` | 使用当前设备原版 SiLU 对全部 65,536 个 BF16 位模式建 128 KiB 表，融合门控乘法。两个线性投影保持原样 |
| `--cache-guide` | 按文件版本、SHA-256、帧数、画布和帧率复用最近一次视频准备结果。缓存未命中时并发准备参考图、按帧分组缩放。单段原始 RGB 数据不超过 256 MiB 时并行编码输入和引导。PNG 以源图内容和画布尺寸为键，跨视频复用。压缩视频和参考图 PNG 合计上限 128 MiB，每个任务写独立文件。另按实际解码并缩放后的 RGB 形状、类型和像素 SHA-256 缓存一份引导视频 VAE 输出 |
| `--contiguous-blocks` | 默认关闭。将合并后的权重重新打包到连续锁页内存，增加启动时间和主机内存需求，需按实际硬件另测 |

引导和参考图 VAE 的条件采样使用原版独立的固定种子。缓存位于请求噪声注入之前，每次请求重新执行所选模式的去噪、解码和回封。视频、参考图和提示词各自按内容校验。更换输入不会复用上一条任务的生成结果。融合算子按支持的版本、形状和类型启用，启动自检失败或可选算子导入失败则保留相应的原版计算。Q/K 和块归一化的优化按 Torch 2.5.1+cu124、SM 8.9 做了限制。

### 开关与计时

- `serve` 默认 `--preload --adaln --optimize`。`--no-optimize` 改变默认优化项，保留启动预计算。`--no-adaln` 只关闭 AdaLN 建表。`--no-preload` 回到请求首次加载模式。需要禁止条件复用时使用 `--no-cache`。
- `--parallel-prepare`、`--gpu-guide`、`--overlap-encoders`、`--exact-vae-encoder`、`--parallel-post` 这五项需显式开启，关闭时移除对应参数。适用于未量化的 BF16 模型，与 `--reference` 互斥。可配合 `--no-cache`。默认视频准备路径中两路编码的 256 MiB 限制不适用于 `--parallel-prepare` 的共享 RGB 缓冲。
- `--fused-vae-encoder` 包含 `--exact-vae-encoder`，把 FP32 GroupNorm 后的转置、FP16 转换、SiLU 和卷积填充合并。查看 `execution.fused_vae_encoder` 和 `execution.exact_vae_encoder.resnet`。激活自检失败时保留上一版逐层实现。
- `--fused-vae-decoder` 在 SM89 上融合视频解码器的归一化、旋转编码、残差更新与门控激活。查看 `execution.fused_vae_decoder`，值为 `false` 表示未安装。安装后 `calls`、`fallbacks` 为该工作进程累计的融合和回退层数。即使采样选 `exact` 也可能产生像素差异。需要严格哈希时去掉该开关。两个 VAE 开关默认关闭，只支持未量化的 `exact` 和 `full`。
- `--stage-conditioner` 为 H3 的 Qwen 权重传输增加约 1.82 GiB 主机锁页内存。90 帧无缓存输入编码在开启三项编码优化后，PyTorch 已分配显存峰值增加 2.04 GiB。显存紧张时优先移除 `--overlap-encoders`。字段解释及回退判断见[如何核对一次请求](OPTIMIZATIONS.md#如何核对一次请求)。
- `batch` 和 `verify` 默认首次请求加载，传入 `--preload` 可复用服务启动流程。`verify` 先结束原版 CLI，再加载 SGLang 模型。
- `--reference` 使用原始采样循环，关闭条件缓存、静音缓存、AdaLN 和固定参考图预计算。独立金标准由 `baseline` 或 `verify` 的原始三进程 CLI 生成。
- `$OUT_ROOT/launch-*/startup.json` 记录模型进程加载与预计算开销。其中 `adaln.seconds` 包含在 `h3_load_and_tables_s` 内。`total_s` 仅统计模型进程的预加载函数。Docker 启动至首次健康检查还包括调度器和 HTTP 服务初始化。
- 任务 `metrics.json` 内的 `launch` 指向对应目录。`cold` 表示本次请求是否加载了 H3，预加载服务的首请求也为 false。`description_hit`、`conditioner_hit`、`reference_vae_hit`、`silence_hit` 和 `adaln_enabled` 记录各模块状态。`config.json` 保留原版模型参数，实际启用的算子见 `execution`。`denoise` 给出本次请求的实际驻留层数、每步需要搬运的字节数和不变量命中次数。`video_prepare_hit`、`head_prepare_hit` 和 `guide_vae_hit` 区分视频预处理、PNG 恢复和引导 VAE 命中。

## 5. 接口、验收与定位

`POST /v1/videos/faceswaps` 必填视频和头像。纯本地请求使用 `video_input_path`、`head_image_path`。路径可相对数据根目录，也可使用目录内的绝对路径，解析符号链接后仍须在根目录内。可选 `seed` 为无符号 32 位整数，`num_frames` 取整数或 `"auto"`。省略 `taskId` 自动生成，显式 ID 限 1–128 位字母、数字、下划线及短横线。仅服务端可设置权重和输出目录。

### 帧数和分段

| `frame_strategy` | 省略 `num_frames` 或传 `"auto"` | 显式指定 `num_frames=N` |
| --- | --- | --- |
| `pad_reflect`（默认） | 处理全部源帧，超过 362 帧报错 | 取前 N 帧，N 限 1–362 |
| `chunk_pad_reflect` | 处理全部源帧，超过 362 帧时分段 | 取前 N 帧，N 为正整数，超过 362 帧时分段 |
| `truncate` | 向下取整到 `17k+5`，结果超出 22–362 时任务失败 | 取前 N 帧，N 必须属于 22、39、56、…、362 |

N 不能超过实际源帧数。原生 HTTP 和轻量 HTTP 在提交时检查默认策略的 362 帧上限。超限返回 `code=1`，提示使用 `frame_strategy="chunk_pad_reflect"`，任务不入队。工作进程和离线 Pipeline 在准备阶段按实际帧数校验，源帧不足会导致任务失败。对于 400 帧的源视频，默认请求报错，显式指定 `num_frames=362` 可只处理前 362 帧。

两种镜像补帧策略都选择能容纳本段的最小 `17k+5` 桶，范围 22–362。镜像时跳过末帧，短片可以多次折返。仅有 1 帧时重复该帧。例如 100 帧会依次追加第 99 至 93 帧，推理 107 帧后只输出前 100 帧。

仅 `chunk_pad_reflect` 按顺序每 362 帧分一段，各段独立推理，共用头像、提示词和 seed。400 帧分为 362 和 38 帧，尾段补到 39 帧，最终按原序输出 400 帧。段间没有重叠或融合，独立采样可能在接缝处出现变化。使用 `run.sh batch`、`bench` 或 `check` 时传 `--frame-strategy chunk_pad_reflect` 开启分段。

在 `sglang/` 下可用原始样例验证 `faster`。相邻仓库使用其他分支时，可按 [L40S 入口脚本的准备方法](FAST.md) 单独导出 `infer_headswap.py`。原始样例目录中已有的结果使用截断策略，和默认输出长度不同，因此这里跳过逐帧基线对比。

```bash
DATA_DIR="$(realpath ../faceswap/datas)" bash benchmark/faceswap/run.sh batch \
  --case case1 --case case2 --via-pipeline --preload --denoise-profile faster --benchmark-only
```

| 样例 | 源帧数 | 模型帧数 | 默认输出帧数 | `faster` 前向次数 | `truncate` 输出帧数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| case1 | 36 | 39 | 36 | 7 | 22 |
| case2 | 143 | 158 | 143 | 9 | 141 |

### 任务状态与产物

返回 JSON 的 `code=0` 表示接收，`id` 用于查询。参数错误或任务 ID 重复返回 1，忙时返回 2 且不入队。状态从 `queued` 进入 `in_progress`，最终为 `completed` 或 `failed`。原生和直连入口都将已受理的任务写入 `$OUT_ROOT/queue.sqlite3`。重启后仍可查询，异常中断的任务标为失败。用 `GET /admin/queue` 查看摘要，用 `python3 benchmark/faceswap/get_request.py <任务ID> --db "$OUT_ROOT/queue.sqlite3"` 读脱敏参数。详见[队列和用户请求](SERVICE.md#查看队列和用户请求)。

默认本地输出在 `$OUT_ROOT/<id>/` 下，包括 `config.json`、`manifest.jsonl`、`inputs/`、`input.mp4`、`result.mp4`、`preview.jpg`、`meta.json`、`metrics.json` 和 `post.log`。每段在 `manifest.jsonl` 中占一行，记录实际推理帧数。单段的 `guide.mp4`、`headswap_24fps.mp4` 位于任务根目录，多段时分别位于 `chunks/00000/`、`chunks/00001/` 等目录。检查 `metrics.json` 中的 `frame_strategy`、`frame_buckets` 和 `num_frames` 可分别确认策略、各段推理帧数和成片帧数。多段共用一个任务 ID、进度和下载地址。

多段任务的 `metrics.json` 按推理顺序记录 `chunk_metrics`。`denoise.model_evaluations` 和 `denoise.scheduler_steps` 汇总所有段。例如 363 帧使用 `chunk_pad_reflect` 和 `faster` 时分成 362 和 22 两个桶，合计前向 16 次、调度更新 58 次。

批测写入独立 `bench-*/summary.csv`、`summary.json` 及逐条 JSON。每条记录启动目录、缓存命中、准备/加载/推理/后处理耗时、CUDA 峰值分配量、客户端总耗时。用独立基线时另记录原 CLI 墙钟耗时和它与客户端耗时之比，HTTP 客户端耗时含轮询。

1. 首先比较 `inputs/face_details.txt`、`prompt.txt` 及补边 PNG 的 SHA-256。不同则先定位 Qwen 采样、图像处理和 seed。
2. 对输入、guide、原始生成及最终结果检查分辨率、色彩、帧率、帧数、PTS 和音频。逐帧比较原生 YUV420P 的全部采样值，音频若存在则比较解码后的浮点 PCM 散列。要求不同帧数、最大绝对差、MAE 均为 0，PSNR 无穷大。报告列出首个差异帧。
3. 原始生成出现差异时，使用相同独立基线执行 `batch --via-pipeline --reference`。仅热请求失败时先排查条件缓存与预取状态。仅最终结果失败时核对 `post.log`、FFmpeg 版本和源帧率。可用 `python3 benchmark/faceswap/parity.py 参考目录 候选目录` 单独重比。
4. 缺基线、输出不全、任务失败或任何比较失败都会使批测返回非零。`--benchmark-only` 仅适用于 `batch` 和 `bench` 的纯性能测试。全量精度通过后再比较冷、热延迟和显存。

## 6. 单卡精度对齐与性能实测

### 无损优化验证进展

2026-12-14，单张 L40S。历史 90 帧整片基准使用原始 FaceSwap CLI，端到端只扣同次模型加载。以下三行均保留 29 次前向，SGLang 两组的最终 MP4 与原版 SHA-256 一致。

| 已完成的整片对照 | H3 秒 | H3 加速比 | 端到端秒 | 端到端加速比 |
| --- | ---: | ---: | ---: | ---: |
| 原版 FaceSwap CLI | 550.09 | 1.00× | 595.18 | 1.00× |
| `full --no-cache`，锁页合并，开启逐步追踪 | 482.09 | 1.14× | 498.65 | 1.19× |
| `exact`，预热头像，新视频 | 455.77 | 1.21× | 462.16 | 1.29× |

上一批五个可选开关完成了[分项验证](OPTIMIZATIONS.md#无损优化分项实测)。90 帧无缓存输入编码从 18.45 秒降到 12.36 秒，预热头像换新视频从 13.45 秒降到 11.32 秒。22、90 帧输入编码张量逐位一致，22、90、362 帧媒体回放的成片和预览哈希一致。以上历史加速比不包含这五项。

本轮新增[视频 VAE 融合](OPTIMIZATIONS.md#视频-vae-融合)。90 帧单独测试，引导视频编码相对上一版 `--exact-vae-encoder` 节省 0.90 秒，视频解码相对原生实现节省 0.95 秒。解码允许浮点舍入差异，整片同时记录严格校验与画质校验。容器内 143 项换脸测试和 1 项原生接口集成测试通过。

以下章节保留早期实验的原始计时方式，部分 CLI 和 HTTP 列含启动或轮询。跨配置统一比较请使用[整片对照表](OPTIMIZATIONS.md#90-帧的主要结论)。

### 快速模式单卡实测

以下历史数据使用 7 或 9 次前向，当时允许平均 Y SSIM 等于 0.99。当前 15 次前向的测试见 [FAST.md](FAST.md#362-帧怎样验收)。

2026-12-12，单张 L40S，镜像 `faceswap-l40s:vsr-zy-v1`（`c0522cd255b1`），原生 SGLang HTTP 服务。使用 `faceswap/datas/frame_lengths`，1024×576、seed 42。启动参数为 `--denoise-profile fast --precompute-head case1_022f/input/1.png 1024 576 42`，其余保持默认。以下时间单位为秒。

| 帧数与输入 | 前向次数 | 原版 H3 | 上一版无损 H3 | 快速 H3 | 较无损 H3 降幅 | 原版 CLI | 快速 HTTP | 模型进程全流程 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 22，服务启动后首条视频 | 7 | 131.07 | — | 28.48 | — | 340.00 | 32.07 | 31.36 |
| 22，连续重复两次的均值 | 7 | 131.07 | 92.45 | 24.23 | 73.8% | 340.00 | 27.05 | 25.94 |
| 39，同一参考图换视频 | 7 | 218.37 | 169.95 | 48.69 | 71.4% | 418.94 | 52.12 | 51.99 |
| 22，从 39 帧切回 | 7 | 131.07 | 96.69 | 28.95 | 70.1% | 340.00 | 32.06 | 31.58 |
| 56，更换参考图和视频 | 9 | 316.74 | 267.23 | 100.28 | 62.5% | 541.03 | 116.20 | 115.36 |

- H3 包含条件编码、去噪和解码。模型进程全流程另含准备与后处理。HTTP 从提交到客户端轮询到完成，间隔 2 秒，不计启动、下载和质量检查。CLI 每次包含独立进程和权重加载。严格对照采用同日相同输入的历史记录。上一版 56 帧使用带逐步追踪的离线引擎，存在同机负载，不能直接等同于空闲卡 HTTP 实测。
- 本次 22 帧两次热请求 HTTP 分别为 26.05、28.06，较上一版无损服务 95.16 秒的均值降低 71.6%。39 帧较上一版 178.30 秒降低 70.8%。22 帧切回时和 39 帧都没有命中视频准备和引导 VAE 缓存。
- 从发起容器启动到首次健康检查通过约 245 秒，包含模型进程预加载 166.98 秒，其中参考图 PNG 准备 3.20 秒。本次启动与其它独立验证有重叠。正式请求期间，每 4 秒采样其它 GPU，最大显存占用 0 MiB。快速模式下模型进程最大峰值分配 26.41 GiB。

| 帧数 | Y PSNR (dB) | Y SSIM | Y MAE | UV MAE | 最差帧 PSNR (dB) | 最差帧 SSIM | 最差区域 RMSE | 帧间差分 MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 22 | 46.85 | 0.990479 | 0.678 | 0.370 | 46.04 | 0.989272 | 5.34 | 0.515 |
| 39 | 46.06 | 0.990218 | 0.742 | 0.374 | 44.88 | 0.988537 | 7.90 | 0.495 |
| 56 | 46.31 | 0.990310 | 0.852 | 0.413 | 45.59 | 0.988835 | 3.92 | 0.767 |

全部 6 个任务通过 `--check-quality` 与下载校验。四次 22 帧 MP4 的 SHA-256 相同。相对于独立 CLI，快速模式均存在像素差异。重新运行默认无损模式后，22 帧通过 7 项严格校验，29 步视频和音频 latent 对照原始采样循环完全一致。另以 seed 17 在 22 帧做同引擎 29 次与 7 次前向对照，亮度 PSNR 为 45.80 dB，SSIM 为 0.990250。

这是该次实验的速度边界。22 帧尝试 6 次前向时 SSIM 约 0.98890，56 帧尝试 8 次时约 0.98978，均未达标。该次完整模型调参与评估使用相同的三段视频。后续补测的 90 和 362 帧见[不同帧长对照](OPTIMIZATIONS.md#不同帧长)。

### 上一版无损服务

2026-12-12 在 `faceswap-l40s:vsr-zy-v1` 中，使用单张 L40S、同一 MiniMax-H3、Qwen 与 LoRA，1024×576、BF16、29 步、seed 42。原生服务使用 `--precompute-head case1_022f/input/1.png 1024 576 42`，其余优化均取默认值。Docker 启动到健康检查约 284 秒，其中模型进程预加载 194.45 秒。就绪后的 HTTP 耗时包含轮询，下载和精度比较另计。

| 22 帧条件 | 客户端 s | H3 s | 模型进程峰值 GiB |
| --- | ---: | ---: | ---: |
| 原版 CLI，每次启动进程和加载模型 | 340.00 | 131.07 | — |
| 上一版服务，已预计算参考图，视频首次输入 | 122.31 | 115.01 | 14.57 |
| 本版服务，视频首次输入，同机有其他 GPU 作业 | 130.21 | 123.00 | 24.86 |
| 本版服务，从 39 帧切回，其他 GPU 空闲 | 104.19 | 96.69 | 24.86 |
| 本版服务，重复输入，其他 GPU 空闲时两次均值 | 95.16 | 92.45 | 24.86 |

其他 GPU 空闲时，先重复 22 帧两次，再换 39 帧，最后切回 22 帧。后两次输入视频均未命中视频准备和引导 VAE 缓存，三项参考图缓存均命中。切回 22 帧的 H3 相对原版 CLI 缩短 26.2%，重复输入的 H3 缩短 29.5%。两种场景都执行全部 29 次前向。39 帧的 HTTP 为 178.30 秒，H3 为 169.95 秒，原版 H3 为 218.37 秒。

以上四次测量期间，其他 GPU 的显存采样均为 0 MiB。容器启动和首请求与其他单卡作业有重叠，首请求比上一版历史记录多 7.90 秒。下表也有同机负载，另包含逐步同步和哈希。不同轮次的主机负载和缓存状态会影响结果，样本量不足以估算延迟分位数。

| 完整模型验证 | 原版 CLI H3 s | 开启追踪 H3 s | 耗时降幅 | 逐步一致 | 最终视频最大绝对差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 22 帧，新参考图 | 131.07 | 128.80 | 1.7% | 29/29 | 0 |
| 39 帧，同图换视频 | 218.37 | 175.61 | 19.6% | 29/29 | 0 |
| 56 帧，新参考图 | 316.74 | 267.23 | 15.6% | 29/29 | 0 |

三行均为 `batch --preload --trace-latents`，未指定预计算参考图。22 帧和 39 帧依次提交到同一进程，56 帧由独立进程运行。每组相对原版采样循环核对视频、音频各 29 个目标张量指纹，同时对独立 CLI 检查 7 项产物。三段结果共 117 帧，最终 MP4 与各自的原始 CLI 文件逐字节相同。全量 21 个帧长均做过输入检查、静音编码验证和小画布调度回归，完整模型比对仅覆盖这三个帧长。

22 帧单步前向计时里，Q/K 归一化和 RoPE 合并后 50 层合计 47.88 ms，分开执行时为 94.87 ms。其他单卡作业同时运行时，注意力投影、MLP 投影和 FlashAttention 2 共占 51.9%，其他操作及等待占 42.8%。同机争用会改变比例，不能据此推导硬件绝对极限。需要复测时按第 1 节执行 `tune --profile-step`，用 `--no-optimize` 关闭本轮优化。

## 7. 上一版仅做启动预计算的 L40S 容器实测

2026-12-12，在 `faceswap-l40s:vsr-zy-v1` 中使用与第 8 节相同的权重、LoRA、BF16、29 步、seed 42 和 1024×576 画布。三套原生服务分别占用一张 L40S，在同一台机器上并行运行。客户端和逐帧比较器均在对应的服务容器内执行。下表单位为秒，每种条件测量一次。

| 启动参数 | Docker 启动至健康检查 | 模型进程预加载 | 其中 AdaLN 建表 | 其中静音编码 | 其中参考图处理 | 就绪时模型分配显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 默认 | 约 229 | 151.18 | 14.82 | 3.61 | — | 11.98 GiB |
| `--precompute-head` | 约 256 | 177.85 | 14.73 | 3.61 | 27.40 | 11.98 GiB |
| `--no-adaln` | 约 266 | 173.56 | — | 3.54 | — | 11.25 GiB |

| 配置及请求顺序 | 参考图缓存 | HTTP | 准备 | H3 推理 | 其中 Run DiT | 后处理 | 模型进程峰值分配 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 默认，22 帧首请求 | 未命中 | 150.37 | 19.85 | 128.80 | 112.81 | 1.53 | 20.43 GiB |
| 默认，22 帧重复 | 命中 | 126.21 | 5.14 | 118.03 | 113.65 | 1.45 | 14.58 GiB |
| 默认，39 帧同图 | 命中 | 208.36 | 6.53 | 199.25 | 192.62 | 1.64 | 14.83 GiB |
| 指定参考图，22 帧首请求 | 命中 | 122.31 | 5.66 | 115.01 | 110.65 | 1.34 | 14.57 GiB |
| 指定参考图，56 帧换图 | 未命中 | 328.50 | 16.28 | 308.76 | 288.29 | 2.16 | 20.43 GiB |
| 关闭 AdaLN 表，22 帧首请求 | 未命中 | 166.27 | 16.81 | 147.60 | 134.22 | 1.38 | 19.69 GiB |
| 关闭 AdaLN 表，22 帧重复 | 命中 | 128.20 | 5.69 | 119.39 | 115.03 | 1.50 | 13.85 GiB |

HTTP 用时从提交到客户端轮询完成，包含至多约 2 秒的轮询间隔，下载和精度比对另计。H3 推理含条件编码、去噪、解码和中间文件保存。`Run DiT` 对应镜像的 `run_main`，其中也包含模型卸载、VAE 解码和保存。参考图缓存列表示描述、H3 条件、参考图 VAE 三项的命中情况。本轮三项始终同时命中或同时未命中。显存数据来自模型进程的 PyTorch 分配统计。

- 相比第 8 节主服务，默认 22 帧首请求从 325.49 秒降至 150.37 秒，同图重复请求从 130.51 秒降至 126.21 秒。加上就绪时间，估算从容器启动到首个结果约从 419 秒降至 379 秒。常驻服务能直接受益于提前加载，按需启动的任务仍需计入启动时间。
- 常用参考图在启动时多花 27.40 秒，22 帧首请求的准备和输入编码合计从 35.82 秒降至 10.00 秒。换图后按实际输入重算。关闭和开启 AdaLN 表的 22 帧重复请求相差约 2 秒。同机负载、不同 GPU 和轮询间隔都会影响计时，需更多重复样本评估稳定收益。
- 7 次请求中模型加载用时均为 0 秒，静音缓存全部命中。对原版 CLI 基线的 7 项比对每次都通过，最终视频逐帧 MAE 和最大绝对差均为 0。下载结果与服务端文件逐字节相同。
- `verify-silence` 对 21 个帧长分别调用原版音频 VAE，逐元素最大绝对差为 0，CPU 和 CUDA 随机数状态不变。22、39、56 帧在线编码中位数约 87–97 毫秒，缓存复制约 4–5 微秒。`verify-adaln` 校验 58 组时间输入 × 50 层及 58 个输出投影，合计 2,958 项，最大绝对差为 0。
- 容器内 31 项换脸测试、1 项原生接口集成测试及前后处理回放通过。21 个帧长的 609 步采样回归采用小画布和合成速度张量。完整模型实测覆盖 22、39、56 帧。

## 8. 优化前的 L40S 容器实测

2026-12-12，镜像 `faceswap-l40s:vsr-zy-v1`（ID 前缀 `c0522cd255b1`），每项任务单卡执行，原生服务与独立 CLI 对照使用同机不同 L40S。先启动服务并等待 `/health` 成功，再提交任务。视频 1024×576，seed 42，29 步，保留原版 BF16 和 block offload。同机还运行了其他 GPU 测试，主机内存和文件系统负载可能影响耗时。

| 22 帧执行入口 | 首次请求用时 | 重复请求用时 | 首次 H3 推理 | 重复 H3 推理 |
| --- | ---: | ---: | ---: | ---: |
| 原版 CLI | 340.00 s | — | 131.07 s | — |
| SGLang HTTP | 325.49 s | 130.51 s | 137.10 s | 122.60 s |
| SGLang 离线原生 Pipeline | 317.41 s | 132.46 s | 127.79 s | 124.19 s |
| 单独调用换脸引擎 | 303.74 s | 162.68 s | 131.35 s | 155.09 s |

原版 CLI 每次重新启动进程。SGLang 用时从提交任务到获取完成状态，不含启动容器和调度服务、视频下载及精度比对，HTTP 每 2 秒查询一次。H3 推理包含条件编码、去噪、VAE 解码和保存内部生成视频，单列的模型加载包含 LoRA 合并。原版使用日志中的 `RUN pipeline`。每个条件各一次，不能由此推断并发吞吐或延迟分位数。

22 帧服务重复请求省下 169.67 秒模型加载，描述与条件缓存均命中。两次日志中的 `Run DiT` 分别为 119.41 秒和 117.90 秒，主要收益来自模型常驻和条件复用。原生服务 22 帧的两次结果、离线和直接引擎各两次，分别与数据集已有基线及本轮新生成的原版基线通过 7 项严格比较。

- 21 个输入（22 到 362 帧）均通过宿主机与容器内预检。H3 和 4B 共 34 个分片通过索引、头部和文件长度检查。LoRA 含 208 对低秩矩阵、624 个张量。预检不包含全量权重散列。
- `test` 中的 CUDA 逐步回归使用真实 H3 packer、原始 scheduler、64×96 小画布和合成速度张量。21 个帧长共 609 步，逐步时间值、索引、视频与音频 latent 均一致。这一检查只覆盖调度和更新数学。
- `test-native` 是进程内 FastAPI 集成单测，使用替身引擎。上表原生服务由 `launch_server`、真实 Scheduler、GPUWorker、三个原生 Stage 和镜像中的完整模型执行。

### 常驻服务更换视频与参考图

在同一服务上依次提交 22 帧、重复 22 帧、39 帧和 56 帧。计时单位为秒。

| 帧数与输入 | 原版 CLI | SGLang HTTP | 准备 | 加载 | H3 推理 | 后处理 | 模型进程峰值分配 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 22 帧，首次 | 340.00 | 325.49 | 15.84 | 169.67 | 137.10 | 1.93 | 13.07 GiB |
| 22 帧，同一参考图 | 340.00 | 130.51 | 6.13 | 0.00 | 122.60 | 1.41 | 13.07 GiB |
| 39 帧，同一参考图 | 418.94 | 210.37 | 6.11 | 0.00 | 201.36 | 1.63 | 14.10 GiB |
| 56 帧，新参考图 | 541.03 | 334.55 | 12.76 | 0.00 | 319.28 | 2.07 | 18.10 GiB |

39 帧与 22 帧使用相同的参考图和提示词，命中描述与条件缓存。56 帧改用另一张图，两个缓存均未命中，保留常驻 H3。每次均通过原版 7 项比对和 HTTP 下载校验，最终视频逐帧 MAE 和最大绝对差均为 0。峰值分配来自模型进程的 `torch.cuda.max_memory_allocated()`，未计入 CUDA 上下文、保留显存与调度器。

另用依赖锁独立复建调度环境，将客户端和服务放入同一容器，22 帧首请求耗时 298.63 秒，H3 推理 123.08 秒，再次通过逐帧对照。两次从容器启动到首次健康检查通过的时间分别约为 94 秒和 78 秒。

共通过 23 项换脸单测、1 项原生服务集成单测和 15 项既有 H3 去噪回归测试。完整模型实测覆盖 3 个帧长，其余 18 个长度仅做输入预检和逐步调度回归。
