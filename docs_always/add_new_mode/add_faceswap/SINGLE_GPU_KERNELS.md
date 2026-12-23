# MiniMax-H3 单张 L40S 的 Attention 与长序列 FFN

本页记录第一版内核及其默认门槛。新版 [`DIT_OPT` 开关与实测](DIT_OPT.md) 支持 256 行查询分块、中等长度 FFN 融合和末层目标输出裁剪。

在 [P1 服务配置](cli/DEPLOY.md) 上，建议先开 `SM89_ATTENTION=1`，长片再加 `FFN_EPILOGUE=1`。两者沿用 P1 的缓存、合并后的 LoRA、BF16 投影、全部 K/V 和 29 次真实前向。所有新选项默认关闭。[实测数据与逐次记录](H3_SINGLE_GPU_KERNELS.json)给出了本次使用的配置和对照结果。

## 启动

以下命令从 `sglang/` 执行。仅使用 FFN 时可以跳过构建。

```bash
bash benchmark/faceswap/sm89/build.sh
GPU=0 SM89_ATTENTION=1 FFN_EPILOGUE=1 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh P1
```

在 `P1` 前加 `--print` 可核对命令。撤掉这两个环境变量后，按原命令重新启动即可恢复原 P1。现有服务实例不受环境变量变化影响。

[构建脚本](../../../benchmark/faceswap/sm89/build.sh)用服务镜像的 nvcc 编译独立库，保留原 FlashAttention 安装。默认使用 `outputs/faceswap/kernels/flash_attn-2.7.0.post2.tar.gz`，本地没有时从 PyPI 下载。离线环境可用 `FA2_ARCHIVE` 指定同版本源码包。两种来源均先校验 SHA-256。产物为 `outputs/faceswap/kernels/h3_sm89.so`。自定义路径时构建和运行均设置 `FACESWAP_SM89_LIB`。脚本将库只读挂载到容器的 `/opt/faceswap-sm89.so`。显式启用且缺少文件时，启动脚本会提示构建。

| P1 环境变量 | 直接使用 CLI 时的参数 | 使用条件 |
|---|---|---|
| `SM89_ATTENTION=1` | `--sm89-attention` | SM89、单卡、BF16、`--reuse-invariants`，连续的 56 头 × 128 维输入 |
| `FFN_EPILOGUE=1` | `--ffn-epilogue` | SM89、开启缓存和 `--exact-swiglu`，每次 FFN 至少 98,304 行 |
| `FFN_TILE_ROWS=32000` | `--ffn-tile-rows 32000` | 单卡、`--exact-swiglu`、至少 98,304 行。也支持 `--no-cache`。上限取 4096 到 65536 之间的 256 的倍数 |

两种新 FFN 路径只能选一种，均与 `--adaptive-ffn`、`--bf16-gemm` 互斥。三项均不支持量化、参考模式和多卡 DiT。分块能进一步限制单次 FFN 的中间张量大小，但这次长片首步输出有可测差异。需要优先保持数值一致时选融合路径。

## 真实输入实测

2026-12-19，NVIDIA L40S，`faceswap-l40s:service`，Torch 2.5.1+cu124，Triton 3.1.0，FlashAttention 2.7.0.post2。画布 1024×576，seed 42。首步对照在同一进程、同一张卡上使用相同的 50 层模型和打包输入。以 CUDA Event 测量第 0 步完整模型前向，不含输入编码、调度器更新和视频编解码。峰值为 PyTorch 已分配显存，包含模型和激活。

### 预热后的首步

基准和候选各预热一次，然后按正反顺序交替，取各自的中位数。90 帧常驻 16 层，362 帧常驻 0 层。每组固定权重放置。下表时间为秒。

| 输入与方案 | 每组次数 | Attention | FFN | 50 层前向 | 耗时减少 | 峰值 GiB |
|---|---:|---:|---:|---:|---:|---:|
| 90 帧，SM89 | 4 | 7.789 → 7.412 | 3.824 → 3.860 | 14.563 → 14.240 | 2.22% | 29.30 → 29.30 |
| 362 帧，SM89 与融合 FFN | 2 | 108.738 → 102.556 | 18.597 → 16.290 | 138.920 → 130.521 | 6.05% | 30.13 → 27.15 |

90 帧四组和 362 帧两组首步对照中，优化组每组都更快，目标视频和音频噪声预测的最大绝对差均为 0。362 帧两次分别省下 8.31、8.49 秒。Attention 耗时下降 5.69%，FFN 耗时下降 12.40%。已分配峰值减少 2.98 GiB，分配器保留显存的峰值中位数均为 38.17 GiB。

362 帧的首步包含全部 127,711 行，末层查询缩短到 62,838 行，仍然读取全部 K/V。两次优化组均命中 50 层 SM89 Attention、49 层融合 FFN，Attention 零回退。362 帧未跑完整 29 步，不能按首步加速比例推算整片收益。

### 362 帧首次前向对照

每行是独立的一次基准和一次候选，均先运行基准，未做整步预热。各行使用不同的 L40S。FFN 分项包含首次自检等开销。三组基准均发生一次分配重试，三组候选均为零。

| 方案 | Attention 秒 | FFN 秒 | 50 层前向秒 | 峰值 GiB | 视频 / 音频相对 L2 |
|---|---:|---:|---:|---:|---:|
| 仅分块，上限 32,000 行 | 108.21 → 110.09 | 18.65 → 16.45 | 138.42 → 138.24 | 30.07 → 27.15 | 0.786% / 1.193% |
| 仅融合 FFN | 105.87 → 108.05 | 18.40 → 16.14 | 135.71 → 135.74 | 30.07 → 27.15 | 0 / 0 |
| SM89 与融合 FFN | 105.75 → 102.04 | 18.62 → 20.44 | 135.70 → 134.10 | 30.07 → 27.15 | 0 / 0 |

三组均在 49 个普通层使用所选 FFN，末层按实际查询行数走原路径。仅融合 FFN 时，分项耗时少 2.26 秒，但 Attention 同时慢了 2.18 秒。仅看 FFN 的收益会高估整步收益。相对 L2 比较调度器更新前的目标噪声预测，分块会改变矩阵乘法形状和归约顺序。

### 90 帧整片验证

`case2_090f` 全片实际执行 29 步，两组的 29 份视频和 29 份音频 latent 指纹全部一致。按仓库 `parity.ARTIFACTS` 比对，7 个文件 SHA-256 全部一致，包括 `headswap_24fps.mp4` 和 `result.mp4`。SM89 命中 1,450 次，回退 0 次，末层短查询命中 29 次。33,739 行低于 FFN 门槛，融合 FFN 命中 0 次。

原 P1 和优化 P1 相对历史 A0 均通过画质检查，Y-PSNR 为 48.733 dB，Y-SSIM 为 0.991442。两者与 A0 的视频文件均存在原有差异。两次运行均启用轨迹记录，各自在一张 L40S 上运行，扣除模型加载后分别为 467.38、465.64 秒。由于使用不同物理卡且各跑一次，这组数据主要用于验证输出。评估速度请参考同卡交替计时。

## 单算子对照

下表使用随机 BF16 输入、56 头、头维度 128。普通层查询行数与 K/V 相同，末层只截取 Q 的后缀。按正反顺序交替测量，记录中位数，不含投影或归一化。六种形状均与服务镜像中的 FA2 逐位一致。

| 帧数 | K/V 行数 | 末层 Q 行数 | 每组次数 | 普通层 FA2 → SM89 毫秒 | 末层 FA2 → SM89 毫秒 |
|---:|---:|---:|---:|---:|---:|
| 22 | 10,248 | 4,106 | 48 | 13.832 → 13.750 | 5.919 → 5.842 |
| 90 | 33,739 | 15,852 | 20 | 144.917 → 137.457 | 68.836 → 65.769 |
| 362 | 127,711 | 62,838 | 8 | 2117.932 → 1995.636 | 1045.325 → 984.606 |

FFN 使用第 0 层的原始权重，未合并 LoRA，输入为 127,711 行随机 BF16，seed 974，每组 8 次。单层完整 FFN 中位数从 357.36 毫秒降至融合的 309.94 毫秒，输出最大绝对差为 0。上限 32,000 行的分块为 305.21 毫秒，输出相对 L2 为 0.3154%。相对调用前的额外分配峰值依次为 11.51、4.69、3.84 GiB。单层测量不包含上游激活和其他模块，不能把这组显存差直接用作整步节省量。

## 实现和回退

- [SM89 Attention](../../../python/sglang/multimodal_gen/runtime/faceswap/sm89_attention.py)沿用 FA2 的完整非因果计算。每个 warp 负责完整的若干行。只有全部线程都确认这些行的运行最大值没有增加时，[softmax 修改](../../../benchmark/faceswap/sm89/softmax.patch)才省去重复的最大值归约和输出乘一，保留分母更新。模型启动时与 FA2 对照等长和短 Q。架构、布局或自检不符时使用原 FA2。CUDA 启动错误向上报告。
- [融合 FFN](../../../python/sglang/multimodal_gen/runtime/faceswap/swiglu_epilogue.py)直接读取合并后的原权重，在寄存器内完成上投影的 FP32 累加、BF16 舍入、原表 SiLU 和门控乘法，写出激活结果。沿用原下投影。长请求首次命中时自检。权重带偏置、额外 LoRA 分支或不符合原布局时使用原逻辑。
- [分块 FFN](../../../python/sglang/multimodal_gen/runtime/faceswap/swiglu.py)沿行划分，每一片完整计算上投影、SwiGLU 和下投影。继续使用缓存的 BF16 SiLU 表，保持权重放置。上限可以大于实际均衡后的每片行数。
- 在 `metrics.json` 中检查 `execution.sm89_attention`、`denoise.invariants.sm89_calls`、`denoise.invariants.sm89_fallbacks`、`denoise.ffn_epilogue.calls` 和 `denoise.ffn_tiling.tiled_calls`。若出现 `fallback`，可查看具体原因。这里的数值一致性结论只覆盖表中输入、权重和软件环境。

## 复测

```bash
export GPU=0 FACESWAP_IMAGE=faceswap-l40s:service FACESWAP_CPU_THREADS=8
export OUT_ROOT=$(mktemp -d "$PWD/outputs/faceswap/single-XXXXXXXX")
run=benchmark/faceswap/run.sh
p1=(--preload --optimize --exact-only --cache --adaln --cache-guide
    --pin-before-merge --stage-conditioner --reuse-conditions --parallel-prepare
    --gpu-guide --overlap-encoders --fused-vae-encoder --fused-vae-decoder
    --parallel-post --event-offload --resident-blocks 16 --reuse-invariants
    --fused-norm --target-only-last-block --operator-fusion)

bash "$run" tune --kernel-step --case case2_090f --samples 4 "${p1[@]}" --sm89-attention
bash "$run" tune --kernel-step --case case2_362f --samples 2 "${p1[@]}" --sm89-attention --ffn-epilogue
bash "$run" tune --kernel-step --case case2_362f --samples 1 "${p1[@]}" --ffn-tile-rows 32000

bash "$run" bench-attention --sm89 --rows 127711 --suffix 62838 --samples 8 --output "$OUT_ROOT/attention.json"
bash "$run" bench-epilogue --rows 33739 127711 --samples 8
bash "$run" bench-ffn --rows 33739 62838 127711 --tile-rows 16384 32000 64000 --samples 8
```

`tune --kernel-step` 仅测首步，结果在任务目录的 `ffn_step.json`。当 `--samples` 大于 1 时，另做一轮预热。若选择长序列 FFN 但输入不足 98,304 行，或候选内核实际命中为零，对照会报错。整片使用 `batch`，可按下列命令验证输出。

```bash
OUT_ROOT="$OUT_ROOT/base" bash "$run" batch --case case2_090f --check-quality --trace-latents "${p1[@]}"
OUT_ROOT="$OUT_ROOT/new" bash "$run" batch --case case2_090f --check-quality --trace-latents "${p1[@]}" --sm89-attention --ffn-epilogue
python3 benchmark/faceswap/compare_trace.py "$OUT_ROOT"/base/*/latents.json "$OUT_ROOT"/new/*/latents.json
sha256sum "$OUT_ROOT"/{base,new}/*/result.mp4
FACESWAP_SM89_LIB="$PWD/outputs/faceswap/kernels/h3_sm89.so" bash "$run" test
```
