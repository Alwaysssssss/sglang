# P1 单卡 DiT 优化

本页记录 `DIT_OPT=1` 的行为与测试。新增的 [`DIT_OPT=tuned` 与多条条件缓存](DIT_TUNED.md) 可独立启用，保留本页的启动选项。

适用于 MiniMax-H3 换脸、单张 L40S、已合并的 LoRA 和 BF16。优化保留全部 K/V、每个注意力头、50 层计算及 29 次真实前向，不启用量化、跳步或近似缓存。矩阵形状和浮点归约顺序会影响舍入，整片输出可能不同。默认关闭。

## 启动和恢复

从 `sglang/` 执行。首次使用或从旧版升级时，[重新构建独立 SM89 库](../../../benchmark/faceswap/sm89/build.sh)。已有新版库可跳过构建。

```bash
bash benchmark/faceswap/sm89/build.sh
GPU=0 DIT_OPT=1 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh P1
```

按[部署手册](cli/DEPLOY.md)停止并移除原容器后，用以下命令恢复原 P1。

```bash
GPU=0 DIT_OPT=0 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh P1
```

在 `P1` 前面加 `--print` 只查看展开的命令。总开关由 [serve.sh](cli/serve.sh) 解析，启动后修改环境变量不会影响已有进程。省略 `DIT_OPT` 时，兼容[上一版独立配置](SINGLE_GPU_KERNELS.md)，所有新增选项默认关闭。显式设为 0 时，脚本忽略下表各项和旧的 `FFN_TILE_ROWS`，避免残留环境变量影响回退。多卡模式不接受 `DIT_OPT=1`。

| 环境变量 | `DIT_OPT=1` 的取值 | 直接使用 worker CLI 的等效参数 |
|---|---|---|
| `SM89_ATTENTION` | 1 | `--sm89-attention` |
| `SM89_WIDE_KV` | auto | `--sm89-wide-kv auto` |
| `FFN_EPILOGUE` | 1 | `--ffn-epilogue` |
| `FFN_EPILOGUE_MIN_ROWS` | 32768 | `--ffn-epilogue-min-rows 32768` |
| `FFN_EPILOGUE_TILE_ROWS` | 0 | `--ffn-epilogue-tile-rows 0` |
| `TARGET_OUTPUT` | 1 | `--target-output` |

启用组合后仍可逐项覆盖。例如 `DIT_OPT=1 SM89_ATTENTION=0` 只用 FFN 和末层裁剪，不需要独立库。`DIT_OPT=1 TARGET_OUTPUT=0` 保留全长 Q 投影和原输出头。直接执行 CLI 时沿用 P1 基础参数和缓存，布尔项可加 `--no-` 关闭，详见[参数表](cli/cli_parameters.md)。

## 三项改动

- [SM89 Attention](../../../python/sglang/multimodal_gen/runtime/faceswap/sm89_attention.py) 按每个请求的完整 K/V 行数选一次分块。少于 98,304 行使用 128×32，达到该值使用 256×32。后者让八个 warp 复用 K/V 数据。两者的归约顺序相同。可用 `SM89_WIDE_KV=0` 固定 128×32，或用 `32`、`64` 固定 256×32、256×64。64 会改变 softmax 的舍入。自动模式启动时对普通和末层短查询分别自检两种内核。
- [融合 FFN](../../../python/sglang/multimodal_gen/runtime/faceswap/swiglu_epilogue.py) 在上投影中完成 BF16 舍入、SiLU 查表和门控，减少中间张量读写。按每层实际行数判断。门槛可设 16,384 至 98,304，组合使用 32,768。90 帧的普通层有 33,739 行，末层有 15,852 行，融合 49 层。362 帧对应 127,711 和 62,838 行，融合全部 50 层。
- [末层裁剪](../../../python/sglang/multimodal_gen/runtime/faceswap/target_output.py) 将已有的目标查询裁剪前移到 Q 投影、RMSNorm 和 RoPE。末层 K、V 仍覆盖所有条件行。输出归一化、视频和音频投影仅处理调度器会读取的目标行，保留原输出形状。无法验证连续目标后缀时沿用原路径。不会跨层复用依赖当前激活的归一化结果或旋转后的 Q/K。

可选 `FFN_EPILOGUE_TILE_ROWS=16384` 仅对至少 98,304 行的融合 FFN 分片。该值须为 4,096 至 65,536 内的 256 倍数，0 关闭。与旧的非融合 `FFN_TILE_ROWS` 互斥。单算子可以节约中间张量显存，实测 362 帧整步峰值未降低，组合默认不分片。

显式启用 SM89 时，启动脚本检查独立库是否存在。指定旧库、设备不匹配或数值自检未通过时，运行时保留 FA2。检查 `metrics.json` 的 `execution.sm89_attention` 和 `denoise.invariants` 下的 `sm89_wide_kv`、`sm89_calls`、`sm89_fallbacks`、`target_q_hits`、`target_output_hits`。融合和分片次数见 `denoise.ffn_epilogue.calls` 和 `tiled_calls`。参数已开启不代表算子一定命中。

## 实测方法

2026-12-19，单张 NVIDIA L40S，`faceswap-l40s:service`，Torch 2.5.1+cu124，FlashAttention 2.7.0.post2，Triton 3.1.0，1024×576，seed 42。[逐次记录](H3_DIT_OPT.json)包含启动选项、各次耗时、显存和误差。各实验可在不同物理卡并行，比较时仅使用同卡、同进程、同一份输入的成对数据。

`tune --kernel-step` 在调度器第 0 步更新前，交替执行完整的 50 层前向，先按基准、候选各预热一次，然后正反交替计时。CUDA Event 包含权重等待，不含编码、调度器更新和解码。90 帧固定常驻 16 层，362 帧固定常驻 0 层。速度按两组中位数计算。显存取 PyTorch 已分配峰值的中位数。相对 L2 比较同一输入的目标噪声预测，整片画质另测。

### 原 P1 与开启组合后

两侧使用相同 P1 配置，关闭时为原 FA2 和原缓存 FFN。离线对照在候选侧固定了自动策略对相应长度选中的分块，90 帧为 128×32，362 帧为 256×32。真实服务的总开关另用 22 帧验证。

| 输入 | 每组次数 | 关闭时首步 | 开启时首步 | 耗时减少 | 峰值已分配显存 |
|---|---:|---:|---:|---:|---:|
| 90 帧 | 4 | 14.850 秒 | 14.302 秒 | 3.69% | 29.30 → 28.52 GiB |
| 362 帧 | 2 | 139.769 秒 | 124.174 秒 | 11.16% | 30.13 → 27.15 GiB |

六对中开启后均更快，计时轮均无显存分配重试。362 帧的 Attention 从 109.218 降至 95.806 秒，FFN 从 18.698 降至 16.857 秒，权重等待从 0.250 降至 0.042 秒。视频预测最大绝对差为 0，音频相对 L2 为 7.44×10⁻⁷。362 帧仅测首步，未运行完整 29 步。

单卡测试报告为 301 项，另有一个依赖两张可见 GPU 的测试类跳过。原生 SGLang 的服务注册与 HTTP 测试通过。

### 相对上一版独立内核

此处对照为 `SM89_ATTENTION=1 FFN_EPILOGUE=1`，使用本次构建中的 128×32 内核和 98,304 行门槛。除最后一行外，候选均将融合门槛降至 32,768，并启用末层输出裁剪。

| 输入及候选 | 每组次数 | 基准秒 | 候选秒 | 耗时减少 | 视频 / 音频相对 L2 |
|---|---:|---:|---:|---:|---:|
| 90 帧，自动选择 128×32 | 4 | 14.364 | 14.349 | 0.11% | 7.08×10⁻⁷ / 4.30×10⁻⁷ |
| 90 帧，固定 256×32 | 4 | 13.940 | 13.733 | 1.49% | 7.08×10⁻⁷ / 4.30×10⁻⁷ |
| 90 帧，固定 256×64 | 4 | 14.189 | 13.709 | 3.38% | 0.888% / 1.242% |
| 362 帧，256×32 | 2 | 130.020 | 125.496 | 3.48% | 0 / 7.44×10⁻⁷ |
| 362 帧，固定 256×64 | 2 | 129.168 | 121.697 | 5.78% | 0.787% / 1.228% |
| 362 帧，仅分片融合 FFN，16,384 行 | 2 | 130.609 | 130.116 | 0.38% | 0.786% / 1.193% |

90 帧强制 256×32 后，Attention 分项从 7.275 秒升至 7.447 秒。362 帧同一分项从 102.061 秒降至 97.602 秒，因此自动模式只为长序列切换。98,304 是沿用的长序列门槛，尚未逐长度扫描临界点。256×64 的首步误差更大，作为可选项保留。

90 帧自动模式相比上一版的 0.11% 差异很小，主要收益是峰值显存降低 0.78 GiB。记录中的 `mid90` 与多个模型加载重叠，单次等待权重最高达 12.58 秒，仅用于诊断。两组 362 帧宽分块实验的基准各出现一次显存分配重试，已计入总耗时。只看未重试的一对，256×32 从 130.111 降至 125.626 秒，256×64 从 128.253 降至 121.746 秒。

### 22 帧服务开关验证

同一张 L40S 上分别执行 `TRACE=1 DIT_OPT=1` 和 `TRACE=1 DIT_OPT=0`，两次都用 `serve.sh P1` 启动新实例，并通过 HTTP 提交 `case1_022f`。两组均完成 29 次前向。开启时命中 1,450 次 SM89、29 次短 Q 投影及 29 次目标输出裁剪，10,248 行低于融合 FFN 门槛。关闭后上述新路径均未调用。两次都通过样例自带的 A0 画质门槛。两份成片相互比较，Y-PSNR 为 48.030 dB，Y-SSIM 为 0.991277。

扣除模型加载，关闭 112.07 秒，开启 112.65 秒。每种配置仅测一次，短片未显示加速。测试结束后已停止并移除两个临时容器。

### 90 帧整片与画质

`case2_090f` 的三种分块均完整运行 29 步。每组 SM89 调用 1,450 次，回退 0 次，末层 Q 和输出头裁剪各命中 29 次，FFN 融合 1,421 次。参考成片取自[上一轮 90 帧验证](SINGLE_GPU_KERNELS.md)，该片与关闭组合的 P1 视频哈希相同。各次整片由不同物理卡执行，仅用于验证输出。

| 新组合的 Attention | 相对 P1 的 Y-PSNR | Y-SSIM | 最低单帧 Y-SSIM | 画质检查 |
|---|---:|---:|---:|---|
| 128×32，自动模式在 90 帧时的选择 | 48.484 dB | 0.991149 | 0.989913 | 通过 |
| 256×32 | 48.484 dB | 0.991149 | 0.989913 | 通过 |
| 256×64 | 48.491 dB | 0.991153 | 0.989927 | 通过 |

128×32 和 256×32 的 29 步视频、音频指纹与最终视频 SHA-256 在两者之间全部相同。相对原 P1，三种分块从第 1 次调度更新起均有指纹差异。三者也分别通过历史 A0 的独立画质检查。结果仅代表此样例和所测环境，不能据此承诺逐位一致或推算整片提速。

## 复测命令

在 `sglang/` 执行。服务与离线实验分开运行，选择一张空闲 GPU。

```bash
export GPU=0 FACESWAP_IMAGE=faceswap-l40s:service FACESWAP_CPU_THREADS=8
export OUT_ROOT=$(mktemp -d "$PWD/outputs/faceswap/dit-opt-XXXXXXXX")
run=benchmark/faceswap/run.sh
p1=(--preload --optimize --exact-only --cache --adaln --cache-guide
    --pin-before-merge --stage-conditioner --reuse-conditions --parallel-prepare
    --gpu-guide --overlap-encoders --fused-vae-encoder --fused-vae-decoder
    --parallel-post --event-offload --resident-blocks 16 --reuse-invariants
    --fused-norm --target-only-last-block --operator-fusion)
opt=(--sm89-attention --sm89-wide-kv auto --ffn-epilogue
     --ffn-epilogue-min-rows 32768 --ffn-epilogue-tile-rows 0 --target-output)
bash "$run" tune --kernel-step --case case2_090f --samples 4 "${p1[@]}" "${opt[@]}"
bash "$run" tune --kernel-step --case case2_362f --samples 2 "${p1[@]}" "${opt[@]}"
bash "$run" tune --kernel-step --kernel-baseline sm89 --case case2_362f --samples 2 "${p1[@]}" "${opt[@]}"
OUT_ROOT="$OUT_ROOT/off" bash "$run" batch --case case2_090f --trace-latents --check-quality "${p1[@]}"
OUT_ROOT="$OUT_ROOT/on" bash "$run" batch --case case2_090f --trace-latents --check-quality "${p1[@]}" "${opt[@]}"
FACESWAP_SM89_LIB="$PWD/outputs/faceswap/kernels/h3_sm89.so" bash "$run" test
bash "$run" test-native
```

首步数据写入任务目录的 `ffn_step.json`。整片的 `--check-quality` 使用样例自带的 A0 作为参照。另在服务镜像内执行 `python3 benchmark/faceswap/quality.py <关闭时的任务目录> <开启时的任务目录>` 比较开关两侧的成片。用 `compare_trace.py` 对比 29 步指纹时，存在任何浮点差异均可能导致非零退出码。
