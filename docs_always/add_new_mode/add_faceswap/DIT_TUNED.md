# P1 单卡按形状调优与多条条件缓存

后续版本的按长度比较、完整推理验证、启动和结果缓存选项见 [P1 扩展优化](DIT_EXTENDED.md)。本页的 `DIT_OPT=tuned` 仍可单独启动。

适用于 MiniMax-H3 换脸、单张 L40S、LoRA 合并和 BF16 推理。完整保留 50 层、每个注意力头的全部 K/V 和 29 次调度更新。没有量化、稀疏化、跳步或复用其他请求的去噪结果。256×64 分块会改变浮点归约顺序。默认不开启这组优化。

## 启动

在 `sglang/` 下执行。首次使用或从旧版升级时构建含新入口的独立库。当前工作区已构建。

```bash
bash benchmark/faceswap/sm89/build.sh
GPU=0 DIT_OPT=tuned CACHE_ENTRIES=2 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh P1
```

按[部署手册](cli/DEPLOY.md)停止并移除已有容器后，换用下表中的配置重启。加 `--print` 到 `P1` 前面可以只看展开的参数。[启动脚本](cli/serve.sh)只对 P1 接受这些 DiT 预设。

| 需求 | 启动环境变量 |
|---|---|
| 允许浮点归约改变，按普通层和末层实际形状选内核 | `DIT_OPT=tuned` |
| 保留上一版 Attention 分块，同时启用布局和 FFN 调优 | `DIT_OPT=tuned SM89_WIDE_KV=auto` |
| 使用[上一版单卡组合](DIT_OPT.md) | `DIT_OPT=1` |
| 恢复原 P1 | `DIT_OPT=0 CACHE_ENTRIES=1` |
| 多组素材交替使用，独立控制每类缓存的条目数 | `CACHE_ENTRIES=2`，可取 1 至 32，默认 1 |

未设 `DIT_OPT` 时仍可单独开关各项。显式设为 0 时忽略单项内核配置，缓存容量仍独立生效。除[上一版选项](DIT_OPT.md)外，`tuned` 设置了 `SM89_STATIC=1`、`SM89_WIDE_KV=tuned` 和 `FFN_EPILOGUE_TUNED=1`。可用 `SM89_STATIC=0` 或 `FFN_EPILOGUE_TUNED=0` 分别关闭，等效 worker 参数见[参数表](cli/cli_parameters.md)。

## 调优依据

- [SM89 CUDA 内核](../../../benchmark/faceswap/sm89/h3.cu)把 H3 的连续布局、56 个头和每头 128 维等信息固定在编译期。仍保留 64 位寻址和尾块掩码。编译日志中 256×32 内核的寄存器溢出写入和读取从 56/56 降至 32/32 字节，256×64 从 60/56 降至 20/20 字节。
- [Attention 分块](../../../python/sglang/multimodal_gen/runtime/faceswap/sm89_attention.py)在请求入口分别为普通层和末层选一次。K/V 至少 24,576 行且 Q 至少 20,480 行时选 256×64，其余选 128×32。90 帧时 K/V 有 33,739 行，普通层选前者，末层只读 15,852 行 Q，选后者。362 帧时两者均选 256×64。无需在去噪循环里在线试跑。
- [融合 FFN](../../../python/sglang/multimodal_gen/runtime/faceswap/swiglu_epilogue.py)沿用 32,768 行的启用门槛。按实际分片或未分片行数，在 32,000 至 131,072 行内把 Triton 的行分组从 16 改为 48，保持点积和累加顺序。以未合并 LoRA 的第 0 层权重和随机 BF16 输入测试，33,739、62,838、127,711 行各 10 对，成对耗时降幅中位数分别为 2.24%、2.43%、3.59%，各形状的输出与原融合 FFN 逐位相同。
- [多条条件缓存](../../../python/sglang/multimodal_gen/runtime/faceswap/condition_cache.py)在每个 worker 内按类维护最近使用的条目。复用头像描述、预处理媒体、文本条件及其精炼结果、参考图和引导视频的干净 VAE 潜变量。按提示词和实际头像内容恢复对应文本，头像描述还区分种子。多条文本快照合计限制为 1 GiB 主机内存，压缩媒体合计限制为 128 MiB。其余缓存另占内存。P1 可同时开启条件复用及预热。

显式启用 SM89 时脚本要求有独立库。设备不适配、缺少新符号或启动对比未通过时，运行时保留 FA2。检查 `metrics.json` 的 `denoise.invariants` 中的 `sm89_static`、`sm89_wide_kv`、`sm89_last_wide_kv`、`sm89_calls` 和 `sm89_fallbacks`。分块标记 0 表示 128×32，32 和 64 表示 256×32 和 256×64。FFN 调优次数见 `denoise.ffn_epilogue.tuned_calls`。多条文本占用见 `text_cache`。

## 单卡实测

2026-12-19，NVIDIA L40S，1024×576，`faceswap-l40s:service`，Torch 2.5.1+cu124，Triton 3.1.0，FlashAttention 2.7.0.post2。每次推理只使用一张卡。[数据记录](H3_DIT_TUNED.json)含同卡成对计时、显存、误差、服务请求和形状扫描中位数。

按[形状表](H3_SHAPE_BUDGET.csv)对 22 至 362 帧的 21 种长度分别测普通层和末层 Attention。使用种子 974 的随机 BF16 输入，每个配置在 22 至 158 帧测 6 次、更长测 4 次。与 `DIT_OPT=1` 相比，普通层和末层各有 20 种长度的中位数下降。22 帧分别慢约 1.1% 和 1.0%，仅处理短片时建议保留原配置。该扫描仅用于选择分块。

### 真实模型首步

每组在同一进程、同一物理卡，用种子 42、同一组第 0 步输入和已合并 LoRA 的权重。基准和候选各预热一次，再按 AB、BA 交替测量。CUDA Event 覆盖 50 层完整前向及权重等待。90 帧常驻 16 层，362 帧常驻 0 层。耗时减少按两组中位数计算。以下结果只反映首步前向，不含调度器更新、编码和解码。

| 输入与候选 | 对数 | 上一版 `DIT_OPT=1` | 候选 | 耗时减少 | 两侧峰值已分配显存 |
|---|---:|---:|---:|---:|---:|
| 90 帧，`tuned SM89_WIDE_KV=auto` | 4 | 14.168 秒 | 14.076 秒 | 0.65% | 28.52 GiB |
| 90 帧，`tuned` | 6 | 14.408 秒 | 13.639 秒 | 5.34% | 28.52 GiB |
| 362 帧，固定两类分块为 256×64 | 2 | 125.617 秒 | 123.319 秒 | 1.83% | 27.15 GiB |

362 帧固定为 `tuned` 对 127,711 行完整序列和 62,838 行末层查询选中的分块。两对分别节省 0.26% 和 3.40%。Attention 中位耗时从 97.383 秒降至 93.641 秒，候选两次 FFN 耗时为 20.231 秒和 16.159 秒，中位数高于基准的 16.757 秒。两次结果都保留。该长度的收益主要来自 Attention，FFN 波动较大。视频、音频目标预测相对 L2 分别为 0.00787 和 0.01228。只验证了首步，未跑 362 帧整片。

90 帧两种候选分别在 4/4 和 6/6 对中更快。`tuned` 的 Attention 中位数从 7.652 秒降至 7.193 秒，FFN 从 3.799 秒降至 3.525 秒。最后一对的基准权重等待约 695 毫秒，表中保留该对。去掉这一整对再算，降幅为 5.27%。`SM89_WIDE_KV=auto` 对照中，视频和音频的目标预测最大绝对差均为 0。自动选择 256×64 的 `tuned` 与上一版相比，两者相对 L2 分别为 0.00889 和 0.01242。

### 90 帧整片

以 [`DIT_OPT=1` 的 90 帧结果](DIT_OPT.md)为参照，输入为 `case2_090f`。各配置使用不同物理卡，每个配置只跑一次，整片耗时受运行环境影响，不能用来推算稳定加速比。

- `DIT_OPT=tuned` 的等效离线参数跑满 29 步，SM89 命中 1,450 次，回退 0 次，FFN 调优命中 1,421 次。扣除模型加载耗时 439.54 秒。普通层使用 256×64，末层使用 128×32。从第 1 步起音视频指纹有差异，7 个产物中两个输出视频的哈希不同。Y-PSNR 为 48.439 dB，Y-SSIM 为 0.991132，最低单帧 Y-SSIM 为 0.989943。通过[画质检查](../../../benchmark/faceswap/quality.py)和样例自带的 A0 检查。
- 原生服务以 `DIT_OPT=tuned SM89_WIDE_KV=auto CACHE_ENTRIES=2 TRACE=1` 启动，完整执行 29 步，SM89 调用 1,450 次，回退 0 次，FFN 调优命中 1,421 次。与上一版的 29 步音视频指纹及全部 7 个产物 SHA-256 相同。扣除加载后为 453.46 秒。此结果仅代表该样例和环境。

### A → B → A 条件缓存

两个独立原生 SGLang 实例都启用 `DIT_OPT=1 TRACE=1`，各自依次提交 `case1_022f`、`case2_056f`、`case1_022f`。两组素材使用不同头像和不同视频。每个请求都执行 29 次前向，扣除模型加载。

| 每类容量 | 首次 A 准备 | 再次 A 准备 | 首次 A 整片 | 再次 A 整片 | 再次 A 的条件缓存 |
|---|---:|---:|---:|---:|---|
| 1 | 16.75 秒 | 17.06 秒 | 123.61 秒 | 116.34 秒 | 未命中 |
| 2 | 16.33 秒 | 0.41 秒 | 113.82 秒 | 93.51 秒 | 7 项命中 |

容量 2 的实例再次请求 A 时，视频和头像预处理、头像描述、文本条件、参考图 VAE、引导视频解码和 VAE 全部命中。两条文本快照共 61,299,000 字节。两实例逐请求比较，以及各实例内部两次 A 比较，29 步音视频指纹和 7 个产物的 SHA-256 均相同。六个请求均通过 A0 画质门槛。两个实例的显卡不同，单次请求还包含算子预热影响，表中整片用时仅作观察。没有重复素材时可保留默认容量。

单卡回归报告共 311 项，依赖两张可见 GPU 的测试类按环境跳过。原生服务注册与 HTTP 测试另行通过。

## 复测

从 `sglang/` 执行。选择一张空闲的 L40S，按需运行各条命令。使用 `--kernel-baseline dit-opt` 固定上一版的 FFN 门槛、Attention 选择和末层裁剪。一次只测一个样例。

```bash
export GPU=0 FACESWAP_IMAGE=faceswap-l40s:service FACESWAP_CPU_THREADS=8
export OUT_ROOT=$(mktemp -d "$PWD/outputs/faceswap/dit-tuned-XXXXXXXX")
run=benchmark/faceswap/run.sh
p1=(--preload --optimize --exact-only --cache --adaln --cache-guide
    --pin-before-merge --stage-conditioner --reuse-conditions --parallel-prepare
    --gpu-guide --overlap-encoders --fused-vae-encoder --fused-vae-decoder
    --parallel-post --event-offload --resident-blocks 16 --reuse-invariants
    --fused-norm --target-only-last-block --operator-fusion)
old=(--sm89-attention --ffn-epilogue --ffn-epilogue-min-rows 32768 --target-output)
new=("${old[@]}" --sm89-static --ffn-epilogue-tuned)
pair=(tune --kernel-step --kernel-baseline dit-opt "${p1[@]}" "${new[@]}")
bash "$run" "${pair[@]}" --case case2_090f --samples 4 --sm89-wide-kv auto
bash "$run" "${pair[@]}" --case case2_090f --samples 6 --sm89-wide-kv tuned
bash "$run" "${pair[@]}" --case case2_362f --samples 2 --sm89-wide-kv 64

whole=(batch --case case2_090f --trace-latents --check-quality "${p1[@]}")
OUT_ROOT="$OUT_ROOT/old" bash "$run" "${whole[@]}" "${old[@]}" --sm89-wide-kv auto
OUT_ROOT="$OUT_ROOT/new" bash "$run" "${whole[@]}" "${new[@]}" --sm89-wide-kv tuned

bash "$run" bench-attention --sm89 --sm89-static --sm89-sweep \
    10248:4106 33739:15852 127711:62838 --samples 6 --seed 974 --output "$OUT_ROOT/scan.json"
FACESWAP_SM89_LIB="$PWD/outputs/faceswap/kernels/h3_sm89.so" bash "$run" test
bash "$run" test-native
```

首步结果保存在任务目录的 `ffn_step.json`。在服务镜像内用 `python3 benchmark/faceswap/quality.py <old任务目录> <new任务目录>` 比较成片。`compare_trace.py` 接受同样的路径，指纹有任何差异时返回非零退出码。要复测交替缓存，为每个容量启动一个全新实例，设好同一 `PORT` 和 `OUT_ROOT`，待服务就绪后依次执行以下请求。

```bash
for sample in case1_022f case2_056f case1_022f; do
    bash benchmark/faceswap/run.sh bench --case "$sample" --check-quality
done
```
