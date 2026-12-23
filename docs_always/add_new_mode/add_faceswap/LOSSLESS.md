# MiniMax-H3 换脸无损加速与下一步实验

2026-12-19 更新。单张 L40S 的后续实现与对照见 [P1 按形状调优](DIT_TUNED.md)和 [P1 扩展优化](DIT_EXTENDED.md)。后者包含 73、90、362 帧首步对照，以及可独立开关的启动缓存和请求复用。

2026-12-15 · NVIDIA L40S · 单机单请求 · `ref2av / transformer_ref` · [运行入口](README.md) · [单卡实测](OPTIMIZATIONS.md) · [多卡实测](PARALLEL.md)

**90 帧新头像、新视频，单卡先优化 DiT，多卡先验证 SP8 的通信。** 扣除模型加载后，原版整片用时 595.18 秒。单卡无缓存、融合编解码用时 **471.89 秒**，其中去噪 **437.85 秒，占 92.8%**。保留全部 29 次模型前向，4 卡序列并行（SP4）测得 **184.23 秒**，8 卡（SP8）测得 **159.92 秒**。若需要与原版成片逐字节一致，先用单卡 `exact` 和原生解码器做基线。

本文将允许数值差异的无损优化限定为**保留原有算法、权重和各层精度，允许并行、分块、融合改变浮点舍入，并用成片验收**。下文给出[当前实现](#当前实现)、[瓶颈与收益预算](#瓶颈与收益预算)、[下一步实验](#下一步实验)和[复现与验收](#复现与验收)。

## 如何判断无损

| 结论 | 需要的证据 | 适用场景 |
|---|---|---|
| 指定样例逐位一致 | 对应张量的形状、类型和原始字节相同。若说“成片同哈希”，还要单独比较 `result.mp4` 的 SHA-256 | 排查回归、验证调度和缓存。样例结论仅适用于该组输入和环境 |
| 原精度等价，允许舍入差异 | 计算依赖、输入、模型与采样规则相同。核对 29 次真实前向，成片通过全部画质、时序、音轨检查，并复核人脸细节 | 融合视频解码、改变 GEMM 分块、张量并行和序列并行 |
| 待验证 | 仅有理论估算、合成算子、单次前向或未完成画质回归 | 可以选择后续实验，不能据此宣称整片无损或提速 |

固定原版脚本 `../faceswap/infer_headswap.py` 的配方。LoRA 静态合并，强度 2.0、alpha 128。保留 BF16 主干、原有 FP32 敏感计算、视频 VAE 的原始混合精度、音视频独立时间网格（shift 12 和 3）、随机数顺序、全局注意力、画布、帧数及媒体参数。引导音频为静音，**目标音频仍参加联合去噪**。H3 以 24 fps 生成中间文件，后处理恢复源帧率。

只看调度器走了 29 步会误判。[fast](FAST.md) 用历史速度替代部分真实前向。INT8/FP8 注意力、FP8 投影、截断 K/V、局部窗口、跨步沿用深层特征、降分辨率也改变了计算或精度。即使某个样例通过画质门槛，这些方案也不计入本文的加速比。

## 整片基准

同一段 `case2_090f`，1024×576、25 fps、seed 42。时间单位为秒。各行均执行 29 次真实前向。**加速比 = 基准端到端耗时 ÷ 该行端到端耗时**。“对原版”以独立 CLI 为基准，最后一列以单卡无缓存融合版为基准。

| 配置 | 头像与视频 | H3 | 端到端 | 对原版 | 成片相对原版 | 对单卡融合版 |
|---|---|---:|---:|---:|---|---:|
| 独立 FaceSwap CLI | 新图、新视频 | 550.09 | 595.18 | 1.00× | 基准 | — |
| SGLang `--reference` | 新图、新视频 | 551.56 | 569.68 | 1.04× | 同哈希 | — |
| 单卡 `exact`，预热头像 | 热图、新视频 | 455.77 | 462.16 | 1.29× | 同哈希 | — |
| 单卡 `full`，预热头像 | 热图、新视频 | 457.88 | 464.48 | 1.28× | 同哈希 | — |
| 单卡 `full --no-cache`，逐层传输、原生解码 | 新图、新视频 | 482.09 | 498.65 | 1.19× | 同哈希 | — |
| 单卡 `full --no-cache`，GPU FFN、输入并行、VAE 编解码融合 | 新图、新视频 | 456.57 | **471.89** | **1.26×** | 通过，Y-SSIM 0.991442 | 1.00× |
| 双卡 TP2，无缓存、VAE 融合 | 新图、新视频 | 303.55 | 320.81 | 1.86× | 通过，0.991133 | 1.47× |
| 四卡 SP4，无缓存、VAE 融合 | 新图、新视频 | 169.75 | **184.23** | **3.23×** | 通过，0.991129 | 2.56× |
| 八卡 SP8，无缓存、VAE 融合 | 新图、新视频 | 141.12 | **159.92** | **3.72×** | 通过，0.991152 | 2.95× |

数据来自[历史整片 CSV](H3_BENCHMARKS.csv) 的 `cli/ref/exact/full/opt`、[VAE 记录](H3_VAE_RESULTS.json) 的 `full → both` 和[并行 CSV](H3_PARALLEL.csv) 的 `profile=full`。多卡表中使用原来的 Torch 交换路径。单卡无缓存和参考组开启了轨迹记录，多卡与预热头像组关闭了追踪。不同轮次存在卡间波动，整片多数为每配置每素材一次。不能把上述各行的差值直接归给一个开关。

- **计时边界。** 原版端到端为 `wall_time.json.total_s − infer.log 的 Load models`，即 749.922640 − 154.745948 ≈ 595.18 秒。SGLang 取 `metrics.json` 的 `total_excluding_load_s = total_s − load_models_s`。就绪前的模型加载与预热另计，请求时间也不含排队、HTTP 轮询、下载与验收。原版仍含进程启动。一次性调用应另报从启动到成片的墙钟时间。
- **同框架对照。** 若以 SGLang 原始采样循环 `--reference` 为基准，单卡无缓存融合版节省 97.79 秒，约 1.21×。若以独立原版为基准，节省 123.29 秒，约 1.26×。预热头像的 462.16 秒还含头像命中收益，不能由此判断原生解码比融合解码更快。
- **阶段边界。** `pipeline_s` 是 H3，含输入编码、去噪、解码和中间保存。单卡日志取 `Prepare DiT` 结束至 `Offload DiT` 开始作为去噪时间。`Run DiT` 还含解码与保存。并行任务可核对 `denoise.parallel.dit_s`，不能再把 `staging_s` 和 `forward_s` 加到它上面。
- **如何选用。** 同一头像处理不同视频时优先用 `exact` 的精确缓存。新图新视频要比较多种优化时，先固定 `full --no-cache`。若需低延迟，90 帧从 SP4 开始。SP8 比 SP4 再省 24.31 秒，按独占卡数乘请求时间估算，资源占用从 737 增至 1,279 GPU 秒。22 帧用四卡时 TP2×SP2 实测 83.78 秒，SP4 为 101.21 秒。两组分别走 direct 和原生 Pipeline，需同入口复测。

## 当前实现

### 从请求到成片

| 顺序 | 执行与依赖 | 对照位置 |
|---|---|---|
| 就绪前 | 加载固定权重、合并 LoRA、安装自检通过的算子。按缓存策略准备时间表、静音和可选的头像或模板 | [引擎](../../../python/sglang/multimodal_gen/runtime/faceswap/pipeline.py) 的 `_preload`，`launch-*/startup.json` |
| 准备 | 核对实际帧数和方向，裁剪缩放，构造 `input.mp4`、`guide.mp4`、补边头像和提示词 | [媒体准备](../../../python/sglang/multimodal_gen/runtime/faceswap/prepare.py)，`prepare_s` |
| 输入编码 | H3 的 Qwen 条件与引导音视频 VAE 可并行。两者完成后再编码参考图，按原顺序打包 | [模型执行器](../../../python/sglang/multimodal_gen/runtime/faceswap/runner.py)，`encoder_overlap` |
| 联合去噪 | 29 次前向，每次 50 个 DiT 块。每步根据当前预测更新目标音视频，条件行保持原值 | [采样](../../../python/sglang/multimodal_gen/runtime/faceswap/sampling.py)，`denoise` |
| 解码和发布 | 音视频解码，先完成 `headswap_24fps.mp4`，再按源帧率生成 `result.mp4`，核验帧数、尺寸并生成预览 | [媒体处理](../../../python/sglang/multimodal_gen/runtime/faceswap/media.py)，`save_media_s`、`post_s` |

两处 Qwen 的职责不同。准备阶段的 4B 模型根据头像生成描述。H3 内部的视觉语言模型把完整提示词与图像编码为条件。前一项命中看 `description_hit`，后一项看 `conditioner_hit`。下文用 N 表示文本、参考图、引导和目标音视频打包后的总行数，用 M 表示其中待生成的音视频行数。

按[参数解析与互斥检查](../../../python/sglang/multimodal_gen/runtime/faceswap/cli.py)，`serve` 默认预加载，`batch` 需显式加 `--preload`。默认采样档位为 `exact`，单卡 `full` 额外启用融合归一化和末层短查询。`--reference` 使用原始采样循环。档位名只说明执行路径，实际精度还取决于其他开关和输入。

### 权重加载与搬运

原版单卡已使用 BF16、FlashAttention 2（FA2）、静态合并 LoRA、按块卸载、文件映射的 Qwen 权重和 GPU 常驻 VAE。下面列出在这个基础上节省的工作。

| 方法 | 为什么能省时 | 代价与检查 |
|---|---|---|
| `--preload` | 常驻工作进程复用已加载模型，保留 DiT 前后投影，4B 描述器用完退回 CPU。避免每次重新导入、装载、合并 | 计入启动。90 帧单卡融合组的引擎预加载为 82.12 秒，单次请求中的 `load_models_s` 为 0 |
| [`--pin-before-merge`](../../../python/sglang/multimodal_gen/runtime/faceswap/loading.py) | 将原始 CPU 权重一次放入最终锁页缓冲，沿用原顺序原地合并 LoRA，算子直接持有该内存或转置视图 | 核对所有键已被接管。收益主要在加载阶段。看 `execution.pinned_load` 的字节数、`pin_s` 和 `merge_and_apply_s` |
| [`--stage-conditioner`](../../../python/sglang/multimodal_gen/runtime/faceswap/conditioner.py) | Qwen 层先从文件映射拷入两个轮转的主机锁页缓冲。DMA 读完才覆盖，主机拷贝与传 GPU 重叠 | 多用约 1.82 GiB 锁页内存。真实权重、合成 token 的编码中位数 9.69 → 7.47 秒，仅为分项 |
| [`--event-offload`](../../../python/sglang/multimodal_gen/runtime/faceswap/offload.py) | 两个设备槽轮转。加载流写完发就绪事件，计算流读完发可复用事件，下一层预取与当前层计算重叠 | 关注计算流真正等待的时间。不能把所有异步复制耗时都算成可消除的延迟 |
| `--resident-blocks` | 单卡开启优化和事件传输时，缓存模式默认上限 16 层。去噪前按空闲显存扣除 `5 GiB + N × 256 KiB` 余量，实际能放多少再决定 | 分配失败回退到逐层搬运。90 帧 `exact` 实际驻留 16 层，预计算 AdaLN 后每步仍搬 26.20 GB |
| [`--gpu-ffn` 或 `--gpu-adaln`](../../../python/sglang/multimodal_gen/runtime/faceswap/placement.py) | 无缓存时让一组原始权重留在 GPU，仍逐步计算。50 层每步从 64.56 GB 降至 41.44 或 38.54 GB | 二选一，需单卡 BF16 事件卸载。FFN 权重约 21.53 GiB。90 帧历史对照 498.65 与 499.19 秒，后者还开了 Qwen 双缓冲，尚无稳定整片收益 |

### 预计算和缓存的有效范围

复用前先确定输入中哪些量会改变。所有条目都隶属于固定权重和 LoRA 的工作进程。更换模型、适配器或配方时重建对应状态。具体缓存键和失效测试见[预计算与复用边界](PRECOMPUTE.md)。

| 生命周期 | 省掉的计算 | 如何避免误用 |
|---|---|---|
| 服务启动 | 分别编码 22 到 362 帧、间隔 17 帧的 21 条完整静音波形。预建采样时间表和 [AdaLN 时间调制表](../../../python/sglang/multimodal_gen/runtime/faceswap/adaln.py)，该配方有 58 组，约 1.82 GiB | 静音边缘填充依赖长度，不能从最长波形的 latent 截取。时间投影按原矩阵形状逐组算，若 LoRA 覆盖待缓存层或校验失败则回到在线计算 |
| 相邻请求的头像 | `--precompute-head` 可预热头像。复用补边图、描述、H3 Qwen 输出和参考图干净 latent | 头像描述看补边后的真实像素和 seed，H3 条件看完整提示词和参考像素。VAE 只复用调度加噪之前的结果并复制给请求 |
| 相邻请求的视频 | `--cache-guide` 保留最近一份准备文件和引导 VAE 结果。`--reuse-conditions` 可进一步在解码前命中引导文件 | 源文件核对版本、内容、请求帧数和画布参数。引导文件核对摘要、宽高和帧数，必要时退回解码后 RGB 比较。三次命中分别看 `video_prepare_hit`、`guide_decode_hit`、`guide_vae_hit` |
| 相同几何 | [条件表](../../../python/sglang/multimodal_gen/runtime/faceswap/conditions.py)可复用 DiT 与 VAE 的旋转位置表，各保留最多 4 项，上限 128 与 16 MiB | DiT 逐项比对位置 ID、设备、类型和旋转参数。相同行数可能对应不同高宽。VAE 按局部分块网格核对 |
| 同一请求的 29 步 | `--reuse-invariants` 将文本精炼、RoPE 和 FA2 序列边界提到循环外或首次使用时生成 | 90 帧 `exact` 中文本与 RoPE 各建 1 次、命中 28 次。50 × 29 次注意力的长度数组只建 1 次、命中 1,449 次 |
| 同一请求的输入和首层 | [`--reuse-conditions`](../../../python/sglang/multimodal_gen/runtime/faceswap/invariants.py) 复用条件前缀和第一层媒体 Q/K/V，分别限 256 MiB、1 GiB | 首步按模态对比完整与缩小 GEMM 的目标行，差异时保留该模态完整投影。首层还核对 AdaLN 后的媒体输入与旋转表。首步相同无法证明后续逐位一致 |

第一次联合注意力以后，条件行已经受到当步目标内容的影响。继续跨步复用深层 K/V 会改变模型。首层的文本与目标投影也要重算。早期 90 帧条件复用组的前缀和 Q/K/V 各命中 28 次，**该组早于首步保护**，不作为现版本的性能承诺。

`--no-cache` 关闭头像、视频、静音、AdaLN 预计算及请求内不变量复用，允许保留模型权重、传输缓冲和计算工作区。`--no-cache-guide` 仅关闭视频准备和引导缓存。只想复用固定头像时无需预热视频。固定模板才考虑加 `--precompute-frames` 和 `--precompute-video`。

### 输入、VAE 和后处理

下列选项默认关闭，适用于 BF16 的 `exact` 和 `full`，可与 `--no-cache` 同用。分项对照来自[输入及媒体 CSV](H3_LOSSLESS_STAGES.csv) 和 [VAE 分项与整片 JSON](H3_VAE_RESULTS.json)。

1. **准备并行。** `--parallel-prepare` 先确定画布，再让 CPU 缩放和两路视频写入与头像描述并行。写入共用只读 RGB 缓冲，等写入完成、源文件版本核验通过再发布清单。
2. **减少引导视频上传。** [`--gpu-guide`](../../../python/sglang/multimodal_gen/runtime/faceswap/guide.py) 上传锁页 uint8，在 GPU 转 FP32 并用设备上的 255 做除法。RGB 上传字节数减少 75%。启动时核对所有 256 种取值和步幅，不满足时保留原路径。
3. **重叠两路编码。** `--overlap-encoders` 在 H3 条件未命中时，用独立线程和 CUDA 流处理引导视频解码及 VAE。参考图 VAE 会修改 Qwen 正在使用的输入，且与引导 VAE 共用权重，必须等两路完成。显存不足时等待在途任务结束，清理部分条件并串行重试。检查 `encoder_overlap.enabled` 与 `fallback`。
4. **融合编码。** [`--exact-vae-encoder`](../../../python/sglang/multimodal_gen/runtime/faceswap/vae_encoder.py) 合并 24 层卷积前的空间反射和时间补零，以及 24 层 GroupNorm 两侧的布局与类型转换。`--fused-vae-encoder` 包含前者，并在 12 个残差块里把逐帧 FP32 GroupNorm 后的布局转换、FP16 转换、SiLU 和填充一起完成。仍用原卷积。22、90、362 帧的引导潜变量均逐位一致，90 帧单项 10.451 → 9.548 秒。
5. **融合解码。** [`--fused-vae-decoder`](../../../python/sglang/multimodal_gen/runtime/faceswap/vae_decoder.py) 在 36 层解码器中融合残差门控、RMSNorm、Q/K 归一化与旋转、SwiGLU，保留原投影、注意力、分块与拼接。沿用 FP32 残差与归一化、FP16 线性层。90 帧单项 5.695 → 4.742 秒，压缩前 RGB PSNR 85.28 dB。**成片有像素差异**。严格对齐时关闭该项。检查 `execution.fused_vae_decoder` 的 `calls` 和 `fallbacks` 在相邻请求间的增量。
6. **并行后处理。** `--parallel-post` 并行探测输入与 H3 中间视频，按源帧率完成原参数的 H.264 编码，再同时生成预览和核对成片。90 帧历史媒体回放中，准备和后处理合计 6.324 → 5.101 秒，362 帧为 22.505 → 15.608 秒。回放固定头像描述和中间视频，未执行扩散。

**怎样读编码耗时。** 同卡交替测量时，90 帧无缓存的 `--gpu-guide --overlap-encoders --exact-vae-encoder` 组合从 18.448 降到 12.364 秒，峰值从 10.74 增至 12.78 GiB。两侧都开启了 Qwen 双缓冲。头像已预热、视频新到时为 13.453 → 11.316 秒。两者都命中时为 0.686 → 0.668 秒。独立的 90 帧整片融合记录中，Qwen 用 5.95 秒，引导分支用 11.21 秒，并行墙钟为 11.21 秒。继续加速较短分支，可能完全看不到整片收益。

### 单卡去噪的四处改动

**1. 调度器只更新目标行。** [采样循环](../../../python/sglang/multimodal_gen/runtime/faceswap/sampling.py) 将文本与目标视频、条件视频、目标音频、条件音频分为四个时间槽。先在 CPU 按 FP32 去重，再按实际布局把映射展开到设备。两个模态分别复用工作区。[目标更新](../../../python/sglang/multimodal_gen/runtime/models/schedulers/minimax_h3.py) 保留原有的乘加顺序和 `1 − timestep` 往返舍入，避免每步重新拼接整段条件和目标。对 `exact` 与 `full` 都要求实际执行索引 0 到 28。

**2. 减少中间张量读写。** 单卡在预加载或 `full` 下默认启用优化，具体成功安装项看 `execution`。以下融合尽量保留原算子的舍入点。

| 开关 | 计算变化和保护 |
|---|---|
| [`--exact-qk-norm`、`--exact-rope`、`--exact-qk-rope`](../../../python/sglang/multimodal_gen/runtime/faceswap/qk_rope.py) | 56 个头，每头 128 维。在同一内核内对 Q 或 K 做原顺序 RMSNorm，前 96 维按两半做 FP32 旋转，余下 32 维只做归一化。禁用会改变舍入的乘加收缩。要求连续布局，联合自检失败时保留分离实现 |
| [`--exact-modulation`、`--exact-block-norm`](../../../python/sglang/multimodal_gen/runtime/faceswap/modulation.py) | 用每行时间索引直接查小表，省去六份逐 token 展开的调制张量。保留 BF16 的 epsilon、缩放、门控和残差舍入。`full` 在自检通过时进一步[融合归约](../../../python/sglang/multimodal_gen/runtime/faceswap/fused_norm.py) |
| [`--exact-swiglu`](../../../python/sglang/multimodal_gen/runtime/faceswap/swiglu.py) | 两次 BF16 投影保持不变。合并 SiLU 与乘法，先把门值的 SiLU 舍入为 BF16。缓存路径可查 128 KiB 的全值域表，无缓存时在线计算。安装时遍历 65,536 种 BF16 位型核对 |
| `--operator-fusion` | 单卡 `full` 在事件传输、调制、块归一化和不变量复用开启时，可将上层 FFN 残差推迟到下一层归一化一起计算。49 × 29 = 1,421 个跨层边界。历史单步中位数 15.2559 → 15.2594 秒，暂时保持可选 |

**3. 末层只计算有消费者的查询。** 单卡 `full` 在 CPU 证明目标音频和目标视频恰好是连续后缀，且安装了兼容算子后，才缩短最后一层查询。前 49 层仍全量。末层仍对全部行投影 Q/K/V，再切 Q。后续注意力输出投影、门控和 FFN 只计算目标行。单卡随后拼回前缀，保持末端 FP32 输出头的原矩阵形状。无法证明布局时全算。

以 90 帧为例，打包行数 `N=33,739`，目标行数 `M=15,852`。末层从 `N × N` 变为 `M × N`，每个目标查询仍读取全部 33,739 行 K/V。末层少 53.0% 的查询，折合 50 层注意力配对总数仅少 **1.06%**。检查 `denoise.invariants.last_block_hits=29` 和 `last_block_skipped_rows=17887`。后者是单次的行数。

**4. 按实际行数处理 FFN。** `--adaptive-ffn` 用于单卡 `--no-cache`，要求事件传输和精确 SwiGLU。它与固定 GPU FFN、GPU AdaLN、连续块打包、拆分预取及 `--bf16-gemm` 互斥。

| 行数 | 策略 | 适用边界 |
|---|---|---|
| `N ≤ 16,384` | 显存允许时在本次去噪临时放置 50 层 FFN，结束恢复原缓冲。预算不足则逐层传输 | 22 帧整片 117.61 秒，历史固定放置 117.65 秒。主要好处是在编码和后续大请求时腾出空间 |
| `16,384 < N < 98,304` | 保持双槽逐层传输 | 90 帧横屏落在这一区间。表中 471.89 秒的配置使用固定 `--gpu-ffn`，不能当作自适应模式实测 |
| `N ≥ 98,304` | 每次 FFN 再按其实际行数判断，沿行分片，每片至多 32,768 行。上投影、激活、下投影一起切，完整保留归约轴 | 362 帧横屏前 49 层分块，末层 62,838 行不分。首步分配峰值 28.05 → 23.85 GiB，整步 136.13 → 141.50 秒，另一次独立分块为 135.34 秒 |

362 帧同进程首步的目标视频、音频预测相对 L2 分别为 0.786% 和 1.193%。这组证据支持**降低显存峰值**，还需验证 29 步后的成片画质与稳定延迟。查看 [FFN 原始记录](H3_ADAPTIVE_FFN.json) 和 `denoise.adaptive_ffn` 的 `mode/staged_bytes/tiled_calls/fallback`。

### 多卡怎样保留完整注意力

一个模型进程管理多张卡，[并行主干](../../../python/sglang/multimodal_gen/runtime/faceswap/parallel.py)只切分 DiT。首卡保留输入、噪声、采样状态和 VAE。物理卡数为 `TP × SP`，支持 1、2、4、8。多卡路径直接使用自己的融合内核和显存预算，不能叠加单卡 `--gpu-ffn`、`--adaptive-ffn`、`--operator-fusion`、`--reuse-conditions` 等选项。

- **张量并行（TP）。** [权重分片](../../../python/sglang/multimodal_gen/runtime/faceswap/parallel_weights.py)在 LoRA 合并之后按头切 Q/K/V，分别切 SwiGLU 的 value 和 gate，再按输入维切注意力输出和 FFN 下投影。每层两次对部分结果求和，都在加残差前完成。矩阵变小并可能全部驻留，代价是跨卡归约与累加顺序变化。
- **序列并行（SP）。** 先把打包序列按连续行分片。90 帧 SP4 的四份分别为 8,434、8,435、8,435、8,435 行。[Ulysses 交换](../../../python/sglang/multimodal_gen/runtime/faceswap/parallel_exchange.py)将本地行的 Q/K/V 按头交换成全局序列，SP4 每卡负责 14 个头，SP8 每卡 7 个头。每个头执行完整非因果 FA2，再按行归还输出。独立流重叠下一组发送、当前组计算和上一组回传。
- **权重和末层。** 启动时首卡为其他模型保留更多显存，每次请求按局部行数、全局交换区与 FFN 分片重算驻留预算。缺失块用双槽预取。在线 AdaLN 按显存余量分配整层，各卡计算后交换小表。末层验证连续后缀后允许部分卡有零行目标，每个 SP 分片只用一个 TP 副本做 FP32 输出投影，首卡只回收窄的音视频结果。
- **可选分组 P2P。** [`--dit-sp-transport p2p`](../../../python/sglang/multimodal_gen/runtime/faceswap/parallel_p2p.py) 把一组头按目的卡一次打包，用 `cudaMemcpyPeerAsync` 发送，以整组事件保护源和目标的生命周期。仅支持纯 SP2/4/8，要求 CUDA 12 运行库和设备间双向 peer access。检查失败会报错，改用默认的 `torch`。已有 [fast 回放](SP_FAST.md)只执行 9 次真实前向，不能推算完整 29 次前向的整片收益。

## 瓶颈与收益预算

### 用打包行数解释长短片差别

单头像、全长静音引导、参考图与视频画布一致时，令 `F` 为有效帧数，`W/H` 为处理后的宽高，`T` 为日志 `MiniMax-H3 packed layout` 中含视觉 token 的文本行数。按[形状估算脚本](../../../benchmark/faceswap/shape_budget.py)计算。

```text
每个潜帧的空间行数 P = (W / 32) × (H / 32)
视频潜帧数         L = 5 × ((F − 5) / 17) + 2
目标音视频行数     M = L × P + 2 × round(F / 24 × 40)
总行数             N = T + P + 2 × M
每次前向每头的注意力配对数 = 49 × N² + M × N    （末层短查询命中时）
```

同宽高下，投影工作量近似随 N 线性增长，稠密注意力随 N 的平方增长。从 90 到 362 帧，普通层每头查询与键的配对数增加至约 14.3 倍。画布变化同样重要，90 帧从 1024×576 换成 1024×1024，固定文本行数 1,459，N 从 33,739 增到 58,379。上线用实际布局选策略。

下表是单卡 `full --no-cache`、逐层传输的**真实第 0 步剖析**，各取一次额外前向。22、90 帧的 FFN 列仅含两次投影，362 帧为整个 FFN（含激活）。末列为前向总时间扣掉前三个算子列，含归一化、旋转、部分激活、调制及等待。

| 帧数 | N / M | 前向秒 | FA2 秒（占比） | Q/K/V 和输出投影秒 | FFN 秒 | 其余秒 |
|---|---|---:|---:|---:|---:|---:|
| 22 | 10,248 / 4,106 | 3.401 | 0.611（18.0%） | 0.684 | 0.993 | 1.113 |
| 90 | 33,739 / 15,852 | 15.401 | 8.202（53.3%） | 2.688 | 3.760 | 0.752 |
| 362 | 127,711 / 62,838 | 136.133 | 106.415（78.2%） | 9.726 | 18.194 | 1.798 |

[前两行原始分项](H3_LOSSLESS_PROFILES.json) · [362 帧整层对照](H3_ADAPTIVE_FFN.json) · [CUDA Event 计时实现](../../../benchmark/faceswap/profile_step.py)

短片先分解等待。22 帧的 `other_and_waits` 是 0.976 秒，其中还有未单列的计算，不能全算作 PCIe 等待。90 帧 FA2 和两类投影合计占 95.1%。362 帧的 `wait_block` 只有 0.050 秒，即使全部消除，也只占首步的约 0.04%。

### 90 帧要再省多少时间

以单卡融合版为起点，保留 DiT 之外的 **34.04 秒**。若希望对 CLI 达到倍数 `S`，则 `目标总时长 = 595.1767 / S`，`DiT 需节省 = 471.8876 − 目标总时长`。下表是目标倒推，**没有测得这些加速比**。

| 对原版目标 | 总时长上限 | 还需节省 | DiT 需缩短 | 若只改 FA2，其耗时需缩短 |
|---|---:|---:|---:|---:|
| 1.30× | 457.83 秒 | 14.06 秒 | 3.2% | 6.0% |
| 1.40× | 425.13 秒 | 46.76 秒 | 10.7% | 20.1% |
| 1.50× | 396.78 秒 | 75.10 秒 | 17.2% | 32.2% |

最后一列假设 90 帧首步的 FA2 占比 53.25% 也适用于全部去噪。首步剖析与融合整片的权重放置和计时方式不同，此假设只用于排序。例如，FA2 和两类投影耗时若都缩短 10%，其余不变，估算为 `471.89 − 437.85 × (0.5325 + 0.4186) × 10% ≈ 430.24 秒`，对原版约 1.38×。真实收益要用关闭追踪的整片配对测试确认。

## 下一步实验

建议按实际业务选择第一项实验。下面的优先级以单请求延迟为目标。已有参数可以直接做对照，标注“需开发”的内容尚无可用开关。

| 场景 | 先做 | 再做 | 最重要的判据 |
|---|---|---|---|
| 单卡 22、39 帧 | 在相同输入上比较逐层传输、固定 FFN、临时 FFN | 分解权重等待，做有显存预算的部分驻留 | 首次搬运计入请求，单独看首单与稳态 |
| 单卡 90 帧 | 同卡重测融合版，分别剖析 FA2、注意力投影和 FFN | 完整 BF16 注意力内核、QKV 合并投影、FFN 写回融合 | 整步净收益，整片时间与画质 |
| 单卡 277 至 362 帧横屏 | 优先测完整注意力，先验证分块 FFN 的整片质量 | 调节分片和工作区，覆盖竖屏、方屏及不同文本长度 | 目标视频和音频误差、显存峰值、长片身份稳定性 |
| 多卡 90 帧及以上 | 在 SP8 上只切换 `torch/p2p`，做完整 29 步配对 | SP4 对照、分组选择、预计算 AdaLN 与驻留预算 | 同卡数端到端、GPU 秒和最慢卡等待 |

### 一、长片优先优化稠密注意力内核（需开发）

1. **锁定计算边界。** 在 [`invariants.py`](../../../python/sglang/multimodal_gen/runtime/faceswap/invariants.py) 的 FA2 调用点采集真实输入，按普通层 `Q=N, KV=N` 和末层 `Q=M, KV=N` 分组。测早、中、晚时间步及不同层。保留原缩放、非因果全局 softmax、每头 128 维和完整 BF16 K/V。每一行查询都必须遍历全部键。
2. **改变 GPU 内部分块。** 在 SM89 上分别扫描查询块、键值块、warp 数和预取级数。以实际可编译的共享内存与寄存器用量筛选。比较每次读取 K/V 服务的查询数、寄存器溢出、同步等待和总内核时间。优先改内核内部的数据复用，避免在 Python 层反复切查询、重读 K/V。
3. **若拆分 K/V，必须合并完整 softmax。** 各片保留 FP32 行最大值 `mᵢ`、指数和 `lᵢ` 和未归一化加权和 `uᵢ`，均以片内最大值为基准。取 `m = max(mᵢ)`、`wᵢ = exp(mᵢ − m)`，输出为 `Σ(wᵢ uᵢ) / Σ(wᵢ lᵢ)`。直接平均各片的注意力输出会改变模型。计入合并内核与临时显存，长序列并行度已足时先不拆 K/V。
4. **保留现有 FA2 作为回退。** [既有实测](H3_VAE_RESULTS.json)中，90 帧真实 Q/K/V 的 FA2 中位数为 142.36 ms，PyTorch Flash SDPA 150.59 ms，cuDNN 170.46 ms。362 帧合成输入改变布局的最好结果只省约 0.4%。若同卡交替测试无法持续缩短整个前向，停止该候选。

### 二、减少投影和激活的读写（需开发）

**Q/K/V 合并投影。** 每个普通块目前分别计算 `XWq、XWk、XWv`。在 LoRA 合并后按输出维一次打包成 `[5376, 3 × 7168]`，试验一个 BF16 GEMM 产生三组结果。先用真实权重离线比较，再改双槽和按头切分的权重视图。现有单卡事件卸载检查会拒绝 `use_fused_qkv`，需要为新布局做独立校验与回退。

- 不能只测 GEMM。合并矩阵切出的 Q/K/V 可能是跨步视图，现有 [Q/K 内核](../../../python/sglang/multimodal_gen/runtime/faceswap/qk_rope.py)要求连续内存。测量“投影 → 归一化与旋转 → FA2 输入就绪”的总时间。尝试直接读取带步幅的 Q/K，避免再对三个切片调用 `contiguous()`。多卡可尝试直接写入发送布局。
- 362 帧横屏的合并输出有 `127711 × 21504 = 2,746,297,344` 个元素，超过有符号 32 位寻址范围。新内核应使用 64 位偏移或先沿行分片。切片时保留完整归约维度，核对首尾行和非整块尾部。

**FFN 上投影与 SwiGLU 融合。** 现有内核已融合激活和乘法，仍会写出并读回 `[N, 28672]` 的 BF16 上投影。可在加载时把匹配的 value 和 gate 列按块配对，让 GEMM 在写回前直接完成 SiLU 和乘法，输出 `[N, 14336]`。先保留 BF16 舍入点，下投影保持原样。以 90 帧普通层计算，理论上可少一次写、一次读，合计 `2 × 33739 × 28672 × 2` 字节，约 3.60 GiB。这个数字描述中间张量的逻辑读写量，实际显存流量和耗时需测量。若寄存器压力或重排抵消收益，保留当前实现。

### 三、短片优化权重放置与等待（已有开关，部分驻留需开发）

先用 `full --no-cache` 在同卡依次对比无放置、`--gpu-ffn` 和 `--adaptive-ffn`。记录每次 `wait_block`、实际传输量、临时放置时间和峰值，分开统计编码、前向及解码。若等待集中在个别层，尝试仅让这些层的 FFN 驻留，按剩余显存为两个设备槽与激活留出空间。用连续的短片 → 长片 → 短片检查内存释放与回退。

允许精确复用时，先单独比较 `--adaln` 与 `--no-adaln`，两组都开 `--preload`，去掉 `--no-cache`，保持其他命中状态相同。这样能把时间调制预计算的价值与头像缓存的收益分开。对交替出现的多个固定头像，可进一步验证按字节限制的多条目缓存，沿用完整键和逐出检查，按真实命中率计算收益。

### 四、多卡先验证 P2P 的完整 29 步（已有开关）

[合成 BF16 注意力微基准](H3_LOSSLESS_PROFILES.json)测量一次 Q/K/V 交换、全局 FA2 和输出归还。每组按正反顺序交替取中位数。各组首次检查的输出相对单卡 FA2 最大绝对差为 0。此实验未执行投影、FFN、调度和解码。

| 切分 | 查询 / K/V 行数 | 每组头数，Torch → P2P | 每侧次数 | Torch ms | P2P ms | P2P 耗时变化 |
|---|---|---|---:|---:|---:|---:|
| SP2 普通层 | 33,739 / 33,739 | 2 → 2 | 6 | 75.66 | 75.92 | +0.3% |
| SP4 普通层 | 33,739 / 33,739 | 2 → 4 | 6 | 57.18 | 53.33 | −6.7% |
| SP4 末层 | 15,852 / 33,739 | 2 → 4 | 6 | 36.84 | 39.90 | +8.3% |
| SP8 普通层 | 33,739 / 33,739 | 4 → 4 | 4 | 40.69 | 33.47 | −17.7% |
| SP8 普通层 | 127,711 / 127,711 | 2 → 2 | 4 | 357.25 | 307.38 | −14.0% |

SP4 自动策略同时改变了传输实现和头分组。用[交换测试](../../../benchmark/faceswap/bench_sp_exchange.py)固定每组 2 或 4 头分别对照，再把普通层和末层分开选组。额外覆盖不等长分片、末层零目标的卡、长序列以及输出缓冲复用。任何传输数据差异都要先排查行顺序、设备事件和缓冲生命周期。

优先用相同卡号、相同布局的 SP8 `exact --no-cache` 比较两种传输，核对每步音视频指纹。**仅替换搬运方式时，先要求与同卡数 Torch 路径一致**。再用独立原版验收成片。记录每卡 `resident_blocks`、`streamed_block_bytes_per_forward`、`staging_s`、首次和后续 `forward_s` 及峰值。若换后端后首卡仍在等权重，再试按每卡实际余量重新分配 AdaLN 和预取。微基准的毫秒差不能直接乘以 1,450 当成整片节省。

### 哪些先不做

| 方案 | 已有证据与重启实验的条件 |
|---|---|
| 增加锁页打包或拆分预取 | `--contiguous-blocks` 会提高启动内存需求。合成 50 层中 `--gpu-adaln --split-prefetch` 相比 GPU FFN 在短序列只快 1.18%，长序列慢 0.23%。先确认传输等待确实显著 |
| 直接替换全部 GEMM 或整层 CUDA Graph | [单卡对照](OPTIMIZATIONS.md)中的 `--bf16-gemm` 个别形状更快，50 层未受益。90 帧单层 Graph 回放 293.26 ms，普通执行 290.52 ms。只在形状或执行结构发生变化后重测 |
| 只改后处理，追求长片大幅提速 | 单卡 90 帧融合请求的后处理约 1.64 秒。若业务关注吞吐，可让 CPU 并行处理相邻任务的媒体，隔离目录并限制帧缓冲。用每小时完成数、排队时间和 P95 评价，单请求延迟另外报告 |

## 复现与验收

### 先选择基线

从 `sglang/` 运行，沿用 [README 的环境准备](README.md#环境准备)。历史环境为 `faceswap-l40s:vsr-zy-v1`、Torch 2.5.1+cu124、Triton 3.1.0、FA2 2.7.0.post2。下面是同一 Bash 会话中的独立实验，按需选择。默认数据在同级 `../faceswap/datas/frame_lengths`，每个样例的 `output/` 应包含同配方独立原版的 7 项产物。没有原版时，用 `verify` 代替 `batch`，它会先运行独立 CLI。

```bash
run=benchmark/faceswap/run.sh
export GPU=0 FACESWAP_CPU_THREADS=8
mkdir -p outputs/faceswap
root=$(mktemp -d "$PWD/outputs/faceswap/lossless-review-XXXXXXXX")
export OUT_ROOT="$root"
bash "$run" check --case case1_022f --case case2_090f --case case2_362f
python3 benchmark/faceswap/shape_budget.py --canvas 1024 576 --frames 22 90 362

job=(--via-pipeline --preload --case case2_090f)
online=(--denoise-profile exact --no-cache --pin-before-merge --stage-conditioner
      --parallel-prepare --gpu-guide --overlap-encoders
      --fused-vae-encoder --fused-vae-decoder --parallel-post)
```

### 单卡严格对齐和允许舍入差异的对照

以下每次只跑一个 90 帧请求，便于从各自新目录定位轨迹。正式复测历史融合版时，先在同一进程跑一次 22 帧，再跑 90 帧，保持预热次序一致。

```bash
# A 用原始采样循环生成逐步对照，默认执行严格媒体检查
OUT_ROOT="$root/ref" bash "$run" batch "${job[@]}" --reference --trace-latents

# B 单卡精确缓存，预热本例头像，保留原生 VAE 解码
OUT_ROOT="$root/exact" bash "$run" batch "${job[@]}" --denoise-profile exact \
  --precompute-head case2_090f/input/2.png 1024 576 42 --trace-latents

# C 每次重算条件，融合 VAE 编解码，允许成片的浮点舍入差异
OUT_ROOT="$root/single" bash "$run" batch --fused-norm --target-only-last-block "${job[@]}" "${online[@]}" \
  --gpu-ffn --trace-latents --check-quality

# 每个目录只有一份轨迹。只要解码之前的计算逐位对齐，C 也应通过
python3 benchmark/faceswap/compare_trace.py "$root/ref"/*/latents.json "$root/exact"/*/latents.json
python3 benchmark/faceswap/compare_trace.py "$root/ref"/*/latents.json "$root/single"/*/latents.json
```

若要仅隔离解码器，将 C 的 `--fused-vae-decoder` 从 `online` 数组中去掉，其余保持不变，再写入新的输出目录。若要比较临时 FFN 放置，把 C 的 `--gpu-ffn` 换为 `--adaptive-ffn`。长片分块时轨迹可能不同，需进一步检查误差与成片。

### 多卡配对

先用 [`tune --parallel-step`](../../../benchmark/faceswap/parallel_step.py) 在同一真实第 0 步输入上筛选切分，再用 `batch` 比较 29 步整片。切换卡数时同时调整 `GPU` 和 `--dit-sp`。多卡使用上面的 `full` 数组，不添加单卡放置参数。

```bash
GPU=0,1,2,3 OUT_ROOT="$root/step" bash "$run" tune \
  --parallel-step 1x4 2x2 --no-cache --pin-before-merge \
  --case case1_022f --case case2_090f --samples 3

for transport in torch p2p
do
  GPU=0,1,2,3,4,5,6,7 OUT_ROOT="$root/$transport" bash "$run" batch \
    "${job[@]}" "${online[@]}" --dit-sp 8 --dit-sp-transport "$transport" \
    --check-quality --trace-latents
done
python3 benchmark/faceswap/compare_trace.py "$root/torch"/*/latents.json "$root/p2p"/*/latents.json
```

首步工具里的 `1x4` 表示 TP1×SP4。它不含调度更新、解码和保存。上面的 SP8 命令是待执行的验证方案。需要测常驻服务时，将 `batch` 换为 `serve --runtime sglang`，只传模型和优化选项，去掉 `job` 数组、`--trace-latents` 和 `--check-quality`。请求示例见[服务启动和验收](README.md#启动无损服务)。

### 需要检查哪些结果

| 层次 | 文件或工具 | 判据 |
|---|---|---|
| 路径命中 | `<id>/metrics.json` | 优化组 `denoise.model_evaluations = denoise.scheduler_steps = 29`，索引 0 至 28。看 `execution` 中的实际自检状态、各类 `*_hit` 与回退记录。多卡还看 `denoise.parallel.transport`、`target_only_calls`、`shard_rows` |
| 逐步一致性 | [`compare_trace.py`](../../../benchmark/faceswap/compare_trace.py) 与 `<id>/latents.json` | 比较每次更新后目标音视频的形状、类型和 SHA-256。报告步号从 1 开始。哈希只能定位首个差异，无法恢复误差大小 |
| 数值偏差 | [`parallel_step.py`](../../../benchmark/faceswap/parallel_step.py) 或 [`tune.py --ffn-step`](../../../benchmark/faceswap/tune.py) | 同一输入下分别统计音视频目标预测的最大绝对差、相对 L2 和有限性。若需逐步误差，在诊断运行中另存对应张量或在线计算 `‖候选 − 基准‖₂ / max(‖基准‖₂, ε)`。首步误差仅用于定位 |
| 严格媒体 | [`parity.py`](../../../benchmark/faceswap/parity.py) | 比较提示词、描述、补边图的文件哈希，以及输入、引导、中间、成片共 4 段视频的几何、颜色、帧数、时间戳、解码像素及音轨。要断言容器逐字节相同，另用 `sha256sum` 比较对应 MP4 |
| 允许舍入差异 | [`quality.py`](../../../benchmark/faceswap/quality.py) 与 `bench-*/<case>-<序号>.json` | 看 `strict_passed` 与 `quality_passed` 两个字段。输入仍严格一致，中间视频可有像素和音频采样差异，保留元数据和时序。最终音轨仍须一致。成片的八项指标须同时通过 |

当前工程门槛作用于原生 8 位 YUV420P 的成片。Y-PSNR 先跨帧平均 MSE 再换算，Y-SSIM 取帧均值。

| 全片亮度 | 最差单帧 | 平均绝对误差 | 空间局部与时间误差 |
|---|---|---|---|
| Y-PSNR ≥ 40 dB，Y-SSIM ≥ 0.99 | Y-PSNR ≥ 35 dB，Y-SSIM ≥ 0.98 | Y-MAE ≤ 1.0，UV-MAE ≤ 1.0 | 最差 64×64 区域 Y-RMSE ≤ 12.0，帧间残差 Y-MAE ≤ 1.5 |

**一个定位实例。** 90 帧单卡融合版与参考循环的 29 步音视频指纹全相同，最终 `strict_passed=false`、`quality_passed=true`。Y-PSNR 48.73 dB，Y-SSIM 0.991442，最差帧 SSIM 0.990317。此时先查解码与封装。若首步指纹已变，则先核对输入、条件、初始噪声、矩阵形状与并行归约。

**复核范围。** 本文整理时重新比较了已有产物。90 帧 `exact` 通过 7 项严格检查，`ref/opt/ffn_trace/exact/full` 的最终文件均与独立原版同哈希。两种编码方案搭配融合解码的 22、90 帧共 4 份轨迹通过全部 29 步对照。重新解码的单卡双融合 2 份和多卡 `full` 7 份成片均通过上述画质门槛，均有像素差异。本文沿用历史 GPU 计时，未重新跑模型或进行主观人脸评审。362 帧优化版的完整 29 次前向整片仍待验收。

### 下一轮如何决定是否保留优化

1. **分开验收和计时。** 诊断轮开追踪，性能轮关追踪。用同一组卡、镜像、输入、seed、预热和缓存命中状态。分别记录首单与稳态。预热后建议按 AB、BA 交替，至少 3 对起步，报告原始值、配对差值和中位数。若波动接近收益，增加轮数。大量服务样本再报告 P95。
2. **覆盖真实变化。** 先测 22、90、362 帧，再覆盖 39、56、260、277 帧及竖屏、方屏。包含换头像、换视频、同尺寸换内容和重复输入。默认基准脚本固定 seed 42，扩展种子时通过 API 指定 seed，并生成同 seed 的独立原版对照。
3. **检查人脸与时序。** 根据报告中的 `worst_ssim_frame`、`worst_patch_frame`、`worst_patch_xywh` 回看邻帧，另看快速转头、侧脸、遮挡、眨眼、口型和发际线。全帧均值可能掩盖小面积身份漂移或闪烁。工程阈值通过只说明这些样本符合指标。
4. **按形状保留或回退。** 只为通过质量验收且整片配对收益可重复的形状启用新路径。若只改善内存，则单独标记为降低峰值。发现非有限值、错帧、音轨不匹配、可见退化或收益不稳定，保留当前基线并记录触发条件。
