# 多模态加速方法与 MiniMax-H3 换脸选型

> 本文的性能数据来自旧版 `fast`（7 或 9 次前向），历史画质结论沿用当时的验收条件。当前 [fast](FAST.md) 对 21 档长度统一执行 15 次前向、14 次外推，平均 Y SSIM 须严格大于 0.99。复跑下文命令会使用新表。

**单卡保真先用 `exact`，预览先试 `fast`，长视频保留完整计算时优先测序列并行。** 先确认慢在启动、输入编码、联合去噪还是输出。相同的“视频模型”，看视频回答问题与生成每一帧的成本结构差别很大。

[按耗时定位](#按耗时定位) · [换脸代码与开关](#换脸代码与开关) · [多模态方法总表](#多模态方法总表) · [值得做的实验](#值得做的实验) · [运行与验收](#运行与验收)

范围为当前工作区的 `faceswap/` 和 `sglang/`。总表按机制归纳 **9 类、74 组方法**，同一原理的不同论文和实现合并讨论。通用路线需按模型核对支持情况，部分需要改造或训练。所有耗时均来自工作区历史记录，估算单列。涉及相邻仓库的链接按本地目录解析。

## 按耗时定位

### 两条推理入口

- [原版命令](../../../../faceswap/infer_headswap.py#L47)依次启动准备、推理、后处理三个子进程。默认使用 29 步、BF16 主干、部分 FP32、FlashAttention 2，DiT 与内部 Qwen 按块搬运，VAE 常驻。关闭特征缓存、编译和 CFG。`--config_json` 里的步数、权重放置和 LoRA 仍会被[命令行设置覆盖](../../../../faceswap/infer_headswap.py#L230)。
- [SGLang 专用 Pipeline](../../../python/sglang/multimodal_gen/runtime/pipelines/minimax_h3_faceswap_pipeline.py#L39)将准备、推理、后处理交给[同一引擎](../../../python/sglang/multimodal_gen/runtime/faceswap/pipeline.py#L101)。它沿用原版配方、固定 LoRA 和 29 次更新。一个模型进程串行管理请求与可变状态，可在单个请求内部使用多张 GPU。[启动脚本](../../../benchmark/faceswap/run.sh)默认使用镜像内的 LightX2V 和本地挂载的 SGLang 代码。修改旁边的 LightX2V 源码后，需核对容器实际导入版本。
- 准备阶段的 Qwen3-VL-4B 根据头像生成描述。H3 内置的另一个 Qwen 把完整提示与参考图编码为条件。引导视频和音频经过 VAE，和参考、文本、待生成的音视频一起进入 50 层双向联合注意力。末尾还有解码、保存、帧率处理和封装。[缓存依赖](PRECOMPUTE.md#动态输入的校验规则)分别佐证两处 Qwen 的输入。

### 先看整片，再看单步

原版[帧长扫描](../../../../faceswap/runs/frame_lengths/20261215T011118Z-hQOnoA/timings.csv)有 21 个独立单卡进程的任务，每种长度一次，同机并发。各行采样时间求和为 38,827.26 秒，占 H3 请求时间总和的 **94.95%**，占完整流程时间总和的 **84.12%**。长片在求和中占比更大。22 帧那次总计 384.86 秒，各模型加载合计 185.88 秒，采样 111.11 秒。362 帧那次总计 5,119.64 秒，采样 4,756.14 秒。采样含权重搬运。这组原版记录与下面的 SGLang 对照来自不同轮次。

以下为另一组 L40S、1024×576、单卡 `full --no-cache`、逐层传输的第 0 步前向。FA2 指 FlashAttention 2。最后一列用该次剖析做假设，其他工作耗时固定。

| 帧数 | 联合序列行数 N | 一次前向 | 其中 FA2 | FA2 占比 | 若 FA2 耗时减半，整步约加速 |
|---:|---:|---:|---:|---:|---:|
| 22 | 10,248 | 3.401 秒 | 0.611 秒 | 18.0% | 1.10× |
| 90 | 33,739 | 15.401 秒 | 8.202 秒 | 53.3% | 1.36× |
| 362 | 127,711 | 136.133 秒 | 106.415 秒 | 78.2% | 1.64× |

数据见 [22 和 90 帧剖析](H3_LOSSLESS_PROFILES.json)、[362 帧剖析](H3_ADAPTIVE_FFN.json)。估算式为 `1 / (1 − FA2 占比 × 0.5)`，仅限该次前向。90 帧的投影与 FFN 两组矩阵乘合计又占约 41.9%。362 帧的显式等待权重的时间只有约 50 毫秒，继续做预取的单步空间很小。

**为什么长片更贵？** 在一张同尺寸参考图、全长静音引导下，设帧数 `F = 17k + 5`，每个视频潜帧有 `P = (W/32) × (H/32)` 行，潜帧数为 `5k + 2`。目标音视频行数 `M = (5k + 2)P + 2 × round(F/24 × 40)`，联合行数 `N = 文本条件行数 + P + 2M`。两份 M 分别来自引导和目标，公式使用 H3 内部 24 fps 时钟。[估算脚本](../../../benchmark/faceswap/shape_budget.py#L30)接收实际处理后的宽高。源视频缩小后可能又被预处理放大，须检查最终画布。

- 固定模型下，投影与 FFN 工作量大致随 N 增长，普通层全注意力随 N² 增长。90 到 362 帧，N 增至约 3.79 倍，对应普通层每头的注意力配对增至约 **14.33 倍**。这是配对数之比，耗时另测。
- 362 帧时参考图、引导视频和目标视频共 123,840 行，占 N 的约 97%。只压缩提示词很难改变主要成本。对引导视频做降采样更能减少计算，也更容易丢失帧间运动约束。
- 末层只保留目标查询时，每次前向每头配对为 `49N² + MN`。90 帧的末层省 53% 查询，折算到 50 层总配对只少 1.06%。这解释了局部裁剪的上限。

### 同一 90 帧样本怎么选

单卡 L40S，画布 1024×576，seed 42。下表按整片总时间扣除该次模型加载，保留准备、条件编码、去噪、保存及后处理。原版 CLI 实际总时长 749.92 秒，扣加载后 595.18 秒。服务行排除就绪前预加载及头像预热，也不含客户端排队、轮询与下载。除标出的无缓存行，列出的加速服务用预热头像和新视频。倍数均相对同表 CLI。

| 方案 | DiT 前向 | 扣加载后整片 | 相对 CLI | 该样本质量 |
|---|---:|---:|---:|---|
| 原版 CLI | 29 | 595.18 秒 | 1.00× | 基线 |
| `full --no-cache`，锁页合并、逐层传输、开追踪 | 29 | 498.65 秒 | 1.19× | 最终 MP4 同哈希 |
| `full --no-cache`，另有 GPU FFN、并行输入和融合 VAE 编解码等 | 29 | 471.89 秒 | 1.26× | 去噪轨迹相同，成片有差异，画质通过 |
| `exact` | 29 | 462.16 秒 | 1.29× | 最终 MP4 同哈希 |
| `full` | 29 | 464.48 秒 | 1.28× | 最终 MP4 同哈希 |
| `full`，跨层融合，INT8 Q/K、FP8 V、BF16 投影 | 29 | 356.64 秒 | 1.67× | Y SSIM 0.990900，通过 |
| `fast`，BF16 速度预测与校正 | 9 | 196.70 秒 | 3.03× | Y SSIM 0.990585，通过 |
| `full`，融合、量化注意力和全部 FP8 投影 | 29 | 286.01 秒 | 2.08× | Y SSIM 0.986548，**未通过** |

[单卡 CSV](H3_BENCHMARKS.csv#L23) · [VAE 整片数据](H3_VAE_RESULTS.json) · [计时说明](OPTIMIZATIONS.md#90-帧的主要结论)。这些是组合观测，包含输入命中、追踪、保存和环境差异，不宜把倍数全部归给一个算子。对预热服务用户，`exact → fast` 对应约 **2.35×**。一次性任务要另算启动成本，可按 `平均每条成本 = 启动与预热耗时 / 请求数 + 平均在线耗时` 比较。

### 多卡付出多少算力

| 90 帧，默认 torch 传输 | 同模式单卡 | 4 卡 SP | 8 卡 SP | 4 / 8 卡估算 GPU 秒 |
|---|---:|---:|---:|---:|
| `full --no-cache`，含融合 VAE 等，未预热头像 | 471.89 秒 | 184.23 秒 | 159.92 秒 | 737 / 1,279 |
| `fast`，预热头像 | 196.70 秒 | 74.85 秒 | 76.84 秒 | 299 / 615 |

按 [整片并行记录](H3_PARALLEL.csv#L10) 的 `e2e_s` 与 `single_e2e_s` 比较，同模式 4 卡分别约 2.56×、2.63×。GPU 秒用卡数乘以每次耗时估算独占成本。各配置单次测量，单卡与多卡有追踪或保存开销差异。所有多卡样本均有逐位差异。90 帧 `fast` 4 卡和 8 卡只差约 2 秒，不能推断稳态吞吐排名。[完整对照](PARALLEL.md#比较口径)

**只看预热后去噪**，同样的 9 次 `fast` 前向，SP8 从 torch 换为分组 P2P，90 帧 31.56 → 27.41 秒，362 帧 199.54 → 189.08 秒。SP2 和 SP4 没有稳定改善。每对传输的最终音视频目标 latent 相同，比较对象为同卡数下的另一种传输。此项排除了媒体、VAE 等开销，不能与整片时间直接相除。[传输对照](H3_SP_FAST.json) · [实验条件](SP_FAST.md#如何读结果)

## 换脸代码与开关

这里的“默认”限定为 `benchmark/faceswap/run.sh serve --runtime sglang`，单卡，未传 `--reference`。[serve 默认预加载](../../../python/sglang/multimodal_gen/runtime/faceswap/cli.py#L631)，批处理显式加 `--preload` 才有相同前提。按[配置校验](../../../python/sglang/multimodal_gen/runtime/faceswap/cli.py#L312)区分请求配置与内核实际命中，安装结果以 `startup.json`、`metrics.json` 为准。

| 阶段 | 状态和方法 | 实际节省与限制 | 实现 |
|---|---|---|---|
| 冷启动 | 默认预加载、合并固定 LoRA。可选 `--pin-before-merge`、`--stage-conditioner` | 避免逐请求加载和反复合并。先锁页再合并减少主机复制，Qwen 双缓冲用额外锁页内存换传输效率 | [加载](../../../python/sglang/multimodal_gen/runtime/faceswap/loading.py)、[条件编码器](../../../python/sglang/multimodal_gen/runtime/faceswap/conditioner.py) |
| 固定计划 | 默认缓存静音引导、采样系数、AdaLN 投影结果 | 21 种合法长度各编码一次静音，不能直接截取最长张量。时间网格、权重变化需重建表 | [runner](../../../python/sglang/multimodal_gen/runtime/faceswap/runner.py#L25)、[AdaLN](../../../python/sglang/multimodal_gen/runtime/faceswap/adaln.py) |
| 重复头像和视频 | 默认复用相同输入。可选 `--precompute-head`、`--precompute-frames`、`--precompute-video` | 分别核对像素、seed、完整提示、尺寸、视频内容及帧数。换视频仍可能命中头像。只保留最近一项的缓存不适合轮换很多模板 | [引擎](../../../python/sglang/multimodal_gen/runtime/faceswap/pipeline.py#L235)、[条件](../../../python/sglang/multimodal_gen/runtime/faceswap/conditions.py)、[引导](../../../python/sglang/multimodal_gen/runtime/faceswap/guide.py) |
| 媒体和编码 | 可选 `--parallel-prepare`、`--gpu-guide`、`--overlap-encoders`、`--parallel-post` | 并行准备与收尾。重叠 H3 Qwen 和引导 VAE，换取峰值显存上升。90 帧无缓存输入编码组合 18.45 → 12.36 秒 | [分项 CSV](H3_LOSSLESS_STAGES.csv#L6)、[执行器](../../../python/sglang/multimodal_gen/runtime/faceswap/runner.py) |
| VAE | 可选 `--exact-vae-encoder`、`--fused-vae-encoder`、`--fused-vae-decoder` | 减少布局变换、填充和激活等中间读写。融合编码在已测样本逐位一致，融合解码允许舍入差异 | [编码](../../../python/sglang/multimodal_gen/runtime/faceswap/vae_encoder.py)、[解码](../../../python/sglang/multimodal_gen/runtime/faceswap/vae_decoder.py) |
| 权重传输 | 单卡默认事件双缓冲和动态层驻留。可选 `--contiguous-blocks`、`--split-prefetch` | 算当前块时传下一块。默认驻留上限 16 层，实际按序列长度和显存下调，可为 0。连续打包另占主机内存 | [offload](../../../python/sglang/multimodal_gen/runtime/faceswap/offload.py#L164)、[连续打包](../../../python/sglang/multimodal_gen/runtime/faceswap/contiguous.py) |
| 无缓存放置 | 可选 `--gpu-ffn`、`--gpu-adaln`、`--adaptive-ffn` | 固定驻留 FFN 或 AdaLN 权重，后者仍在线计算。自适应策略在短序列尝试临时驻留、中等序列逐层搬运、长序列按行切 FFN | [放置](../../../python/sglang/multimodal_gen/runtime/faceswap/placement.py)、[长序列数据](H3_ADAPTIVE_FFN.json) |
| 单次请求内复用 | 默认 `--reuse-invariants`，可选 `--reuse-conditions` | 复用文本精炼、位置旋转表、FA2 长度数组。扩展项校验输入后仅复用条件前缀及首层部分 Q/K/V，失配时回退 | [invariants](../../../python/sglang/multimodal_gen/runtime/faceswap/invariants.py#L245)、[复用边界](PRECOMPUTE.md#为什么不能复用更多层) |
| 点算子融合 | 单卡默认尝试 Q/K 归一化与 RoPE、AdaLN 调制、SwiGLU 融合。可加 `--fused-norm` 或 `--operator-fusion` | 降低显存读写和内核启动次数，保护原舍入边界。跨层融合需独立测试，已有整步收益不稳定 | [旋转](../../../python/sglang/multimodal_gen/runtime/faceswap/qk_rope.py)、[调制](../../../python/sglang/multimodal_gen/runtime/faceswap/modulation.py)、[激活](../../../python/sglang/multimodal_gen/runtime/faceswap/swiglu.py) |
| 计算裁剪 | 单卡 `--target-only-last-block` 可进一步裁剪末层 | 目标必须是连续后缀。最后一层做完 Q/K/V 投影后裁 Q，保留全部 K/V，缩小后续输出投影、FFN。前 49 层完整 | [布局检测](../../../python/sglang/multimodal_gen/runtime/faceswap/invariants.py#L43)、[末层测试](../../../benchmark/faceswap/test_last_block.py) |
| 减少前向 | 可选 `--denoise-profile fast` | 沿用 29 次状态更新。全部 21 档长度均执行 15 次模型前向，跳过 14 次。中间步按音频、视频独立历史外推，到下一真实前向后校正，改变输出 | [采样实现](../../../python/sglang/multimodal_gen/runtime/faceswap/sampling.py#L76)、[公式和选步](FAST.md) |
| 低精度 | 单卡可选 `--sage-attention mixed/fp32/fp8` 或 `--fp8-projections ffn/all` | 前者用 INT8 Q/K，`fp8` 指 V 的类型，短查询回退 FA2。后者改线性投影，已有 90 帧组合均未通过画质门槛 | [注意力](../../../python/sglang/multimodal_gen/runtime/faceswap/invariants.py#L77)、[投影](../../../python/sglang/multimodal_gen/runtime/faceswap/fp8.py)、[质量实测](OPTIMIZATIONS.md#有损优化) |
| 单请求并行 | 默认 TP1、SP1。可选 `--dit-tp`、`--dit-sp`、`--dit-sp-algorithm`、`--dit-sp-transport` | TP 切分头和投影权重，SP 切分序列并保留全局注意力。仅 DiT 多卡，首卡管理调度与媒体。多卡可能有舍入差异 | [前向](../../../python/sglang/multimodal_gen/runtime/faceswap/parallel.py)、[交换](../../../python/sglang/multimodal_gen/runtime/faceswap/parallel_exchange.py)、[P2P](../../../python/sglang/multimodal_gen/runtime/faceswap/parallel_p2p.py#L27) |

### 容易选错的组合

1. `exact` 支持缓存。`--no-cache` 关掉条件复用、AdaLN 预计算和单卡层驻留等，仍可预加载模型。`--reference` 是原始采样对照，`--no-optimize` 的作用又不同。
2. `fast`、`faster` 与 `--no-cache`、`--reference`、`--no-optimize` 不兼容，支持 TP/SP。量化和算子融合取决于独立的单卡启动参数。原版 `--steps 15` 会改变时间网格，无法复现 29 次更新的 `fast`。
3. `--sage-attention` 要求单卡和不变量复用。`--fp8-projections` 要求单卡、事件传输与非连续块存储。不能把“注意力里 V 用 FP8”读成“全模型 FP8”。
4. `--adaptive-ffn` 用于单卡 `--no-cache` 且要求精确 SwiGLU 和事件传输。长序列首步分配峰值曾从 28.05 降至 23.85 GiB，同次对照却从 136.13 增至 141.50 秒。其优先目标是容纳更长输入，仍需整片质量验证。
5. TP × SP 只能取 1、2、4、8。P2P 限纯 SP2/4/8，并要求每对 GPU 可以互访。多卡有自己的权重管理和通信实现，不能附加单卡驻留、Sage、FP8 或 `--operator-fusion`。外层调度器看到一张卡不代表 DiT 只用一张卡，见[原生接入](../../../python/sglang/multimodal_gen/runtime/faceswap/native.py)。
6. H3 已做引导蒸馏，[模型代码](../../../../faceswap/lightx2v/models/networks/minimax_h3/model.py#L82)拒绝 CFG 和 CFG 并行。静音仅指引导音频，目标音频依然参加双向去噪。第一层联合注意力之后，条件行也已混入变化的目标信息，深层 K/V 跨步照搬会改变结果。

### 同仓库中可以借鉴的实现

| 实现 | 可借鉴之处 | 接入工作 |
|---|---|---|
| [原版批处理](../../../../faceswap/headswap/batch_headswap_infer.py#L73) | 多条 manifest 顺序复用同一个 runner，准备阶段也能复用[描述器](../../../../faceswap/headswap/batch_headswap_prepare.py#L258) | 可先消除反复启动。已有成片会跳过，A/B 实验应使用独立输出目录 |
| [LightX2V H3 DPCache](../../../../faceswap/lightx2v/models/networks/minimax_h3/infer/feature_caching/dpcache/transformer_infer.py#L24) | 校准代价矩阵，按预算选实算步，对遗漏的特征做预测 | [模型分支](../../../../faceswap/lightx2v/models/networks/minimax_h3/model.py#L599)可选，原版默认 NoCaching。先生成匹配的 `dpcache_cost_path`，核对 LoRA、时序和数据。SGLang 现有[不变量路径](../../../python/sglang/multimodal_gen/runtime/faceswap/invariants.py#L14)要求 NoCaching |
| [LightX2V H3 权重与注意力](../../../../faceswap/lightx2v/models/networks/minimax_h3/model.py#L88) | 有量化权重、Sol-Attn、Ulysses 和 TP 路径 | [原版合并 LoRA](../../../../faceswap/lightx2v/models/runners/minimax_h3/minimax_h3_runner.py#L84)要求非量化原权重。混合序列的 Sol-Attn 限 `reorder=none`。原版[静态驻留](../../../../faceswap/lightx2v/models/networks/minimax_h3/infer/offload/transformer_infer.py#L13)限 fl2av，与 SGLang 的 ref2av 驻留不同 |
| [SGLang 原生 VSA-H3](../../../python/sglang/multimodal_gen/runtime/layers/attention/backends/video_sparse_attn_h3.py#L6) | 保留非视频查询的稠密计算，按三维视频块选 top-k，区分参考与目标。蒸馏模型 FastH3 另有已训练门控 | 要重新映射换脸引导和目标的实际行布局，适配短查询和回退。参考[区域测试](../../../python/sglang/multimodal_gen/test/unit/test_vsa_h3_ref2va_regions.py)。VDN-H3 的[混合窗口](../../../python/sglang/multimodal_gen/runtime/models/dits/minimax_h3_vdn_attention.py#L608)需要匹配权重 |
| [通用扩散缓存](../../../python/sglang/multimodal_gen/runtime/cache/)、[通用去噪](../../../python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py#L624) | TeaCache、Spectrum、Cache-DiT、分步精度和编译等 | FaceSwap 走独立三阶段与 `sampling.py`。接入时应单独核对时间网格、音视频更新、offload、缓存清理和每步误差 |

## 多模态方法总表

按任务可直接查下面几节。

- **看图问答与视频理解**，先查第 1–3 节的输入预算、视觉压缩和自回归推理。
- **图像与音视频生成**，先查第 4 节的采样、跨步复用、注意力和蒸馏，再查第 6–8 节的精度、内核与并行。
- **语音、检索、OCR、3D 和动作**，先查第 5 节的任务专用方法。训练与微调见第 9 节。

阅读时先选目标。TTFT 是到首个输出 token 的延迟，TPOT 是后续平均每个 token 的生成时间，NFE 是实际模型求值次数。交互式问答看 TTFT 和 TPOT，视频生成看整片延迟、单片 GPU 秒和合格成片数，流式语音看首包延迟和实时率，训练看达到目标质量所需时间与 GPU 小时。

### 1. 输入、解码与数据流

| 方法族 | 典型实现和节省点 | 适用条件、风险或代码线索 |
|---|---|---|
| 控制输入规模 | 动态分辨率、宽高比分桶、像素预算、图像金字塔、缩略图定位后局部高清重看、ROI 裁剪 | 视觉塔前就减少计算。OCR 小字和换脸细节容易丢失。[Qwen-VL 媒体处理](../../../python/sglang/srt/multimodal/qwen_vl_media_processing.py#L105) |
| 视频时间采样 | 限 FPS 与帧数、均匀或关键帧采样、镜头切分、运动或问题驱动的粗到细选帧、重复帧消除 | 主要用于理解。生成整片时要另做补帧、时间戳与运动一致性验证 |
| 减少媒体往返 | 硬件解码与编码、批量 resize、融合颜色转换和归一化、GPU 帧直送张量、零拷贝、流式封装 | 解码慢或重复中间文件多时有效。确认色彩空间、范围、方向、时间戳和逐帧一致性。[换脸媒体处理](../../../python/sglang/multimodal_gen/runtime/faceswap/media.py) |
| 并行供数 | 分片读取、内存映射、本地缓存、线程池、预取、锁页内存、异步复制、双缓冲、有界队列 | 保持 GPU 有数据可用，避免主机内存耗尽。[SRT 多模态参数](../../../python/sglang/srt/arg_groups/fields/mm.py) |
| 去填充与打包 | 按像素、patch、音频秒数、帧数和真实 token 预算组批，变长注意力、独立样本掩码、复用临时区 | 减少无效 padding。必须隔离样本的位置编码、注意力边界和 RNG 状态 |
| 精确复用 | 缓存解码帧、归一化结果、视觉或音频嵌入、文本条件、VAE latent、固定模板 | 分阶段建立键，包含实际内容、预处理参数及模型版本。随机增强和采样种子影响可复用性。[多模态嵌入缓存](../../../python/sglang/srt/mem_cache/multimodal_cache.py#L125) |

### 2. 视觉塔、跨模态连接与长视频理解

| 方法族 | 典型实现和节省点 | 限制 |
|---|---|---|
| 在编码器内部降采样 | 大 patch、tubelet、卷积降采样、分层 ViT、局部窗口、分层合并，相邻空间特征合并后再送入 LLM | 修改 patch 或降采样率通常需要匹配权重。合并发生得越晚，前面节省的计算越少。[Qwen3-VL](../../../python/sglang/srt/models/qwen3_vl.py#L289) |
| Token 剪枝 | 按注意力、相似度、熵、显著性、问题相关性或多样性保留 top-k，按层动态分配预算，如 [FastV](https://arxiv.org/abs/2403.06764) | 需真正缩短张量或调用稀疏内核。只把分数置零通常仍做完整计算。测 OCR、计数和小物体 |
| Token 合并 | [ToMe](https://arxiv.org/abs/2210.09461)、聚类、空间池化、重复 token 加权汇聚 | 保留摘要但会丢失空间定位。生成任务还需把结果映射回原位置 |
| 跨帧压缩 | [EVS](https://arxiv.org/abs/2510.14624)、关键帧加差量、跨帧特征匹配、长视频分段记忆与检索 | 仓库 [EVS](../../../python/sglang/srt/multimodal/evs/README.md) 在完整视觉嵌入之后剪枝，可减少后续 LLM 计算。模型须兼容占位符与位置编码 |
| 学习式重采样 | 固定或动态查询、[BLIP-2 Q-Former](https://arxiv.org/abs/2301.12597)、Perceiver Resampler、轻量 projector，将长输入映射为短序列 | 需训练或匹配现有连接器。压缩可降低后续 LLM 的 prefill 成本和 KV 占用 |
| 改变融合方式 | 双塔离线编码、晚融合、仅部分层交叉注意力、独立模态编码后用少量全局 token 交互 | 适合检索和多次问答。改变 H3 的双向联合注意力会改变模型语义 |
| 并行视觉编码 | 多图分片、按真实 patch 数负载均衡、ViT CUDA Graph、同长度片段合批 | 提高多图和多请求吞吐。检查视觉塔与语言模型间搬运、尾部小批和图重建成本。[Qwen3-VL 视觉路径](../../../python/sglang/srt/models/qwen3_vl.py#L898) |

更完整的跨图像、视频、音频压缩分类见[多模态长上下文综述](https://arxiv.org/abs/2507.20198)。

### 3. 视觉语言模型的预填充与自回归解码

| 方法族 | 主要收益 | 代码和边界 |
|---|---|---|
| 视觉特征缓存 | 同图多问直接复用视觉编码，GPU LRU 加可选锁页主机层 | [嵌入缓存](../../../python/sglang/srt/mem_cache/multimodal_cache.py#L76)。视觉特征命中后，语言模型仍可能要重新 prefill |
| 前缀共享与分层缓存 | 复用系统提示、重复多轮上下文和完全相同的多模态前缀。RadixAttention、HiCache、KV 分层存储 | [SGLang](https://arxiv.org/abs/2312.07104)、[本地 Radix 实现](../../../python/sglang/srt/mem_cache/radix_cache.py)。媒体内容变化要进入缓存键，仅占位符相同不能共享 |
| 分页 KV 与内存池 | [PagedAttention](https://arxiv.org/abs/2309.06180)、块分配、引用共享、写时复制，减少碎片、提高可并发量 | [内存实现](../../../python/sglang/srt/mem_cache/)。主要改善容量与吞吐，单请求不一定更快 |
| KV 降精度与淘汰 | FP8/INT8/低比特 KV、分组尺度、热点保留、滑窗、重计算、重要 token 选择或按需取回 | [KIVI](https://arxiv.org/abs/2402.02750)。有损量化或丢弃远程上下文可能影响图文定位与长视频问答 |
| 压缩 KV 结构 | MQA、[GQA](https://arxiv.org/abs/2305.13245)、[MLA](https://arxiv.org/abs/2405.04434) 共享 K/V 头或缓存压缩潜向量 | 主要缓解 decode 的显存带宽和容量瓶颈。依赖模型结构和内核 |
| 高效预填充 | 变长 FlashAttention、分块 prefill、长短请求混排、前缀感知路由、上下文并行 | [调度参数](../../../python/sglang/srt/arg_groups/fields/schedule.py)。分块能控制峰值、改善其他请求的尾延迟，也可能拉长当前请求 TTFT |
| 投机与多 token 预测 | 小模型、n-gram、EAGLE 或 MTP 提案后由目标模型并行验证 | [原理](https://arxiv.org/abs/2211.17192)、[投机实现](../../../python/sglang/srt/speculative/)。严格接受规则可保留目标采样分布。收益取决于接受长度和验证成本，只对逐 token 解码部分有效 |
| 减少生成工作 | 精简输出格式、合理停止条件、限制冗余输出和 beam 数、动态路由到小模型或早退 | 改变输出预算或模型能力，需考察任务正确率。换脸中的 4B 描述若已缓存，继续优化该段几乎无收益 |
| 混合负载服务 | 连续批处理、迭代调度、编码器/预填充/解码分离、异步通信和多级缓存 | [编码服务](../../../python/sglang/srt/disaggregation/encoder/server.py)、[分离参数](../../../python/sglang/srt/arg_groups/fields/disagg.py)。跨设备传 embedding 或 KV 的成本要计入 |

这里有三种复用单位。对同一个视频问新问题时，可复用**媒体嵌入**。语言模型中只有内容、顺序和位置都一致的因果前缀能复用**前缀 KV**。H3 生成视频时能精确复用的是**不随去噪步改变的条件计算**，应逐个张量证明。

### 4. 扩散、流匹配与图像视频生成

| 方法族 | 机制和代表方法 | 与当前换脸的关系 |
|---|---|---|
| 潜空间建模 | [Latent Diffusion](https://arxiv.org/abs/2112.10752)、高压缩时空 VAE、latent patch 化、分层编码 | H3 已在潜空间工作。换压缩倍率通常需重新训练或适配 DiT，验收小脸、文字和运动 |
| 优化采样器 | DDIM、Euler、Heun、多步法、[DPM-Solver](https://arxiv.org/abs/2206.00927)、时间网格搜索、误差自适应步长 | 应比较真实 NFE。高阶求解器可能每步多次求值。先匹配模型预测参数化、音视频各自的 sigma 和更新公式 |
| 速度预测与校正 | 用最近实算速度估计中间步，在真实端点补偿累计偏差 | 当前 `fast` 已实现。全部合法长度的前向索引从 0 计为 `0, 1, 3, 5, 8, 11, 14, 17, 20, 22, 24, 25, 26, 27, 28`，相对 29 次少算 14 次 |
| 跨步整网与部分层缓存 | [TeaCache](https://arxiv.org/abs/2411.19108) 按时间嵌入变化决定重算，Cache-DiT/DBCache 保留部分块，[DeepCache](https://arxiv.org/abs/2312.00858) 复用 U-Net 特征 | 近似路径。U-Net 和 DiT 缓存位置不同。SGLang 有 [TeaCache](../../../python/sglang/multimodal_gen/runtime/cache/teacache.py) 和 [Cache-DiT](../../../python/sglang/multimodal_gen/runtime/cache/cache_dit_integration.py)，当前换脸未接通 |
| 特征预测和动态刷新 | [TaylorSeer](https://arxiv.org/abs/2503.06923)、[Spectrum](../../../python/sglang/multimodal_gen/runtime/cache/spectrum.py)、DPCache，按差分、多项式或校准代价预测 | 与预测最终速度的 `fast` 分开测。要核对特征层级、误差传播和历史状态重置 |
| 按 token / 区域复用 | [按 token 缓存](https://arxiv.org/abs/2410.05317)，只更新变化大的区域、时间段或 token，周期性全量刷新，按人脸或运动区域分配更多计算 | 研究候选。参考信息会通过注意力影响全帧，静态背景也可能漂移。评估遮挡、转头和背景闪烁 |
| 空间时间稀疏注意力 | 局部窗口、全局锚点、[Sliding Tile Attention](https://arxiv.org/abs/2502.04507)、动态 top-k、块稀疏、稀疏与稠密层交替 | 长片候选。H3 必须保留文本、音频、参考、引导与目标间所需连接。[通用后端列表](../../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L30)仅表明仓库有这些分支 |
| 更换注意力结构 | 空间和时间分解、轴向注意力、低秩、[线性注意力](https://arxiv.org/abs/2006.16236)、状态空间与全注意力混合 | 通常要训练、微调或蒸馏。与保留完整稠密计算的 FlashAttention 分开验收 |
| 减少 CFG 代价 | 合批正负分支、跨卡并行、部分时间步跳过无条件分支、引导蒸馏 | 只对有正负两路前向的模型有效。当前 H3 没有这份开销 |
| 渐进空间与时间生成 | [低分辨率起步](https://arxiv.org/abs/2410.05954)、渐进扩图、少帧生成后插帧、级联超分、关键帧加局部重绘 | [渐进分辨率实现](../../../python/sglang/multimodal_gen/runtime/pipelines_core/stages/progressive_resolution/denoising.py)。需计入恢复阶段，避免身份、口型和运动信息损失 |
| 长片分段与流式生成 | 分块因果生成、滑窗、记忆帧、重叠融合、跨块 KV、首段先返回 | [Self Forcing](https://arxiv.org/abs/2506.08009) 属于改变训练与生成方式的路线。独立切 H3 视频会破坏全局上下文，需测接缝和漂移 |
| 少步或一步蒸馏 | [渐进蒸馏](https://arxiv.org/abs/2202.00512)、[一致性模型](https://arxiv.org/abs/2303.01469)、[LCM](https://arxiv.org/abs/2310.04378)、分布匹配、轨迹拉直与再流训练 | 需要匹配学生权重及采样器。长期可用 H3 教师轨迹训练，须保留换脸条件、音视频耦合和 LoRA 风格 |
| 离散并行生成 | [Muse](https://arxiv.org/abs/2301.00704) 一类掩码并行填充，多尺度、自回归分组预测 | 改变表示或训练目标，面向新模型选型 |
| VAE 负载优化 | 分帧分块、重叠拼接、时间状态复用、并行解码、卷积与布局融合、轻量 VAE | [通用 VAE](../../../python/sglang/multimodal_gen/runtime/models/vaes/common.py)。分块常以额外计算换显存，检查边界、因果历史和重叠像素 |

### 5. 语音、跨模态检索和其他生成任务

| 任务 | 常用路线 | 评估与适用范围 |
|---|---|---|
| 语音识别 ASR | VAD 切静音、分窗卷积下采样、音频按长度合批去填充、局部注意力、流式块状态缓存、CTC 辅助跳帧 | 测字错率、漏字率、首包延迟与实时率。[Fast Conformer](https://arxiv.org/abs/2305.05084)、[本地 Qwen3-ASR](../../../python/sglang/srt/models/qwen3_asr.py#L69)、[Omni 音频塔](../../../python/sglang/srt/models/qwen3_omni_moe.py#L252)。H3 静音引导仍须保留对应时间长度 |
| 语音合成与实时音频 | [非自回归声学模型](https://arxiv.org/abs/2006.04558)、低帧率[神经音频编解码](https://arxiv.org/abs/2210.13438)、多码本并行、分块声码器、少步音频流匹配 | 测首包、实时率、主观音质、说话人相似度及音画同步。减少首包等待不保证总耗时变短 |
| 图文、音视频检索 | [双塔](https://arxiv.org/abs/2103.00020)离线算库向量，在线只编码查询，精确矩阵检索或 [ANN](https://arxiv.org/abs/1702.08734) 的 IVF、PQ、图索引，候选集再交叉重排 | 主要减少全库逐对编码。考察 Recall@K、索引内存、更新成本和尾延迟 |
| 文档与多页 OCR | 页级缩略预览、区域提议、按版面切块、去重页缓存、只对候选页高分辨率识别 | 防止跳过页脚、小字、跨栏与表格。测字符错误率和表格结构 |
| 3D 与多视角 | 选择关键视图、多视角共享特征、稀疏体素、空空间跳过、可见性剔除、[3D Gaussian Splatting](https://arxiv.org/abs/2308.04079) | 适合重建和渲染，节省重复视角计算。检查细节、几何误差、显存和渲染帧率 |
| 视觉语言动作模型 | 复用观测特征、动作分块、减少动作去噪次数、跨请求按剩余步数组批 | [动作分块](https://arxiv.org/abs/2304.13705)、[仓库中 pi0.5 实验](../../../examples/usage/pi05_segmented_actions/README.md)。以闭环延迟与任务完成率验收 |

### 6. 模型压缩和数值精度

| 方法族 | 如何节省 | 风险与选择 |
|---|---|---|
| 混合精度 | BF16/FP16 做大矩阵乘，归约、时间、输出头等敏感部分保留 FP32。按模块、层或时间步回退 | 对照各模态误差以及长轨迹累计误差。H3 已有 BF16/FP32 混合精度 |
| 权重量化 | W8A16、W4A16、[AWQ](https://arxiv.org/abs/2306.00978)、[GPTQ](https://arxiv.org/abs/2210.17323)，按通道、分组或块设置尺度 | 降低模型容量和读带宽。若先还原成大矩阵再传输，可能只减磁盘大小 |
| 权重与激活量化 | W8A8 INT8/FP8、[SmoothQuant](https://arxiv.org/abs/2211.10438)、动态尺度、离群值平滑，特定硬件上的 FP4 | 需要匹配低精度矩阵乘内核，校准集应涵盖图像、文字、音频、长短序列及去噪早晚步。[SRT 量化目录](../../../python/sglang/srt/layers/quantization/) |
| 注意力专用量化 | 分别选择 Q/K、V 和累加精度。量化和转置可与上游融合 | [SageAttention 系列](https://arxiv.org/abs/2411.10958)包含多种配方，实际 H3 的 Q/K 为 INT8，参数 `fp32`、`fp8` 含义须看本地实现。注意力与线性层分开校准 |
| 训练后量化与感知训练 | PTQ 用校准数据选尺度，QAT 在训练中模拟低精度，敏感层保留较高精度 | PTQ 成本较低，QAT 需训练资源。二者更改过程，最终速度取决于部署内核 |
| 结构压缩 | 减少层数、宽度、头数、通道，低秩分解，结构化或 2 取 4 稀疏，教师学生蒸馏 | 需配套张量形状与稀疏硬件。稠密内核处理零权重常无收益，低秩分解还会多一次启动 |
| 条件计算 | 动态深度、早退、难例路由、[MoE](https://arxiv.org/abs/2101.03961) 稀疏专家、模态专属专家 | 减少实际激活参数量，评估专家负载、通信和总权重占用。当前 H3 稠密 FFN 不能靠打开专家并行直接提速 |
| 轻量替代 | 蒸馏视觉塔、文本编码器、音频塔或 VAE，小模型先筛选再交大模型精判 | 优先替换耗时占比高、接口稳定、可独立验收的部件。固定头像命中时压缩描述器收益很小 |

### 7. 单机内核、编译和显存

| 方法族 | 如何节省 | 适用边界 |
|---|---|---|
| I/O 感知稠密注意力 | [FlashAttention](https://arxiv.org/abs/2205.14135)、[FA2](https://arxiv.org/abs/2307.08691)、SDPA 对应融合后端，用分块和在线 softmax 避免写回整张注意力矩阵 | 保留全局连接，计算量仍随 N² 增长。换内核要验证 dtype、头维、掩码和浮点误差 |
| 融合与消除中间张量 | QKV 合并投影、Norm+RoPE、残差与门控、SwiGLU、量化尺度、布局转换、融合采样更新 | 少读写大张量，优先测频繁调用的层。合并后寄存器压力或临时区也可能变大 |
| 矩阵乘和布局调优 | cuBLASLt、Triton、CUTLASS，按真实 M/N/K 选 tile、split-K、分组 GEMM、对齐和连续布局 | 测全部层和实际并发流。[H3 BF16 基准](../../../benchmark/faceswap/bench_bf16.py)、[运行时 GEMM](../../../python/sglang/multimodal_gen/runtime/faceswap/gemm.py) |
| 编译与图回放 | torch.compile、Inductor、TensorRT、CUDA Graph、分段图、静态形状桶、预热和编译缓存 | 适合重复形状及 CPU 发射受限场景。H3 原生接入关闭通用编译，历史 90 帧单层图回放 293.26 ms，普通执行 290.52 ms。[历史筛选](LOSSLESS.md#哪些先不做) |
| 执行流与同步 | 异步 H2D/D2H、CUDA event、传输与计算重叠、删除循环内非必要 .item()、CPU 同步和日志 | 必须保留跨流读写依赖、张量寿命和计时边界。先在时间线上找出 GPU 真正空闲的间隔 |
| 内存管理 | 预分配工作区、缓冲池、原位更新、分块 FFN/VAE、按需卸载到 CPU/NVMe、部分常驻、按阶段回收 | 容量策略可能增加复制和重复计算。分别观测已分配、保留、整卡和主机锁页内存 |
| 权重准备 | 分片并行加载、mmap、预打包、预合并固定 LoRA、提前转换布局和 dtype、近端权重缓存 | 启动开销可转到离线或服务就绪之前。模型、LoRA、强度、精度和版本变化时失效。动态多 LoRA 另测分组矩阵乘 |

### 8. 多卡、分布式与在线服务

| 方法族 | 切分对象和目标 | 成本与当前适用性 |
|---|---|---|
| 数据并行 DP | 多模型副本分别处理请求，提高吞吐和隔离长尾 | 大量独立短视频优先与多卡合做一条比较。额外占用权重副本、CPU 内存和 PCIe 带宽 |
| 张量并行 TP | 按头或矩阵维度切分层，降低单卡权重容量与矩阵乘开销 | 每层可能有归约与同步。换脸支持，短片可对照 TP2、TP2×SP2 |
| 序列或上下文并行 SP/CP | [Ulysses](https://arxiv.org/abs/2309.14509) 在序列与注意力头视角间交换。[Ring Attention](https://arxiv.org/abs/2310.01889) 环传 K/V 并累积。USP 结合二者 | 换脸支持 [Ulysses、Hidden All-Gather、KV All-Gather、Ring 和四卡 USP](SP_ALGORITHMS.md)，通用[注意力层](../../../python/sglang/multimodal_gen/runtime/layers/attention/layer.py#L875)还有其他模式。SP 对长序列有利，权重仍可能复制 |
| 流水并行 PP | 将层按设备分段，用微批填满流水线 | 吞吐受最慢段约束，单样本有流水空泡。单请求串行依赖强时未必缩短延迟 |
| 图块和空间并行 | [DistriFusion](https://arxiv.org/abs/2402.19481)、[PipeFusion](https://arxiv.org/abs/2405.14430)、空间切片加边界交换 | 适合高分辨率生成。复用前一步特征会引入近似。与保持同时刻全局 K/V 的 SP 区分 |
| 专家并行 EP | MoE 专家分片、负载均衡、热门专家复制、融合 dispatch/combine 和分组 GEMM | [SRT MoE](../../../python/sglang/srt/layers/moe/)。观察 all-to-all 和慢专家。仅对有专家路由的模型有用 |
| 模态与阶段并行 | 独立编码器并发、编码和生成分池、前一单后处理与下一单准备并行、[编码与 prefill 重叠](https://arxiv.org/abs/2509.24381) | 换脸已有请求内编码重叠。跨请求流水线需隔离缓存与工作区并限制在途数据，当前引擎串行 |
| 通信优化 | 按拓扑选组、异步 collective、分组 P2P、通信与计算重叠、归约融合、减少重排、必要时低精度通信 | 先测每个卡组带宽与等待占比。低精度通信会引入误差。[H3 分组实测](SP_FAST.md)与其他机器不可直接互推 |
| 服务调度 | 动态/连续合批、按帧数或 token 预算分桶、队列限流、长短请求隔离、缓存亲和路由、预热、流式返回 | 衡量稳定吞吐、排队 P95、首包与总时长。批量增大可能使单条变慢。SRT 的调度能力不能直接推定给专用换脸 worker |

### 9. 训练与微调

当前换脸入口提供推理和评测。下面是训练方案，需要独立训练流程与数据。

| 方法族 | 操作 | 观察指标与代价 |
|---|---|---|
| 数据效率 | 去重、清洗错配样本、课程学习、先低分辨率或短片后高分辨率或长片、按模态混采 | 达到同等验证质量需要的数据量和总时长，检查长尾场景覆盖 |
| 高效数据加载 | 大文件分片顺序读、局部缓存、异步解码、预取、GPU 增强、预先分词，离线编码冻结塔或 VAE | 改动数据增强、文本模板、编码器或随机采样后需重新计算缓存 |
| 多模态组批 | 按图像 patch、帧数、音频长度、文本长度和估算计算量装箱，pack 多样本，按设备调平负载 | 观察 padding 比、最慢 rank 等待、有效 token/s。不能让样本跨边界相互注意。[异构并行](https://arxiv.org/abs/2605.27678) |
| 冻结与参数高效微调 | 冻结视觉塔、音频塔或语言模型，训练投影、Adapter、[LoRA](https://arxiv.org/abs/2106.09685)、[QLoRA](https://arxiv.org/abs/2305.14314) | 降低梯度与优化器状态占用。冻结的主干仍可能参与前向和部分反向，训练耗时需实测 |
| 低精度与融合 | AMP、BF16、适配硬件上的 FP8 训练、融合优化器、融合交叉熵、FlashAttention、编译 | 监控吞吐、溢出、梯度范数、收敛曲线和各模态指标 |
| 控制激活峰值 | [选择性重计算](https://arxiv.org/abs/1604.06174)、激活卸载、梯度累积、分块损失、对比学习分块相似度与梯度缓存 | 重计算和梯度累积常用计算或调度时间换显存。只有释放的容量改善批量或并行效率，才可能加快训练 |
| 分片训练与通信 | DDP、[ZeRO](https://arxiv.org/abs/1910.02054)、FSDP、TP、PP、SP/CP、EP、梯度通信重叠、异步检查点 | 按瓶颈选择分片层级，兼顾通信、训练恢复与存储带宽。按目标质量的 GPU 小时比较 |
| 为部署训练 | 量化感知、结构化剪枝后恢复、稀疏注意力微调、多模态特征蒸馏、少步视频学生模型 | 额外训练成本要靠足够的推理量摊销。蒸馏前先确定允许的身份、运动和音画偏差 |

## 值得做的实验

以下按约束给出顺序，**候选项没有本项目的整片加速结论**。

| 目标 | 优先做 | 接下来验证 | 暂缓 |
|---|---|---|---|
| 要求逐位一致 | 单卡 `exact`，复用有效条件，分别测首次、同图换视频、原样重复 | 对照 `full` 的末层裁剪、精确编码与并行前后处理。逐步定位第一个不同张量 | 融合解码、量化、稀疏化、跳步和把多卡默认当作严格一致 |
| 短片或频繁冷启 | 常驻服务或合并 manifest，再测 `--pin-before-merge`、`--stage-conditioner` 和固定头像预热 | 统计真正等待传输的时间。短序列无缓存路径对照 FFN 临时或固定驻留，读主机锁页峰值 | 假定增加卡数一定获益，或者把每次请求搬到启动前的成本完全忽略 |
| 长片且要保留完整计算 | 依照实际 N 分桶。先用相同输入对照单卡与 SP4，预算允许时加 SP8 | 单卡针对 SM89、头维 128 的稠密注意力调优，另测 QKV/FFN 投影。多卡用 torch 作基线，再补测 29 次真实前向下的 P2P 整片 | 把 9 次前向的 P2P 结论外推到 29 次，或只优化 362 帧时已很小的权重等待 |
| 能接受有限偏差 | 先独立跑 BF16 `fast` 和 `full` 加量化注意力，按身份、口型和闪烁挑选 | 固定 NFE 搜索前向位置、调整外推权重、按速度变化动态刷新。另可按层或去噪阶段恢复 BF16 | 直接扩大到全投影 FP8，或把两个不兼容的加速比相乘 |
| 为长视频开发新算法 | 在固定真实 Q/K/V 上对照稠密 FA2 与 VSA-H3 风格区域稀疏 | 先把文本、音频和参考图作为全局信息，分别给引导与目标视频保留时空邻域及跨帧候选。保留首尾敏感步的稠密回退。计入选块与重排开销 | 直接按纯视频坐标重排混合序列或复用深层条件 K/V |
| 同时到达多条请求 | 用相同总卡数对比 4 个单卡副本、2 个双卡副本、1 个 SP4 实例 | 测每小时合格成片数、排队时间和单片 GPU 秒。再考虑 CPU 预处理与前一单后处理流水化、按头像路由 | 仅由单请求速度推断吞吐，或在单 worker 内无隔离地并发改缓存 |

**一个可计算的优先级例子。** 在 90 帧、融合 VAE、无缓存的记录中，整片 471.89 秒，其中去噪 437.85 秒。假设去噪完全不变，其他工作全部消失，整片最多也只比这条记录快 **1.08×**。要有更大改善，就要减少真实前向、降低每次前向费用，或用更多硬件并行。[整片分项](H3_VAE_RESULTS.json)中对应 `full` 下 `frames=90, variant=both` 的记录。

## 运行与验收

以下命令从 `sglang/` 根目录运行。镜像、控制器、权重和数据路径见[环境准备](README.md#环境准备)。服务命令按场景单独选一条。预热参数只适用于示例头像、画布和 seed，其他输入按实际内容缓存。

```bash
# 只估算打包行数与理论工作量，不加载模型
python3 benchmark/faceswap/shape_budget.py --frames 22 90 362

# 单卡，保留原本 29 次前向，作为精确对照
GPU=0 bash benchmark/faceswap/run.sh serve --runtime sglang --denoise-profile exact

# 单卡，无推理缓存，按打包行数调整 FFN 放置，长序列允许舍入差异
GPU=0 bash benchmark/faceswap/run.sh serve --runtime sglang --denoise-profile exact --fused-norm --target-only-last-block --no-cache --adaptive-ffn

# 单卡，保留 29 次前向，仅对注意力降精度
GPU=0 bash benchmark/faceswap/run.sh serve --runtime sglang --denoise-profile exact --target-only-last-block --operator-fusion --sage-attention fp8

# 单卡，预测校正，预热测试集里的固定头像
GPU=0 bash benchmark/faceswap/run.sh serve --runtime sglang --denoise-profile fast --precompute-head case2_090f/input/2.png 1024 576 42

# 4 卡，保留完整前向的 SP 对照
GPU=0,1,2,3 bash benchmark/faceswap/run.sh serve --runtime sglang --denoise-profile exact --no-cache --dit-sp 4

# 4 卡，预测校正和序列并行
GPU=0,1,2,3 bash benchmark/faceswap/run.sh serve --runtime sglang --denoise-profile fast --dit-sp 4 --precompute-head case2_090f/input/2.png 1024 576 42
```

上面是最小选型示例。复刻表中组合还需对齐原实验的额外开关及缓存状态，见[单卡完整参数](OPTIMIZATIONS.md#服务配置)与[多卡完整参数](PARALLEL.md#复现)。按图理解分片与通信可读[并行图解](PARALLEL_GUIDE.md)。

1. **固定输入与环境。** 同卡、同权重与 LoRA、同提示、同 seed、同画布、同命中状态。22、39、56、90、362 帧覆盖短长片和 `fast` 切换点，另测横竖屏、方屏、快速运动、侧脸、遮挡、多人和不同种子。
2. **分开计时。** 记录启动到就绪、就绪后首次、同头像换视频、全命中重复、换头像。对照轮交替 AB/BA，预热后用多对样本报告配对差值和中位数。服务并发另报到达率、P95 与合格产出。过程指标包括 `prepare_s`、`pipeline_s`、`post_s`、`denoise`、显存峰值、各缓存命中和实际前向次数。`Run DiT` 日志还包括解码和保存。
3. **严格一致验收。** 诊断用 `--trace-latents`，以[轨迹比较](../../../benchmark/faceswap/compare_trace.py)定位音视频首次偏差，再做[媒体对照](../../../benchmark/faceswap/parity.py)。逐步目标 latent、最终解码像素与 MP4 字节分别报告。测速轮关闭追踪。
4. **允许偏差时。** 在 `batch` 或 `verify` 评测里用 `--check-quality`。按[质量脚本](../../../benchmark/faceswap/quality.py#L22)，平均亮度 PSNR 至少 40 dB、SSIM 至少 0.99，最差帧至少 35 dB 和 0.98，亮度与色度 MAE 各不高于 1，最差局部亮度 RMSE 不高于 12，相邻帧差分 MAE 不高于 1.5。另看脸部区域、身份一致性、发际线、口型、转头、遮挡与闪烁。整帧平均通过不能保证身份正确。
5. **检查是否真命中。** 对照 `execution`、`denoise.invariants`、`resident_blocks`、`denoise.adaptive_ffn` 与 `parallel` 等实测项。没有安装的算子、回退的路径和省显存却增时的方案应单独标记。

