# Wan2.1 14B VSR 单卡推理性能优化方案

目标是缩短单张 L40S 上已加载的 worker 从收到视频到写完 MP4 的热态延迟。以冻结的 121 帧 R1 成品为参照，按允许的输出变化安排四档实验。第一轮在真实 2K 窗口定位 DiT 瓶颈，同时用相同的五窗 latent 回放 VAE。要求逐字节复现时，只采用通过第一档验收的配置。

逐窗耗时、真实 2K 层计算量、解码网格与编解码前后画质的复核见[推理成本与画质分析](inference_cost_analysis_20261130.md)。

## 一片视频的时间花在哪里

R1 处理 121 帧，生成尺寸为 2560×1440，裁切输出为 2508×1440。原算法与 SGLang 在 GPU 4 上分别用时 703.80 和 712.40 秒/片，差距为 8.60 秒。八个阶段的计时与端到端均值只差约 0.62 秒；阶段内部仍包含同步、数据搬运和分配开销。要显著加速两种实现共有的算法，应从阶段内部入手。[R1 双实现对照](dual_image_20261130.md)

| R1 阶段 | 秒/片 | 占端到端 | 该阶段用时减少 10% 可节省 |
| --- | ---: | ---: | ---: |
| DiT 去噪，5 窗 × 3 步 | 523.10 | 73.43% | 52.31 秒 |
| VAE Decode，5 窗 | 113.24 | 15.89% | 11.32 秒 |
| VAE Encode，37 组 | 58.63 | 8.23% | 5.86 秒 |
| 其余阶段及未归入阶段的时间 | 17.43 | 2.45% | 1.74 秒 |

按旧 R1 的时间预算，若只优化 DiT，追平原算法均值只需少用 8.60 秒，约为 DiT 用时的 1.64%；若要整片耗时下降 10%，则需少用 71.24 秒，相当于 DiT 用时下降 13.62%。这些是其他阶段耗时固定时的预算，实际收益用整片复测判断。

**下一轮以当前代码重新建基线。** 后续固定镜像 `flow1` 已实现固定文本投影复用、同窗图像条件投影复用、同一层同一步各 FFN 分块共享交叉注意力 K/V，以及 STA 索引和 K/V 排列优化。GPU 5 上记录为 **705.70 ± 4.74 秒/片**，其中 DiT 为 **511.18 秒**，四份成品均匹配冻结参考。GPU 4 与 GPU 5 的结果相差 6.70 秒，但缺少完整同卡 A/B，无法把差值归因到上述改动。后续读帧与封装改动另有局部测量。[流程优化与成品对照](flow_optimization_20261130.md) · [阶段衔接测量](stage_handoff_20261130.md)

## 第一档　无损优化，逐字节复现 R1

固定三步 bridge Euler、seed 42、历史前缀、逐窗随机数顺序、基线精度和 960/128 解码网格。“无损”以 R1 为参照。涉及内存布局、并发或内核的候选也要通过中间结果和成品校验。

### DiT 计算与权重搬运

1. **先量等待和计算。** 冻结首窗与一个有历史前缀的中间窗，保留真实 2K 形状、图文条件、权重卸载与三步更新。在独立 profiling 运行中按 CUDA 时间线标注逐层权重 H2D、计算流等待权重就绪、Q/K/V 投影与 RoPE、32 层局部 STA、8 层稀疏全局注意力、图文交叉注意力、FFN 和分块拼接。记录每项 GPU 时间、调用数、临时分配峰值。用计算流真正等待的时间评估卸载影响，避免把已经隐藏的复制时间重复计入延迟。[DiT 实现](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py) · [稀疏注意力实现](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sparse_attn.py)
2. **先改时间线里占比最大的可消除开销。** 如果局部 STA 的 RoPE 与布局重排占优，试让旋转后的 Q/K 直接写入对应布局，保留中间舍入与池化顺序。如果 FFN 分块的中间张量和拼接占优，试让分块结果直接写入目标切片，测实际复制字节、峰值和整层时间。若主要耗时在 GEMM 或注意力内核本身，转入第二档实验。每次只改变一个因素，逐层检查输出。全局层的 top-k 由当前 Q/K 计算，只复用静态网格和索引布局。
3. **保留逐层卸载、prefetch=1 作为对照。** 已有另一输入的首窗三步回放中，常驻 20 层使 H2D 从 91.03 降至 60.94 GiB，峰值从 18.99 升至 34.04 GiB，耗时却从 100.56 增至 113.59 秒。只有时间线显示权重等待明显，才值得在同一窗口独立调整常驻层数或预取深度。每个候选都要经历窗口切换和 VAE 编码峰值。[窗口回放原始记录](../../../../output_results/vsr_wan21_14b/dit-policy-r1-t4vNgc/measurements.jsonl)

当前代码已在满足形状、连续性和精度条件时融合 Q/K RoPE。小张量上 FP32 角表的 Q/K 逐位相同，中位数从 0.285 ms 降至 0.125 ms。先在 2K 记录命中率与耗时，再决定是否直接写入 STA 布局。若交叉注意力投影仍是热点，可进一步试同窗三步共享各层的图文 K/V。全量缓存按 40 层、769 个 token、宽度 5120、BF16 两份 K/V 估算约 601 MiB，先限制缓存层数，每窗作废，计入实际显存及搬运。self-attention 的 K/V 仍随每步输入重新计算。[RoPE 小张量记录](../../../../output_results/vsr_wan21_14b/rope-fused-20261130/small.json) · [DiT 实现](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py)

### VAE Decode 的分块融合与缓存搬运

对同一组五窗最终 latent 使用现有解码回放。五窗分别解码 9、7、7、7、1 个新 latent，产出 33、28、28、28、4 帧。每个方案都从空缓存开始，连续跑完五窗，保留各 tile 的时序历史。[回放脚本](benchmark_decode_replay.py) · [流式 VAE](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py)

| 实验 | 相邻两组之间的改动 | 决策依据 |
| --- | --- | --- |
| A：`SGLANG_WAN21_VSR_DECODE_OPT=none` | 固定 960/128、6 块、CPU cache offload | 建立每窗耗时、显存和全部 121 帧 FP32 哈希 |
| B：`blend` | 复用固定网格的融合权重、归一化分母，复用临时张量 | 对 A 检查哈希，测融合与完整解码各省多少 |
| C：`prefetch` | 在 B 上开启下一块因果缓存的 H2D 预取，用回放参数 `--no-discard-terminal` 隔离预取收益，再单测末窗丢弃缓存 | 对 B 检查哈希，测实际等待、GPU 峰值及主机锁页内存 |

后续独立回放的第 0 轮已完成基线、旧版预取、blend 和当前预取配置的五窗检查，121 帧浮点哈希一致。完整请求的同卡热态收益仍需测量。[五窗记录](../../../../output_results/vsr_wan21_14b/decode-replay-BOcXs6/final-record.json) 回放胜出的配置还要放回完整 pipeline，分别记录 Decode 入口的 DiT 权重释放、CUDA 缓存清理与解码主体用时。[历史回放日志](../../../../output_results/vsr_wan21_14b/decode-exact-20261130/baseline.log) · [窗口解码入口](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py)

### VAE Encode 与 Condition 的输入帧驻留

Encode 占 58.63 秒，先分开记录卷积、因果缓存 load/park、不同帧组的峰值和耗时。当前每组编码后都为 CLIP 保留一个像素切片；这个 view 可能使整组像素存储继续驻留。R1 真正进入 CLIP 的只有窗口起点 0、7、14、21、28 五组。候选改动是按窗口计划保留所需首帧，在对应 Condition 后释放，同时保留校色所需的逐帧统计。以显存下降作为直接指标，再测是否缩短编码或为解码预取留出空间。[编码与条件构造](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py)

37 组编码中包含 31 组真实输入与 6 组末窗镜像填充。后者参与末窗注意力，且 VAE 编码依赖前序卷积缓存。五窗又通过生成的历史前缀相连。精确路径保留全部 37 组、前缀和执行顺序。读帧本身只有 3.09 秒/片，现阶段优先级低于前三项。[窗口与逐组执行说明](dual_image_20261130.md)

### Prepare、Read、Write 和 Finalize

R1 分别用时 0.07、3.09、7.33、3.67 秒。当前读帧已复用缓冲区并保留镜像回看，Finalize 已复用音轨探测结果。CPU 局部对照中，37 组取帧从 2.448 降至 0.449 秒，单独 remux 从 0.406 降至 0.318 秒。扩大写管道后，系统调用次数明显减少，独立写入均值只从 3.437 变为 3.419 秒。需在当前工作树上测量这些改动对整片的贡献。[阶段衔接测量](stage_handoff_20261130.md)

多窗且关闭 trace 时，现有 writer 已让上一窗 CPU 写帧与下一窗 Read/Encode 重叠。分别测 GPU 校色、RGB24 排列、D2H、等待 writer 和最后一次编码器排空。只有 D2H 形成可见等待时，再试有界锁页缓冲和 CUDA event，缓冲区须保留到 FFmpeg 消费完成。保持帧序、取消、错误传递与封装参数，计时覆盖 Finalize。若减少同步或提前回收显存，保留依赖事件并重验卷积结果，尤其是目前特意保留至 Decode 的 FP32 noise，它会影响 cuDNN 可用工作区。[窗口执行](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py) · [异步写帧回放范围](../../../../output_results/vsr_wan21_14b/async-write-20261130/cpu/replay-results.json)

## 第二档　更换算子，允许经验证的微小数值差异

沿用 R1 的模型、三步、稀疏连接规则、VAE 网格和输出规格。浮点归约顺序或 GEMM 分块可改变舍入。先从时间线中选占比最大的算子，在冻结层输入上计时，再让误差经过全部三步及五窗自回归。只有全片误差落在预先约定的范围内，才能称为“略微差异”。

| 优先次序 | 实现与对照 | 关键检查 |
| --- | --- | --- |
| 1. 调 DiT 分块 | 从现有 `--infer-chunk-tokens 28800` 出发，每次只换一个可容纳的块大小。保持 self-attention 感受野，分别计时交叉注意力、FFN 和拼接 | 记录真实 2K 每层耗时、GEMM 形状和峰值，把切分与拼接成本算入总时间 |
| 2. 调稀疏注意力内核 | L40S 的局部 STA 使用 FlexAttention/Triton。在相同输入和 mask 上用 `VSR_FLEX_KERNEL_OPTIONS` 调整 kernel tile 或流水级数。全局 top-k 层单独测，保留动态选块、边界补齐和池化规则 | 同输入核对 mask 和有效位置，整网复核 top-k 选择变化、峰值及有限值，确认仍执行稀疏内核 |
| 3. 融合投影或编译逐元素操作 | 按 profiling 选 self-attention QKV 合并 GEMM，或将调制、残差与 FFN 逐元素部分按 block 编译。固定形状预热，offload hook 留在图外 | 记录编译时间、重编译次数和热态速度。QKV 合并需核算额外注册权重的搬运和驻留，并确认输出 stride 能命中 RoPE 快路径 |
| 4. 调 VAE 卷积 | 若卷积主导，在相同 BF16 输入、同一网格和因果缓存下单测 cuDNN 卷积算法或内存布局。覆盖首组和带缓存的后续组 | 转置、连续化、工作区计入阶段总时间，复核编码 latent、跨窗画面及重复请求 |

分块参数和现有 Flex 内核选项可直接实验。Wan21 入口拒绝通用 `attention_backend` 和 `enable_torch_compile`，新增后端或 block 编译需接入专用路径，并保留原实现作对照。降低全局 top-k 保留比例会改变模型能看到的内容，归入第三档。[Wan21 加载约束](../../../../python/sglang/multimodal_gen/runtime/pipelines/wan21_vsr_pipeline.py) · [稀疏内核](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sparse_attn.py) · [CLI 参数](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/cli.py)

## 第三档　改变 VAE 解码或采样，接受输出变化

**先试仅放大 VAE 解码块。** 它减少重叠区域的重复解码，改变每块可见的空间上下文与边缘融合。自回归历史传递的是 DiT 输出 latent，因此可以复用完全相同的五窗 latent，独立判断解码速度和画质。先保持 overlap=128 和 DiT 设置，比较下表的两种网格。各 tile 的因果缓存仍按序跨窗延续。[流式解码](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py)

| 历史 50 帧、两窗实验 | Decode 秒 | Decode 峰值 GiB | DiT 秒 | 整片秒 |
| --- | ---: | ---: | ---: | ---: |
| tile 960，6 块，DiT 常驻 0 层 | 57.60 | 15.83 | 220.77 | 325.13 |
| tile 1440，2 块，DiT 常驻 20 层 | 42.78 | 28.10 | 225.83 | 315.76 |

该组合实验的编码前 RGB MAE 为 0.185（0–255），最大通道差为 26，PSNR 为 54.93 dB。两个因素同时变化，需用 121 帧单变量实验确认 tile 自身的贡献。整片 CLI 可用 `--vae-stream-tiling decode --vae-tile 1440 --vae-tile-overlap 128`。现有独立回放脚本固定 960/128，测试新网格前需增加 tile/overlap 参数和误差比较模式。单独扫 overlap 时，记录实际 tile 坐标与覆盖面积，等距贴边可能使两组参数得到同一个网格。显存允许时再试整帧解码，另记 CLIP 换入换出的时间。R0 常规解码有重复请求差异的历史记录，需复查稳定性。[两窗对照](../../../../output_results/vsr_wan21_14b/stage-budget-r1-mPPmM4/comparison.json) · [回放脚本](benchmark_decode_replay.py) · [R0/R1 验证记录](wan21_14b_results.md)

**需要更大收益时再改 DiT 配方。** 当前 student 固定 33 帧、两枚历史前缀和三步 Euler，bridge 网格为 `[1, 0.5, 0.25, 0]`。可评估专门验证或重蒸馏的两步 student。若各步等时且其他成本固定，15 次 forward 减至 10 次，对应旧 R1 约 174 秒/片的时间预算。降低稀疏注意力保留比例、缩短镜像末窗也可单独立项，重点检查运动细节、历史前缀和片尾。这些实验需新配方及专用入口。保持 2K、121 帧的交付规格，以便比较。[student 配方约束](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/config.py)

## 第四档　量化，先覆盖 DiT 的大矩阵乘法

以通过第一档验收的 BF16 配置为基线，固定 VAE 960/128 和三步采样。若量化需要编译，增加同样编译策略的 BF16 对照，分别量出编译与低精度计算的贡献。把磁盘及主机权重大小、PCIe 搬运量、GPU GEMM 时间和整片秒数分开报告。

| 候选与目标 | 最小实验 | 适用条件与取舍 |
| --- | --- | --- |
| FP8 W8A8，加速计算 | 在 teacher 底座合并 student LoRA 后，以 FFN 的两个大线性层起步。通过层回放再扩展至 self-attention Q/K/V/out 和 cross-attention Q/out。图文 K/V、归一化、softmax、top-k 打分、残差与 Euler 更新保留原精度 | 在 L40S 真实形状上确认命中 FP8 GEMM，记录 scale、累加及输出类型，计入动态缩放和格式转换。若 CPU 端仍存 BF16 并在 GPU 转换，按实际 BF16 搬运量计 |
| INT8 W8A16，减少搬运 | 若第一档显示权重等待明显，以离线打包 INT8 权重配 BF16 激活，先试 FFN。让 offload 管理器搬运紧凑权重及 scale，验证预取、释放与再次加载 | 相同常驻层数下测 H2D 字节和等待，再单测增加常驻层数。计入反量化耗时与临时显存 |
| INT4 W4A16，进一步压缩 | 若显存或总线仍为瓶颈，按组存储 4-bit 权重与 scale，先以一个 block 验证 L40S 可用的打包内核，敏感层回退 INT8/BF16 | 分别报告权重、scale、工作区和整片峰值。若峰值出现在 VAE Encode，DiT 压缩比不能直接换算为整片显存降幅 |

**接入点。** 当前 Wan21 校验锁定 BF16 DiT/VAE、FP32 CLIP，拒绝通用 `transformer_quantization`。上游的 torchao tensorwise FP8 实现可供选择线性层时参考。本地 `model.py` 可选分支引用的 Wan21 专用 `speedup` 模块尚未迁入。先在固定镜像核对目标 GPU、依赖与 2K 形状，再给 Wan21 接入可选择的转换路径及 BF16 回退。核验 packed weight 与 scale 的保存、加载和设备迁移，避免热路径重复打包。首轮保留原精度 VAE、CLIP、T5 和相同的时空桶，便于归因。[模型加载](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py) · [逐层卸载管理](../../../../python/sglang/multimodal_gen/runtime/utils/layerwise_offload.py) · [上游 FP8 层筛选](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/wan21/speedup.py)

**校准与回退。** 从代表性 2K 视频抽取三步、首窗、带前缀窗及末窗的激活，覆盖运动、暗部、字幕和细纹理。静态 scale 用校准集拟合，动态 scale 记录饱和率与额外耗时。在独立留出片上逐层比较误差，再检查逐步 latent、全局 top-k 选择及末窗漂移。优先恢复造成质量突降的层，记录最终量化层清单、权重指纹、格式与 scale。逐层量化通过后，重新测整片热态延迟及质量。

## 全片验收与执行顺序

- 固定同一张空闲 L40S、镜像和代码快照、权重与冻结输入，使用相同功耗设置、BF16 和 R1 参数。基线与候选各完整预热一次，关闭 trace 后至少各测三次，交错对照；报告均值、样本标准差、秒/片、输出帧/秒、分阶段用时、GPU 峰值与主机锁页内存。若收益接近轮间波动，则增加轮数。[整片对照脚本](benchmark_dual.sh)
- 精确路径先比较改动层输出或逐窗 latent；VAE 回放比较全部解码 FP32 帧。完整请求检查 121 帧 RGB、时间戳、220 个 AAC 包与 MP4 SHA256。参考哈希为 `e46628b4268642d9a40cf326ff1ffa2dc27053d1af9a108eab6bb8fb79061fe4`。复核窗口交界和末尾 4 帧，并以第二次请求检查缓存隔离。[原始哈希清单](../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/artifact-sha256.txt)
- 第二至四档先比编码前 RGB 的 MAE、PSNR、最大误差及最差帧，再复核成品帧数、尺寸、帧时间戳和音轨包。检查运动区域连续帧误差、tile 边缘和第 32/33、60/61、88/89、116/117 帧交界（从 0 编号）。用固定 BF16 参考评价漂移，有配对高清真值时再对真值评价超分质量。采用前与业务冻结可接受的质量阈值，用留出片盲评运动闪烁、字幕和纹理。
- 同卡建基线后，第一档并行做 DiT 剖析与五窗 Decode 回放。第二档按热点试一个算子，第三档固定 DiT 单测网格，第四档按计算或搬运瓶颈选 FP8 或 INT8。每项通过后再组合，最终配置重跑完整请求。分别记录精确配置与各画质预算下最快配置的首片耗时、热态秒/片、显存和回退设置。
