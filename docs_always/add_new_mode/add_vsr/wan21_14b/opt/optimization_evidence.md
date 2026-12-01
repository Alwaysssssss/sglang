# Wan2.1 14B 自回归视频超分推理加速总览

**缩短整片延迟，优先优化 DiT；降低整片显存峰值，优先优化 VAE Encode 的输入帧驻留。** 在一张 L40S 上，121 帧 R1 热态基线为 712.40 秒/片。DiT、VAE Decode、VAE Encode 分别用去 523.10、113.24、58.63 秒，合计占 97.55%。三者各自缩短 10%，对应整片分别节省约 52.31、11.32、5.86 秒，前提是其他阶段用时固定。[原始性能报告](../dual_image_20261130.md)

**已落地的无损配置。** 在已融合 RoPE 的基线上，接入逐帧调制与门控残差融合、全局稀疏层前向索引和末窗 encoder 缓存释放。同卡 R1 热态由 **658.42 秒降至 602.85 秒（−8.44%）**，121 帧编码前 RGB 和最终 MP4 通过精确校验。[实现、镜像和整片对照](lossless_inference_20261130.md)

12 月 1 日版已接入单组编码简化、按窗口保留 CLIP 输入和串行分块解码的末窗释放。[当前实现和 VAE 对照](已实现的无损加速.md)

## 按目标选择实验

进一步核对源码和冻结张量后，新增了[六个可单独验证的实验](#deeper)。其中包括全局稀疏层的前向索引、条件投影权重的 PCIe 搬运、文本 padding 的等价折叠，以及对省去最后一个 DiT 步骤的五窗离线误差分析。

| 目标或资源 | 优先测什么 | 判断指标 |
| --- | --- | --- |
| 一张 L40S，降低单片延迟 | 以已融合 RoPE 的版本为基线，拆分真实 2K 层的 GEMM、注意力、重排和权重等待；独立回放 VAE | 热态秒/片、首写秒数、峰值显存、输出一致性 |
| 同一模型，优化编译与算子 | 在已有编译稀疏核之上，逐个试 FFN 子图、重复 block、固定地址图回放 | 首编成本、重编译数、热态净收益、回本片数。见[编译与部署引擎](#compile) |
| 多卡降低一片的延迟 | 先试拆出 VAE 或分发解码 tile，再按拓扑比较 DiT 层切分、张量并行或序列并行 | 每窗关键路径、通信暴露时间、GPU·秒/片。见[多卡并行](#parallel) |
| 多视频排队，提升吞吐 | 先建每卡一个 worker 的视频分片基线，再测同桶微批、PP 与副本组合 | 片/小时、每 GPU·秒的输出帧数、含排队的 P95。见[多卡并行](#parallel)和[服务与启动](#serving) |
| 显存或 PCIe 限制 | 减少 Encode 像素驻留；按等待时间选择缓存留卡、打包低比特权重或增加设备容量 | 分阶段峰值、主机锁页量、计算流等待复制的时间、是否能增大分块 |
| 可改画质或重训 | 固定 DiT 扫 VAE 网格；再分开试少步蒸馏、更小 student、减少 token 和时域冗余 | 同一画质预算下的延迟、最差窗、纹理和闪烁。见[算法与模型](#algorithm) |

下表按单卡输出要求列出已有证据。后文把源实现已有但待移植的能力、当前入口可调的参数和需要开发的实验分别注明；所有秒数均附测量范围。

| 输出要求 | 首选实验 | 目前能据以决策的证据 |
| --- | --- | --- |
| 一、逐字节无损 | 在 RoPE 基线上测逐帧调制、残差与索引构建；独立复测固定网格的 VAE 缓存预取 | 真实 2K RoPE 已逐位核对。固定网格解码已有三轮热态回放和一对完整成品对照 |
| 二、允许微小数值差异 | 对真实 2K 层调整 FFN 分块、稀疏注意力内核和投影融合 | FFN 和注意力的计算量均大，优先级由实测 GPU 时间和五窗误差决定 |
| 三、接受解码或采样带来的画面变化 | 固定 DiT，单独比较 960 与 1440 解码块 | 50 帧组合实验记录了速度、显存和编码前后画质，可据此设计 121 帧单变量实验 |
| 四、量化 | 若计算占优先试 FFN FP8，若权重等待占优先试打包 INT8 | 已核算真实矩阵和理论搬运量。Wan21 专用入口仍需适配，整片加速比有待测量 |

## 基线与计时口径

R1 固定 DMD student、teacher 合并底座、seed 42、BF16、三步 bridge Euler，以及 960 像素块长和 128 像素名义重叠的 VAE 解码。输入为 864×496、121 帧，生成画布 2560×1440，裁切交付 2508×1440、24 FPS。DiT 逐层卸载，预取深度 1，VAE 因果缓存卸载到 CPU。每个实现先完整预热一次，再连续测三次。计时从已加载的 worker 收到请求开始，覆盖读帧、超分、编码、音轨封装和返回。[基线配置与镜像](../dual_image_20261130.md)

| SGLang 阶段 | 调用/片 | 热态秒/片 | 占请求时间 |
| --- | ---: | ---: | ---: |
| Prepare，探测媒体并规划窗口 | 1 | 0.07 | 0.01% |
| Read，读帧并预处理 | 37 | 3.09 | 0.43% |
| Encode，连续 VAE 编码 | 37 | 58.63 | 8.23% |
| Condition，组装前缀、掩码与图文条件 | 5 | 2.65 | 0.37% |
| Denoise，三步 DiT | 5 | 523.10 | 73.43% |
| Decode，分块 VAE 解码 | 5 | 113.24 | 15.89% |
| Write，裁切、校色、转 RGB24 与写帧 | 5 | 7.33 | 1.03% |
| Finalize，关闭编码器并封装 | 1 | 3.67 | 0.51% |

阶段合计与整片约差 0.62 秒。同一张 GPU 4 上，原算法为 **703.80 ± 0.72 秒/片、35.7 GiB**，SGLang 为 **712.40 ± 0.67 秒/片、34.1 GiB**，两者四对成品逐字节一致。后续 `flow1` 在 GPU 5 上测得 **705.70 ± 4.74 秒/片、34.1 GiB**，四份成品也匹配冻结参考。卡号和测量时段均有变化，6.70 秒的均值差只能作历史参照。显存数字均为 PyTorch 峰值分配，整机容量规划还需记录 CUDA 预留及主机锁页内存。[R1 同卡对照](../dual_image_20261130.md) · [flow1 全片对照](../flow_optimization_20261130.md)

| 窗口 | 新解码 latent | 交付帧数 | 窗用时（秒） | DiT（秒） | Decode（秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首窗 | 9 | 33 | 149.55 | 104.70 | 29.13 |
| 第 2 窗 | 7 | 28 | 146.77 | 105.01 | 25.89 |
| 第 3 窗 | 7 | 28 | 144.63 | 103.80 | 26.39 |
| 第 4 窗 | 7 | 28 | 144.81 | 104.90 | 25.88 |
| 末窗 | 1 | 4 | 122.51 | 104.69 | 5.95 |

每片有 5 窗、15 次 DiT forward。首窗读 9 组，后四窗各复用 2 组、新读 7 组。37 个编码组包含 31 个真实组和 6 个末窗镜像组。末窗仅产出 3.31% 的帧，仍消耗约 17.20% 的整片时间，因为 DiT 需要处理完整九枚 latent。窗口用时按相邻写窗时刻作差，最后一窗之后还要封装。窗口记录中的 `condition_seconds` 涵盖准备本窗的部分工作，与八阶段表重复计入会高估开销。[逐窗成本推导](../inference_cost_analysis_20261130.md) · [窗口执行实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py)

## 第一档　无损优化

以同输入、同请求序号的 BF16 参考成品为验收对象。保留随机数顺序、两枚历史前缀、末窗镜像、因果缓存、稀疏掩码、融合顺序和 FFmpeg 参数。下面按证据区分已落地项和下一轮实验。

### DiT：先把算子实测接到整片上

`flow1` 已在 worker 加载后复用固定文本投影，每窗复用图像条件投影，并在同层同一步的 FFN 分块间共享图文 K/V。2K 配置下，每种 K/V 的投影组数由每片 3,000 降至 600。STA 的布局索引、池化分母及 K/V 排列也已有优化。若考虑再跨三步缓存图文 K/V，全量约需 601 MiB，而按真实形状只再节省块内线性运算的约 0.07%。只有时间线显示这些小投影仍占明显时间，才值得扩大缓存。[已落地的投影与布局优化](../flow_optimization_20261130.md) · [计算量推导](../inference_cost_analysis_20261130.md)

融合 Q/K RoPE 已完成整片对照。独占 L40S 上，真实形状为 `[1, 129600, 40, 128]`，采用模型加载路径的 FP32 角表，CUDA event 中位数由 **82.105 ms 降至 8.349 ms**，算子相对输入的显存峰值增量由 **6.18 降至 2.47 GiB**。Q、K 全部 BF16 元素逐位一致。按 600 次调用且每次命中该路径换算，独立算子的时间差约 **44.25 秒/片**。GPU 5 上的完整热态请求从 706.81 秒降至 662.39 秒，节省 44.42 秒；其中 DiT 节省 41.71 秒，两份 MP4 逐字节一致。QKV 合并或 stride 改动后也要复查命中条件。[RoPE 专项报告](../rope_optimization_20261130.md) · [真实 2K 原始计时](../../../../../output_results/vsr_wan21_14b/rope-fused-20261130/full.json)

逐层卸载先维持常驻 0 层、预取 1 层。在另一输入的首窗回放中，常驻 20 层将 CPU→GPU 搬运从 91.03 降到 60.94 GiB，但三步耗时从 100.56 增到 113.59 秒，DiT 峰值从 18.99 增到 34.04 GiB。增加重叠预取后为 101.68 秒。分别记录复制流用时与计算流等待权重的用时，仅后者构成可直接收回的延迟。[逐策略回放](../../../../../output_results/vsr_wan21_14b/dit-policy-r1-t4vNgc/measurements.jsonl)

### VAE Decode：固定网格，复用融合权重并预取缓存

`SGLANG_WAN21_VSR_DECODE_OPT` 在 11 月 30 日的对照中采用相同的 960/128 网格，运行 `none`、`blend` 和 `prefetch`。`blend` 复用融合权重和分母；`prefetch` 还在当前 tile 解码时搬入下一 tile 的缓存，并在末窗释放已用完的缓存。各配置从空缓存开始，连续处理同一组五窗 latent。所有热测的 121 帧解码浮点哈希均与基线一致。[开关语义](../wan21_14b_usage.md) · [五窗热态汇总](../../../../../output_results/vsr_wan21_14b/decode-replay-BOcXs6/summary.json)

| 独立五窗解码 | 热测次数 | 总用时中位数（秒） | 末窗中位数（秒） | 峰值分配（GiB） | 缓存双向搬运（GiB/片） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始解码 | 3 | 117.69 | 5.55 | 11.62 | 219.18 |
| 仅 blend | 2 | 124.50 | 6.45 | 11.64 | 219.18 |
| prefetch，含末窗释放 | 3 | 113.26 | 3.55 | 15.46 | 194.83 |

预取组合的热态解码中位数下降 **3.77%**，末窗下降 **35.94%**，代价是解码回放多占约 **3.84 GiB**。同卡另开两个新 worker 各走一次全流程，121 帧编码前 RGB 和两份 MP4 相互一致，全请求峰值为 34.15 与 34.18 GiB。这对 MP4 的哈希均以 `36ef8f` 开头，历史 R1 成品的哈希以 `e46628` 开头。两批运行采用的 x264 线程数不同，跨批比对应先对齐 CPU 绑定、编码器线程与编码前 RGB。两次请求的首窗时间差较大，且 worker 退出均因超时被回收。建议把预取作为首个无损候选，补同卡多轮完整请求以决定是否设为默认。若要归因，可先固定末窗处理测预取，再单测末窗释放。[完整请求对照](../../../../../output_results/vsr_wan21_14b/decode-e2e-TFIMdA/comparison.json) · [环境与退出记录](../wan21_14b_usage.md)

离线任务若仍有明显缓存等待，可试一次暂存两窗新 latent，让同一个 tile 连续解两窗后才回存。五窗按 `1+2+2` 排列时可保留首窗出帧时机，并在两个组内边界理论上再少搬 **97.41 GiB**。这是调度设计预算。实施时要保留每个 tile 的时间顺序、每像素累加顺序、每帧校色参考，并同时测额外 RGB 缓冲、取消后的资源回收与首写延迟。[跨窗方案推导](../inference_cost_analysis_20261130.md)

### VAE Encode、Condition 与媒体读写

- **Encode 峰值。** 两窗插桩的第二窗中，Read、Encode、DiT、Decode 峰值分别约为 14.59、34.14、19.14、15.71 GiB。每加一个新组，Encode 峰值约增 170.51 MiB，与一份四帧 FP32 像素存储 168.75 MiB 加一枚 BF16 latent 1.76 MiB 吻合。12 月 1 日版在 R1 仅为第 0、7、14、21、28 组复制所需的 CLIP 首帧有效像素，在 Condition 后释放，同时保留输出帧的校色统计。独立编码回放的峰值由 31.25 降到 30.01 GiB，五个 CLIP 输入逐位一致。[编码回放与 R0 兼容范围](已实现的无损加速.md)。[显存插桩](../../../../../output_results/vsr_wan21_14b/stage-memory-r1-dHk5ew/run.log) · [帧组管理](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py)
- **Prepare、Read、Write、Finalize。** 现有实现已复用读缓冲和音轨探测信息，CPU 回放中 37 组取帧从 2.448 降至 0.449 秒，单独封装从 0.406 降至 0.318 秒。多窗关闭 trace 时，上一窗 CPU 写帧可与下一窗准备重叠。继续优化前先拆出 RGB 排列、GPU→CPU、管道等待和编码器排空时间，同时保留写入顺序、音轨、错误传播及取消行为。[阶段衔接测量](../stage_handoff_20261130.md)
- **主机容量。** R1 每个 worker 记录约 30.09 GiB 的 DiT 权重锁页内存和 33.99 GiB 的 VAE 缓存锁页内存。增加层常驻、双缓冲或预取时，同报 GPU 峰值、主机 RSS 与锁页内存。提前释放张量也要复核卷积结果，当前 FP32 noise 的驻留期会影响 cuDNN 可用工作区。[R1 资源](../../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/native/benchmark_2.json) · [窗口生命周期](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py)

## 第二档　更换算子，允许经过验证的微小差异

固定原模型、采样步数、稀疏连接规则与 VAE 网格。2K 窗口经 patch 后有 `9×90×160=129600` 个视频 token，模型宽度 5120，FFN 宽度 13824。按一次乘加等于 2 FLOP，单层单次 forward 的 FFN、自注意力 Q/K/V/O、交叉注意力 Q/O、图文 K/V 投影分别约为 **36.69、27.18、13.59、0.081 TFLOP**。另算注意力 QK 和 AV，32 个局部 STA 层约为 **30.19 TFLOP/层**，8 个动态全局层约为 **34.31 TFLOP/层**。应在同一 2K 首窗和带前缀窗分别测 GEMM、注意力、布局转换及其等待时间。[形状与公式](../inference_cost_analysis_20261130.md)

| 候选 | 控制变量和试验 | 通过条件 |
| --- | --- | --- |
| FFN、交叉注意力分块 | 比较 `--infer-chunk-tokens` 的 14400、28800、43200，对应每窗 9、5、3 块。每一档都计入切分和拼接 | 整层更快，峰值可容纳，逐步 latent 与全片误差达标 |
| 稀疏注意力内核 | 在相同 mask 上调整 FlexAttention/Triton 的 kernel tile 或流水级数。局部层和全局层独立测 | 边界补齐、池化和动态 top-k 保留，并验证后续步的选块漂移 |
| 投影融合与编译 | 单独试 QKV 合并 GEMM，或按 block 编译调制、归一化、残差与 FFN 逐元素运算 | 将新增权重搬运、编译、重编译、布局转换计入，并复核 RoPE 快路径 |
| VAE 卷积 | 若 profiler 显示卷积主导，在相同 tile、因果缓存及 BF16 输入下比较算法或布局 | 检查首组、有历史缓存的后续组、跨窗接缝及重复请求 |

分块参数已有 CLI 入口。通用 `attention_backend` 和 `enable_torch_compile` 会被 Wan21 pipeline 拒绝，新后端和块级编译需接入专用路径。保留原算子作回退，先从冻结层输入定位差异，再验证五窗自回归是否放大差异。[Wan21 入口约束](../../../../../python/sglang/multimodal_gen/runtime/pipelines/wan21_vsr_pipeline.py) · [稀疏注意力实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sparse_attn.py)

### 在真实张量上验证算子替换


- **自注意力。** 当前 L40S 的局部 STA 选择 Triton，`VSR_FLEX_KERNEL_OPTIONS` 已可试 `BLOCK_M`、`BLOCK_N`、流水级数。该环境变量同时传到动态全局注意力；若要不同配置需拆开测或适配。单独统计排列与逆排列、池化、mask 构造、attention 核。全局层可尝试融合 band 排列与块均值归约，按 query 块分段计算 FP32 打分和 top-k，减少分数/索引写回；保持强制包含自身块、选块次序、有效边界和填充。记录每头选块差异、末窗误差和额外排序成本。[PyTorch 2.11 FlexAttention](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html)
- **交叉注意力与线性层。** QKV 合并可复用已有 `fused_projections` 分支，合并权重在模型加载时完成，检查卸载时是否重复保存原权重、是否破坏 RoPE 快路径。图像与文本分支原本分别 softmax 后相加，可以分组发射或复用 Q 的读取；直接合并序列后做一次 softmax 会改变模型。FFN 是 GELU-approximate，两次 GEMM 可分别测试 cuBLASLt 或 Inductor/Triton，先测第一层投影 epilogue 融合 GELU，再测 FP32 归一化、调制、残差与 BF16 写回融合。按 `transformer_wan.py` 冻结中间舍入点，统计端到端搬运、拼接和 GEMM 用时。
- **VAE。** 先分开计时因果 Conv3d、pad/拼接历史、空间 attention 和上采样。对占比高的卷积组试 `channels_last_3d`、固定 tile 的 cuDNN 选核和复用工作区，把输入/输出的布局转换算进去；对 cache 拼接热点试预分配带历史槽的连续缓冲。分别回放首个 latent、带历史的组与末组，再看完整窗口的接缝和峰值。[VAE 网络](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/autoencoder_kl_wan.py) · [流式 VAE](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py)

<a id="compile"></a>

## torch.compile、CUDA Graph 与部署引擎

| 候选及状态 | Wan21 实验切入点 | 看什么 |
| --- | --- | --- |
| 区域编译（需适配） | 40 层共用结构，先编译 FFN、调制与残差的纯张量子函数，再比较同类 `block.forward` 的区域编译。保留模块外的层卸载 hook、读写和取消检查。当前 `sparse_attn.py` 已编译 FlexAttention 和局部 mask 构建，以这条路径作基线；2K 强制全局 eager 会有稠密注意力显存风险。 | 同一卡依次比当前 BF16、Inductor `default`、`max-autotune-no-cudagraphs`。在冻结输入、权重驻留方式相同的条件下，记录图断点、实际进入编译核的范围、重编译数、整层/片延迟。[区域编译](https://docs.pytorch.org/tutorials/recipes/regional_compilation.html) · [PyTorch 2.11 编译模式](https://docs.pytorch.org/docs/2.11/generated/torch.compile.html) |
| 形状专门化与编译缓存（需适配块级编译） | 对热门画布、局部/全局层、完整 FFN 块/尾块和 VAE 首组/有历史缓存的组分别预热；从日志确定实际图数，稀有形状再比动态编译。按镜像、GPU、形状和内核配置复用 Inductor/Triton 缓存。 | 分开报告空编译缓存首片、重启后有磁盘缓存首片、热 worker 连续请求。用 `TORCH_LOGS="graph_breaks,recompiles"` 定位意外回退。估算收支平衡片数 = 额外冷启动秒数 / 每片热态净节省秒数，分母须为正。[编译缓存](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_configuration_tutorial.html) |
| CUDA Graph（需适配） | 仅在 profiler 显示 CPU 发射间隙后，选固定形状、固定输入/输出和权重地址的小子图测试；例如常驻 FFN 或复用固定 staging 槽的 FFN。逐层卸载会重绑参数 storage，回放时必须明确是哪一槽的权重并等待拷贝事件。 | 与相同 Inductor 策略且关闭图回放的版本比，记录捕获时间、每个形状的图内存池、重放是否读到本层权重、第二次请求和取消后的正确性。[PyTorch CUDA Graph 约束](https://docs.pytorch.org/docs/2.11/notes/cuda.html#cuda-graphs) |
| Torch-TensorRT / AOT（需开发） | 固定分辨率先导出 FFN 或 VAE 单个无状态卷积子模块，缓存作为显式张量传入传出。用目标 GPU 构建，明确输入 shape profile。对生产中常用图也可试 `torch.export` 加 AOTInductor，测量冷启动时间与部署工件大小。 | 查实际覆盖率、PyTorch 回退段、布局转换、构建时间及工作区。动态稀疏选块与 VAE 逐 tile 的 CPU 状态保留现实现；若引擎要接管注意力则需逐一实现并核对该 mask 的语义。[Torch-TensorRT 分段](https://docs.pytorch.org/TensorRT/user_guide/compilation/unsupported_ops.html) · [TensorRT 形状](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-dynamic-shapes.html) |

原仓库 `wan21/speedup.py` 中有块级编译和训练用 tensorwise FP8 的参考实现。SGLang 的 `model.py` 留有对同名本地模块的条件导入，目前这个包没有 `speedup.py`，`config.py` 未透传相应选项，公开 pipeline 也拒绝通用的编译与量化设置。源脚本注释中的 H100 单层训练数字含反向。源入口提供 `--compile_blocks`、`--warmup_buckets`、`--compile_cache_dir` 和 `--fp8_linears`；迁移时先用指定 student、L40S 与相同卸载配置在源入口做推理对照。[源编译与 FP8 实现](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/wan21/speedup.py) · [源入口](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/scripts_wan21/infer_sr_ar.py) · [Wan21 加载器](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py)

## 第三档　改变 VAE 解码网格或采样，接受画面变化

### 先单独测试解码块大小

在 2560×1440 画布上，tile 起点按轴贴边、均匀分配。名义 overlap=128 时，960 方块实际需要 2×3 块，纵横重叠分别为 480、160 像素；1440 方块只需 1×2 块，横向重叠 320 像素。31 个新 latent 的 tile 级 decoder 调用由 186 降到 62，空间卷积覆盖面积下降 25%，而 VAE 中间空间注意力的 QK 配对数增加约 69%。网格改变了可见上下文与边界融合，所以应对同一组 DiT 输出独立回放。[网格、覆盖面积与配对数推导](../inference_cost_analysis_20261130.md)

| 同卡 50 帧、两窗组合实验 | Decode 秒 | Decode 峰值 GiB | DiT 秒 | 请求秒 |
| --- | ---: | ---: | ---: | ---: |
| tile 960，DiT 常驻 0 层 | 57.60 | 15.83 | 220.77 | 325.13 |
| tile 1440，DiT 常驻 20 层 | 42.78 | 28.10 | 225.83 | 315.76 |

这两次运行同时改变了 DiT 常驻层数，且计时包含采集原始 RGB 的 I/O。二者各一次，只能支持“优先测试 1440”这个决定。正式对照固定 DiT、编码器、overlap 和五窗 latent，仅修改 `--vae-tile 960` 或 `--vae-tile 1440`。现有独立回放脚本固定 960/128，改网格时需扩展参数和误差比较，或经整片 CLI 测量。若 1440 的峰值过高，可再开发 784×1344 矩形块，2×2 共四块，理论覆盖画布 1.143 倍，需重点验四块交点。[两窗组合数据](../../../../../output_results/vsr_wan21_14b/stage-budget-r1-mPPmM4/comparison.json) · [解码回放脚本](../benchmark_decode_replay.py)

| 同一对 50 帧视频的比较位置 | RGB MAE（0–255） | PSNR | 最大通道差 |
| --- | ---: | ---: | ---: |
| 裁切、校色、取整后的编码前 RGB24 | 0.185 | 54.93 dB | 26 |
| 最终 MP4 经 FFmpeg 解码后的 RGB24 | 1.351 | 42.34 dB | 24 |

成品解码后，7.52% 的通道样本绝对差至少为 4，平均误差最大的第 49 帧（从 0 编号）MAE 为 1.580。两套网格起止线附近 ±16 像素的带内 MAE 为 1.308，带外为 1.356。验收要看整帧、运动纹理和跨窗连续性。编码前数据用于定位解码器差异，成品数据反映用户收到的画面；有配对高清真值时再评估实际恢复质量。[历史编码前统计](../../../../../output_results/vsr_wan21_14b/stage-budget-r1-mPPmM4/comparison.json) · [成品逐帧复核](../../../../../output_results/vsr_wan21_14b/tile-quality-review-ceEdIn/decoded.json)

### 需要更大收益时再改采样配方

当前 student 固定 33 帧窗口、两枚历史前缀、三步 Euler 和 bridge 网格 `[1, 0.5, 0.25, 0]`。两步 student 若各步等时，可少做 5 次 forward，旧 R1 对应约 **174 秒/片的理论预算**。采用前需独立配方验证或重新蒸馏。缩短镜像末窗、降低稀疏 top-k 保留比例也应各自做单变量实验，重点检查末尾四帧、运动连续性和细节退化。[配方校验](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/config.py)

## 第四档　量化

在合并 teacher 底座与 student LoRA 后转换目标层，沿用通过验收的 VAE 网格、精度与三步配置。先试 FFN 两个大矩阵，约占块内线性投影 FLOP 的 **47.32%**。再加 self-attention Q/K/V/O 与 cross-attention Q/O，可覆盖 **99.90% 的块内线性 FLOP** 和 **74.03% 的块内线性权重**。计算占比的分母仅为块内线性投影 FLOP。各类注意力矩阵乘法、VAE 和数据搬运仍需在整片中计时。[量化覆盖推导](../inference_cost_analysis_20261130.md)

| 方案 | 何时值得做 | 最小实验与验收重点 |
| --- | --- | --- |
| FP8 W8A8 | GPU 时间集中在大线性层 GEMM | 真实 14400、28800 行输入先跑 FFN；核对命中低精度内核、累加类型与动态缩放费用。若需编译，增加相同编译配置的 BF16 对照 |
| INT8 W8A16 | 计算流等待 CPU→GPU 权重 | 主机提前打包权重和 scale，保持常驻层数相同。BF16→8 bit 每完整遍历 FFN 理论少传 5.27 GiB，覆盖上述八类投影约少传 11.13 GiB；实测 H2D、反量化和暴露等待 |
| INT4 W4A16 | INT8 后仍受容量或总线限制 | 在一层验证打包内核、分组 scale、临时工作区和画质，逐类扩展，敏感层回退至 INT8 或 BF16 |

当前 Wan21 入口校验 BF16 DiT/VAE、FP32 CLIP，拒绝通用 `transformer_quantization`。需给专用加载器和逐层卸载器接入相同的打包权重、scale 与回退配置。首轮保留原精度的 VAE、CLIP、T5、图文 K/V、归一化、softmax、top-k 打分与 Euler 更新。校准覆盖三步、首窗、带前缀窗和末窗，素材覆盖暗部、文字、高频纹理与运动，质量验收另用独立留出片。[模型加载约束](../../../../../python/sglang/multimodal_gen/runtime/pipelines/wan21_vsr_pipeline.py) · [逐层卸载实现](../../../../../python/sglang/multimodal_gen/runtime/utils/layerwise_offload.py)

### 选择量化内核与校准策略

- **区分低精度计算与传输压缩。** 动态 INT8 W8A8 可以降低矩阵计算成本；W8A16 主要减少权重体积。源 FP8 包装在前向中转换权重，要减少 PCIe 流量则须在主机端存储打包格式。用 profiler 查 sm89 上实际运行的 GEMM，包含 scale 计算、反量化、布局转换及回退内核的时间。[源 FP8 实现](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/wan21/speedup.py) · [torchao 推理量化](https://docs.pytorch.org/ao/stable/workflows/inference.html)
- **选缩放粒度与校准方法。** 先比较按 tensor 动态 scale 与离线校准的静态 scale；目标内核支持时再试每通道、每行或分组 scale。记录三步各自的溢出、最差层误差和全局选块变化。PTQ 超出画质预算时，先回退敏感层，再决定是否量化感知微调。W4A16 另测不同 group size，把节约的显存用于增加常驻层后重测等待时间。
- **单独评估注意力和缓存的低精度。** 对注意力占优的层，可保留原精度的选块及 softmax，分别试低精度 QK 或 AV。对 VAE 缓存复制占优的窗口，可试按通道压缩后传输、使用前恢复。后者会把误差带入因果状态，要回放完整五窗测往返压缩用时与误差累积。两项均需开发适配。
- **稀疏权重。** 若硬件及算子支持 2:4 结构化稀疏，可从 FFN 单矩阵做剪枝、微调和打包，确认实际选中稀疏矩阵核，再测其与低比特量化的组合收益。[NVIDIA 结构化稀疏](https://docs.nvidia.com/deeplearning/tensorrt/11.4.1/inference-library/data-formats-tensors.html)

按 `净省时间 = 原关键路径中可加速的时间 × (1 − 1/核加速比) − 新增关键路径开销` 估算工程价值。例如整片要比 712.40 秒缩短 10%，即使候选核快一倍且没有新增开销，也须覆盖至少 **142.48 秒**的原关键路径。应用时以 profiler 测得的秒数代入。[收益预算](../inference_cost_analysis_20261130.md)

## 流程、缓存与数据搬运

**一个可利用的并行点在 Denoise 结束时。** 此时下一窗所需的两枚 HQ latent 已写入 `history`。上一窗的 Decode、校色和编码可以排在另一设备上；下一组 LQ 的读取和因果编码也只依赖输入流。当前八阶段在同一请求内按窗串行执行 GPU 工作，已用线程重叠部分 CPU 写帧。设计流水线时，LQ encoder、各 tile 的 decoder、HQ 历史和输出写入各自保持时间顺序。[窗口状态与调度](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py) · [八阶段调用链](../eight_stages.md)

| 可尝试的改动 | 实验边界与成本 |
| --- | --- |
| **异步阶段交接**。用有界双缓冲预读下一组 LQ，在 pinned buffer 和独立 stream 上 H2D；输出 RGB24 异步 D2H、完成事件交给 writer | 从深度 1 开始，验证缓冲复用时机、慢编码器背压、取消和 EOF。单卡 VAE 与 DiT 都可能占满设备，先测实际可隐藏的空闲区间 |
| **减少全卡同步与分配**。当前每个去噪步前后调用 `RequestState.sync()`，Decode 还会 `release_all()` 和 `empty_cache()`。试用 CUDA event 延迟读计时、仅在真实依赖处等事件；按显存水位回收或复用 scratch buffer | 对比时间线的 CPU 空洞、设备等待、分配重试及 cuDNN 工作区。在进度、异常、取消和请求结束处验证完成语义，固定 R1/R0 各自参考 |
| **按窗和按形状复用**。同窗三步固定的 mask、条件通道和时间表可缓存；预分配 36 通道输入缓冲，只更新 noisy latent 区。按生成网格缓存 RoPE 表或索引，按步值与前缀模式缓存时间嵌入 | 先查每份张量的实际重复构造时间、缓存体积及生命周期。图文投影已有部分复用；self-attention 的输入随步变化，动态全局块选择也依赖当前 Q/K。[模型输入](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py) · [DiT 前后处理](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py) |
| **按阶段制定显存预算**。分别测权重常驻层数、预取深度、VAE 缓存全留卡/部分热 tile 留卡、主机缓冲复用；显存富余时再扩大 FFN chunk 或解码块 | 当前支持逐层卸载和 VAE cache 的 CPU/留卡策略；部分 tile 留卡需开发。以整片最高峰和计算流等待决定取舍。换大显存卡时先测相同 BF16 配置，再独立测权重全驻留，区分算力、带宽和免卸载收益。[加载与卸载实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py) · [流式缓存](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py) |
| **短片优先出帧与长片离线流水**。试按较小的 latent 组解码并尽早写出，或离线批量暂存 latent、按 tile 连续解多个窗 | 前者关注首个有效编码帧和首个可播放片段，后者关注片/小时和缓存搬运。固定因果状态、融合顺序、音画时间戳，记录额外内存、临时盘及编码排空时间 |
| **媒体 I/O**。按 profiler 结果选择并行预读、融合 resize/pad/归一化、融合裁切/校色/取整/排布、调整 x264 线程或 preset。批量处理再试 NVDEC→GPU 预处理及 GPU 色彩转换→NVENC | 分开测读盘/软解、复制、编码和 mux。更换解码色彩转换需比对矩阵、range 和 RGB 像素；更换编码器或 preset 需另验码率、观感、帧时间戳和音轨。R1 的 Read+Write+Finalize 仅约 14 秒/片，批量时 CPU 饱和可改变优先级。[媒体实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/video_io_ffmpeg.py) · [NVIDIA Video Codec SDK](https://developer.nvidia.com/video-codec-sdk) |

<a id="parallel"></a>

## 多卡并行与调度

当前 SGLang Wan21 pipeline 在加载时要求 GPU、TP、SP、DP、Ring、Ulysses 的度数为 1，并持有单请求锁。已有单卡服务可通过外部路由组成独立副本。原算法入口已有视频级 DP 和按连续 block 切分的 PP；其实现和启动参数可用作移植参照。源仓库的 `launch_pp4_dp2.sh` 使用另一个 student 和独立 home GPU，比较时应换回本项目的 v4 权重、固定输入和 R1 配置。[当前入口](../../../../../python/sglang/multimodal_gen/runtime/pipelines/wan21_vsr_pipeline.py) · [原算法入口](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/scripts_wan21/infer_sr_ar.py) · [源部署脚本](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/launch_pp4_dp2.sh)

| 切分维度和适用目标 | Wan21 如何实现 | 首个实验及主要风险 |
| --- | --- | --- |
| 视频级 DP，队列吞吐 | 一卡一个已加载的完整 worker，每片只路由一次。用窗口数和生成画布估算代价，把下一片分给预计最早空闲的副本 | 1/2/4 卡用同一批长短片测 makespan 和 P95。复制模型与锁页缓存的主机开销、同时加载和 PCIe 竞争会限制扩展 |
| 阶段并行，单片跨窗或多片流水 | A 卡专跑 DiT，B 卡常驻 VAE/CLIP；传 LQ latent、条件及新增 HQ latent，B 卡保留连续 VAE 状态。本窗 DiT 可与下一窗 LQ Encode、上一窗 Decode 重叠 | 先测两卡真实 payload 和阶段时间线。旧 R1 中即使完全隐藏 Encode+Decode，按其余阶段原速串行也只节省 171.87 秒；DiT 驻留带来的收益另测。B 卡读写与缓存会争用显存 |
| 空间 tile 并行，缩短固定网格 Decode | 960 网格的六个 tile 分给两卡，每个 tile 跨窗固定归属，各卡维护私有因果缓存；回传浮点结果，在同一卡按原 raster 顺序加权融合 | 先回放五窗，单独计 tile 计算、回传、峰值和融合。单卡也可试把独立 tile 组成小 batch，需适配各 tile cache，检查 batch 改变卷积选核的数值差异 |
| 层流水 PP，权重驻留与多片吞吐 | 40 个 DiT block 分段常驻，各段经 P2P 交接 hidden state、条件和 timestep 投影。用独立视频填流水；按实际 STA/全局层成本和 home 卡负载调分层比例 | 两卡从均分起，分别测单片与填满流水的多片。仅一个 BF16 hidden 张量就是 `129600×5120×2 ≈ 1.24 GiB`，每个段边界每片经过 15 次。量通信和流水空泡；单片三步有先后依赖。[源 PipelineDiT](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/wan21/pipeline_parallel.py) |
| 张量并行 TP，单窗延迟或权重容量 | Q/K/V 按头、FFN 上投影按输出通道切分，输出投影、FFN 下投影按输入通道切分并规约；Q/K 的 RMSNorm 覆盖完整 heads×head_dim，切头后须跨分片规约平方和或在切分前完成归一化；输出 bias 只加一次 | 从 TP=2 的一层开始，记录大激活规约和 BF16 舍入误差。40 个 heads 可均分给 2/4/8 卡，端到端效率取决于每层集合通信。[PyTorch 张量并行](https://docs.pytorch.org/docs/2.11/distributed.tensor.parallel.html) |
| 序列/上下文并行 SP，长序列延迟与激活容量 | Ulysses 在 token 与 head 分片间 all-to-all，每个本地 head 可看到完整序列；Ring 或空间域切分让本地 Q 与其他 rank 的 K/V 交换。FFN 可按 token 本地执行 | 先做两卡单层。为 STA 保留跨帧邻域、全局池化和边缘补齐；为全局层保留跨卡块均值和每个 head 的全域 top-k。Ring 跳过无关块时仍须正确合并 softmax。比较通信字节、显存和整层时间。[Ulysses](https://arxiv.org/abs/2309.14509) · [Ring Attention](https://arxiv.org/abs/2310.01889) |
| 混合并行与批处理，规模吞吐 | 卡内或高速互连组用 TP/SP/PP，组间用 DP；同桶、同阶段的独立视频可组成 DiT 微批，摊薄每次权重搬运 | 用相同 GPU 总数对比纯 DP、分组和微批。当前 session 及 RNG 按单请求组织，需独立维护 seed、历史、VAE cache、取消及输出路由；先以 B=2 查峰值和每片一致性。[xDiT 并行设计](https://arxiv.org/abs/2411.01738) |

三步采样是串行依赖，五个 HQ 窗口也通过前缀相连。若把时间窗独立分给多卡，需要重设历史、拼接或进行推测/纠正，应进入画质实验。当前 guidance scale 为 1，每步只有一次 DiT，无第二条 CFG 分支可分卡。多机先测节点间视频分片，再根据节点内 P2P、PCIe/NUMA 拓扑和目标大小的 all-reduce/all-to-all 带宽决定组内切法。每个配置分别报独占单片延迟、饱和吞吐、每片占用的 GPU·秒和主机内存。[固定配方](../requirements.md) · [NCCL Tests](https://github.com/NVIDIA/nccl-tests)

<a id="serving"></a>

## 启动、服务与硬件利用率

| 场景 | 候选与验收 |
| --- | --- |
| 新 worker 首片 | 离线合并 teacher 底座、student LoRA 和完整训练参数张量，保留原 FP32 合并与舍入顺序。把固定 prompt 的 T5 输出持久化，按模型、tokenizer、prompt、预处理版本和 dtype 校验；部署时比较权重、embedding 与首窗。已有 worker 内复用只节约热态重复工作。另测本地 SSD 权重缓存、分片并行读取及多 worker 错峰启动，记录首次加载峰值 RSS 和 ready 时间。[模型初始化](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py) |
| 重复任务与离线回放 | 相同素材反复试采样时复用冻结的 LQ latent、CLIP、校色统计；反复试解码器或编码器时复用最终 HQ latent。键包含输入内容、时间裁取、输出尺寸/桶、模型和预处理；HQ 再加 seed、采样和数值配置。评估命中率、存取成本及容量；直接返回成品的命中请求单列统计。[现有解码回放入口](../benchmark_decode_replay.py) |
| 混合长度、分辨率与并发 | 常驻长生命周期 worker，按桶路由以复用 compiled graph 和静态计划；离线队列按窗数均衡，在线队列限制等同桶微批的时间。长短片混合压测，分开记录排队、首帧、服务时长、P50/P95、显存及取消后恢复 |
| 机器与软件栈 | 按 GPU/PCIe 所在 NUMA 节点绑定 CPU 线程和 pinned 内存，给 FFmpeg 留 CPU 核；监测 GPU 时钟、功耗/温控、SM 与显存带宽、存储和总线竞争。换卡或升级 torch/Triton/cuDNN 后重新验证所选内核和低精度支持，保留相同权重与输入的机器间基线。[已验证环境](../env.md) · [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) |

<a id="algorithm"></a>

## 算法与模型层面的进一步减算

以下是改变计算图或训练配方的研究方向。成本预算来自当前 student 的执行次数，画质需要在独立素材上验证。[本模型配方](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/config.py)

| 减少哪部分工作 | 最小可判定实验 |
| --- | --- |
| 减少步数或按难度分配步数 | 对一/二步重新蒸馏 student，或训练按噪声步、窗内运动和细节置信度提前结束的策略。先固定三步参考比较同窗，再全片检查误差沿历史传播。两步预算见第三档。[DMD 原论文](https://arxiv.org/abs/2311.18828) |
| 减少每步的层数、宽度或 token 数 | 蒸馏更窄/更浅的 DiT、结构化剪 FFN 通道或 head，并导出真实更小的矩阵；试低分辨率主干加轻量高分辨率细化，或在中间层合并相似 token 后恢复网格。保持 2K 交付尺寸，重点看文字与纹理。普通稠密 GEMM 上置零权重通常仍执行原形状 |
| 减少注意力连接 | 分开扫局部 tile 邻域、池化尺度、全局层频率和 keep 比例；先记录实际访问块数、选块开销与整层耗时，再考虑稀疏感知微调。缩小邻域可能损失跨帧跟踪和远距离一致性。[Wan21 mask 与选块](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sparse_attn.py) · [Sliding Tile Attention](https://arxiv.org/abs/2502.04507) |
| 近似复用跨步特征或残差 | 类 TeaCache 的方法按步间变化跳过部分 block，或复用上一迭代的中间结果。三步只有两个相邻步间隔，先冻结单个中间步、少量层实测可跳比例及预测误差；跨窗清理状态。固定文本、同窗条件等精确缓存已有独立基线。[TeaCache 作者实现](https://github.com/ali-vilab/TeaCache) |
| 减少时域重复与末窗填充 | 为短尾部训练/验证变长窗口或短窗专用 student；试改变前缀长度、窗跨度，或按镜头切点重置后并行处理。静态区域可测试运动补偿、关键帧重建与遮挡处回退。镜像尾组参与因果编码，末窗注意力可见填充 token，直接去掉会改变有效帧。分别评估尾帧、切镜、遮挡、快运动和慢速闪烁 |
| 降低 VAE 成本 | 用同一批 HQ latent 蒸馏轻量 decoder，只替换解码端即可回放评估；若改 encoder、时空压缩率或 latent 定义，同时验证与 DiT 输入分布、位置编码及时间前缀协议的兼容性，必要时联合训练 |

<a id="deeper"></a>

## 从实际张量和消费者依赖得到的六个实验

### 1. 全局稀疏层只构造前向需要的索引

每五层的首层会重新选择全局块，整片共 `8 层 × 15 次 forward = 120` 次。2K 下每个 head 有 1,013 个 query 块，每行选 101 个 KV 块。当前代码先将已排序的 `[1,40,1013,101]` 索引复制到 `[1,40,1013,1013]`，再调用 `BlockMask.from_kv_blocks`。PyTorch 2.11 默认会从中转置出反向所用的 Q 索引。保留块选择、分数、顺序及实际序列长度，只改变建表方式，即可独立试两项改动。[当前全局层](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sparse_attn.py) · [PyTorch 2.11 BlockMask 源码](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/nn/attention/flex_attention.py)

1. 仍传满宽 KV 表，仅在纯推理中显式传 `compute_q_blocks=False`。
2. 在第一项基础上直接传已有的紧凑 int32 索引，保留 `counts` 及 `seq_lengths=(129600,129600)`。满宽和紧凑 KV 表分别为 156.58 与 15.61 MiB；后一份已由 top-k 产生。特别核对最后一个半满块和每行必含的自身块。

在 L40S 6、torch 2.11.0+cu128 上，使用真实 BF16 形状 `[1,40,129600,128]`、固定随机 Q/K/V 和合法的合成选块，回放当前使用的动态编译 FlexAttention。各模式预热后交错五轮，以 CUDA event 计时。下表的合计取每轮建表与注意力用时之和的中位数；建表峰值为已有输入和紧凑索引基础上的新增 PyTorch 分配。实验范围从已有 top-k 结果开始，未包含选块、重排或投影。[测试脚本](bench_global_mask.py) · [五轮原始记录](global_mask_l40s.json)

| 2K 全局层输入，三种表示 | 建表中位 ms | 建表+注意力中位 ms | 建表峰值增量 GiB | BF16 输出对原表 |
| --- | ---: | ---: | ---: | --- |
| 默认反向索引，满宽表 | 13.357 | 176.02 | 1.720 | 参考 |
| 只构造前向索引，满宽表 | 0.396 | **163.79** | 0.153 | 逐位一致 |
| 只构造前向索引，紧凑表 | **0.036** | 172.25 | **0.000** | 逐位一致 |

**当前实现已采用满宽前向表。** 在这组合成输入上，它的建表与注意力合计最快。按 120 次等价调用外推，预算约 **1.47 秒/片**；对显存更紧的配置，紧凑表可进一步释放建表工作区。满宽表随本轮组合通过了整片校验；紧凑表仍需在真实 Q/K 的选块分布上单测。

### 2. 将图文 K/V 权重从逐层卸载的传输包里拆出

前文的 **0.07%** 估算对应图文 K/V 投影可少做的线性运算。另一笔成本来自权重：每层文本 K/V 和图像 K/V 各有两个 `5120×5120` 矩阵。按 BF16、40 层计算，文本和图像各占 **3.90625 GiB**。卸载器按层与 dtype 合并搬运权重；即使缓存了投影输出，原传输包仍可能包含这四个矩阵。[交叉注意力投影](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py) · [卸载器分包实现](../../../../../python/sglang/multimodal_gen/runtime/utils/layerwise_offload.py)

加载 worker 时为固定 prompt 算好各层文本 K/V；图像 K/V 在每窗首次经过该层时计算并保留至第三步结束。把两类权重单独分包，文本包移出热请求路径，图像包每窗只搬一次。按常驻 0 层、每步恰好遍历一次、不计 bias 和预取重载的理想模型，热态少传 `15 × 3.90625 + (15 − 5) × 3.90625 = 97.66 GiB/片`。全长图文 K/V 若都留卡，另需约 601 MiB；保存在 CPU 则要计返回 GPU 的流量。先做三组对照：原包、仅复用 K/V、复用且拆包。记录计数器的实际 H2D 字节、计算流等待和秒/片；若等待原已被计算覆盖，主要价值是释放共享总线带宽。[原窗口卸载测量](../../../../../output_results/vsr_wan21_14b/dit-policy-r1-t4vNgc/measurements.jsonl)

### 3. 折叠 437 个相同的文本 padding，并保留它们的 softmax 权重

用 student 配方里的实际 prompt 和本地 tokenizer 在 CPU 上核对，512 个文本位置中 **75 个有效，437 个补零**。零补在 T5 输出之后；随后的逐 token 文本投影、K/V 映射和 K 归一化对这些位置使用相同参数。各层 padding 的 K/V 因而在数学上相同，即使线性层带 bias，它们也可以有共同的非零值。设缩放后的共同 logit 为 `s`，则 437 项在分母贡献 `437 × exp(s)`，在分子贡献同一权重乘以共同的 V。保留一个代表，并在该代表的缩放后 logit 加 `ln(437)` 即可。图像仍单独做 softmax。[补零实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py) · [图文投影与注意力](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py) · [实际 student 配方](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/ckpts/dmd_v4_euler_step300/train_args.json)

文本 K/V 长度可由 **512 降到 76**，加上 257 个图像位置，图文两分支合计的 QK/AV 配对数减少 **56.70%**。分母只含交叉注意力配对。用 32 个随机 16 维 query、seed 42、FP64 做代数对照，最大输出差为 `1.91e−14`。落地时先在每层检查真实投影后的 padding 行是否逐位相同，再对比支持该偏置的融合核与原 SDPA 的整层时间、逐步误差和成品。还需把 `_cross_kv` 中按末尾固定 512 行切图文的逻辑改成显式长度，且覆盖无 padding 时走原路径。若与上一项组合，文本 K/V 缓存可从 400 降至 **59.38 MiB**。

### 4. 最后一窗编码完毕即可丢弃 LQ encoder 因果状态

`condition()` 当前每窗调用 `lq_stream.park()`。在最后一个镜像组编码完毕后，后续只读已经生成的 LQ latent 和 CLIP 首帧；最后一窗仍需执行全部镜像组的编码，但该窗新写入的 **encoder cache 再无消费者**。冻结 R1 首窗的两路 cache 合计 36,500,889,600 字节，同网格独立回放的首窗 decoder cache 首次回存 26,149,478,400 字节。两者相减对应 encoder 状态约 **9.64 GiB**；在末窗缓存形状相同时，可省一次这个量级的 D2H 以及 `park()` 的流同步。已有 decoder 末窗释放与此项可独立验证。[请求生命周期](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py) · [VAE 缓存搬运](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py) · [整片资源](../../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/native/benchmark_2.json) · [解码回放字节计数](../../../../../output_results/vsr_wan21_14b/decode-replay-BOcXs6/final-record.json)

当前实现已跳过末次回存，后续可单测末组因果卷积是否可跳过**写下一组用的**历史切片和 clone。最后一次卷积仍须读取上一组历史。用单窗、五窗和取消后的重复请求比较所有 LQ latent、VAE 输出及峰值；提前释放显存可能改变后续 cuDNN 工作区选择。

### 5. 利用连续四层 STA 的共同布局，优先于缓存首层前缀

当前每个局部层用 `index_select` 分别重排 Q、K、V，再把输出逆排回 frame-major。每个 2K BF16 张量约 1.236 GiB，每片有 480 次局部层调用。仅按真实 token、四个张量各读写一次计，逻辑读写规模为 **4.63 TiB/片**。这个数不含补齐、池化和缓存命中，也不等于可节省的显存总线流量。配方把四个相邻局部层放在同两个全局层边界之间，可试让 residual、QKV 投影、交叉注意力和 FFN 在这四层中使用同一个 tile 顺序，只在组边界换序。[STA 排列与层类型](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sparse_attn.py) · [逐帧调制与 FFN 分块](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py)

先回放四个连续 block。让每帧的真实行保持同组，RoPE 使用原空间坐标，池化读取原来的 10×10 区域；检查补齐行不会进入池化或后续注意力。若整条残差都按补齐后的 96×160 网格执行，GEMM 比 90×160 多算 **6.67%** 的行。应实测紧凑布局、补齐布局两种实现的四层总耗时，计入进出布局、分块、峰值与 RoPE 命中率。

另一个边界是固定前缀。同窗三步的前缀在第一层 self-attention 混入新帧前可以复用；此后各层的前缀隐藏态已依赖当前步。在最后一层则可以反过来裁掉没有消费者的输出行：先保留完整 self-attention，只裁最后一层的 cross-attention、FFN 和输出头。该片最多省下后四窗每步两行前缀以及末窗最后一步六行镜像，共 **30/135 个 latent 帧行**，且仅作用于最后一层对应的算子。即使局部比例可观，收益范围也明显小于四层布局方案。[前缀回填与解码范围](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py)

### 6. 用冻结的真实速度场筛选少步近似，先试仅改最后一窗

在 CPU 上读取冻结 R1 的 15 份 BF16 velocity，以及各窗第二、三步的 FP32 bridge 输出，逐份核对 trace SHA256。固定前两步及进入每窗时的参考前缀。第三步更新为 `x3 = x2 − 0.15 × v3`。下表在**实际交付的新 latent**上比较三种省去第三次 DiT 的方法。按窗取时间切片 `[0:9]、[2:9]、[2:9]、[2:9]、[2:3]`，在通道、时间、空间上计算相对原三步结果的 RMSE。外推系数 0.5 来自相邻 bridge 网格间距比值，没有用该片拟合。[冻结张量与指纹](../../../../../output_results/vsr_wan21_14b/native-final-r1/trace/wechat_20260806_140526/) · [Euler 实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py)

| 输出候选 | 首窗 | 第 2 窗 | 第 3 窗 | 第 4 窗 | 末窗 | 31 枚新 latent 合并 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 直接停在 x2 | 0.182509 | 0.194602 | 0.199884 | 0.203690 | 0.210463 | 0.195041 |
| 用 v2 走完最后一个 Euler 间隔 | 0.028417 | 0.027387 | 0.028048 | 0.027952 | **0.026405** | 0.027935 |
| 用 v2 + 0.5 × (v2 − v1) 走完最后间隔 | 0.026991 | 0.027184 | 0.027714 | 0.027969 | 0.027257 | **0.027430** |

最小整片实验是**只在末窗用 v2 完成最后一步**。前 117 帧和进入末窗的历史保持原路径，重点检查最后四帧及 116/117 的交界。此片可由 15 次 DiT forward 减到 14 次；按旧 R1 的 DiT 步均值预算约 **34.9 秒/片**，完整请求节省的时间有待实测。若对每窗都近似，则少调用五次，但前窗误差会进入后窗；表中冻结前缀的合并 RMSE 无法预测这种累计误差。

**末尾四帧的实际像素差异。** 在 L40S 上将前四窗真实 HQ latent 依次送入 960/128 分块 VAE，从同一份因果缓存解码四种末窗结果。使用原视频末四帧计算校色统计，按实际输出路径裁切至 2508×1440、校色并取整为 RGB24。三步参考重放与冻结的编码前四帧逐字节一致。下表比较各候选与这份三步参考的差异，像素取值 0–255。[回放脚本](replay_tail_step.py) · [逐帧结果和哈希](tail_step_l40s.json)

| 末窗处理 | 末四帧 RGB MAE | PSNR | 最大通道差 | 第 117 / 118 / 119 / 120 帧 MAE |
| --- | ---: | ---: | ---: | --- |
| 直接停在第二步 | 7.897 | 25.79 dB | 213 | 5.61 / 7.43 / 8.96 / 9.59 |
| 用 v2 走完最后间隔 | **1.435** | **38.65 dB** | 129 | 1.01 / 1.37 / 1.62 / 1.74 |
| 用速度外推走完最后间隔 | 1.552 | 38.04 dB | 130 | 1.09 / 1.49 / 1.75 / 1.88 |

在这段素材上，复用 v2 在四帧中逐帧优于外推，末帧误差也高于第 117 帧。它适合进入有损配置的下一轮测试，重点查看最大误差位置、运动纹理及最终编码成品。该片只覆盖一个末窗，尚无留出视频画质结论或新配置的整片计时。

本节实验的复现环境为 torch 2.11.0+cu128。全局索引测试可在单卡上运行 `python bench_global_mask.py`。末窗回放使用启用预取的本仓库 Wan21 实现和本片原始 trace，在 opt 目录执行下例。JSON 包含各候选编码前 RGB 的哈希。

```bash
SGLANG_WAN21_VSR_DECODE_OPT=prefetch python replay_tail_step.py \
  --model "$WAN21_MODEL" --input "$R1_VIDEO" --trace "$R1_TRACE" \
  --output /tmp/wan21-tail-replay.json
```

## 执行顺序与验收

1. **冻结当前基线。** 使用同一张空闲 L40S、同一权重、输入哈希、功耗配置、媒体参数和代码快照。每个版本完整预热一次，再关闭 trace 交错测至少三次，保留每轮值、均值与样本标准差。收益接近轮间波动时增加轮数。记录秒/片、输出帧/秒、首写时间、分阶段时间、GPU 峰值和主机锁页内存。[整片对照脚本](../benchmark_dual.sh)
2. **分别验无损收益与显存。** 在首窗和带前缀窗测 RoPE、GEMM、STA、FFN 和 H2D 等待。在固定五窗 latent 上验解码预取，在完整请求上验 CLIP 帧驻留。先核对层输出、逐步 latent、编码前 RGB 和成品解码后的 RGB，再核对 121 帧、时间戳、媒体属性、220 个 AAC 包及 MP4 SHA256，并复测同 worker 的第二个请求。历史双实现镜像的 R1 冻结哈希为 `e46628b4268642d9a40cf326ff1ffa2dc27053d1af9a108eab6bb8fb79061fe4`。其他镜像先确定各自同设置的参考哈希。[R1 哈希清单](../../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/artifact-sha256.txt)
3. **按误差预算选择配置。** 算子、VAE 网格与量化分别独立测试。提前约定可接受的画质阈值，同时记录编码前和最终 MP4 的逐帧 MAE、PSNR、最大通道差与最差帧。重点复核第 32/33、60/61、88/89、116/117 帧交界、末尾四帧和 tile 边界。结合留出片盲评字幕、纹理及闪烁。
4. **多卡先做等资源对照。** 用同两张卡跑两份单卡 worker，记录固定任务集的总完成时间。再用同两卡跑拆分 VAE 或 DiT 的候选，分别测仅有一片和队列饱和两种情形。固定输入总帧数、分辨率分布和输出配置；并发测试记录队列深度、P95 与每 GPU·小时的有效输出帧。需要优化首片时另外报告进程启动到 ready、首次编译到首写、首片完成时间。
5. **最后测组合。** 把各自通过验收的候选组合，重新测完整流水线。交付时保留逐字节一致的配置，以及每个画质预算下最快的配置，附镜像、参数、基线、质量结果和回退项。

历史基线可从仓库根目录复现。脚本需要对应镜像、本机权重和冻结输入，下例中的 GPU 编号及新输出目录按实际环境选择。[构建与运行说明](../dual_image_20261130.md) · [Wan21 CLI 参数](../wan21_14b_usage.md)

```bash
d=docs_always/add_new_mode/add_vsr/wan21_14b
VSR_IMAGE=sglang-vsr-wan21-14b:20261130 \
VSR_INPUT_DIR="$PWD/output_results/vsr_wan21_14b/flow-opt-20261130/input" \
bash "$d/benchmark_dual.sh" output_results/vsr_wan21_14b/opt-r1-repeat 4 decode live
```
