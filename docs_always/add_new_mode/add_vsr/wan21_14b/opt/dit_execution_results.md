# R1 冻结 DiT 回放

此次筛选沿用现有 121 帧 R1 基线。首窗与中窗的 36 通道输入从已保存的 VAE、bridge 和历史前缀还原。CLIP 来自相同视频、相同像素处理和同一份权重。回放先核对 prompt、CLIP、六份实际输入和每帧 timestep 的 SHA256，再执行候选，并在每个 forward 结束时立即逐位核对冻结的 BF16 velocity。每种算子配置的每次预热和采样也立即核对全部输出。[冻结回放入口](bench_dit_frozen.py) · [算子入口](bench_dit_ops.py) · [冻结 trace](../../../../../output_results/vsr_wan21_14b/reference-r1-stable/trace/full/trace.jsonl)

**验收和计时口径。** 无损要求全部元素位模式相同。局部算子有任何差异即保留为舍入实验，不作为无损配置，也不将 velocity 的 MAE 解释为视频质量。轻微差异档采用用户冻结的双层逐帧预算。每个编码前 RGB 帧及成品解码帧都须达到 SSIM ≥ 0.985，最大通道绝对误差 < 5。算子结果只用于筛选值得运行成品闭环的候选。计时包含单 GPU DiT 自身的逐层 H2D、算子和同步。首个含输入捕获的样本单列。真实算子实验的首轮包含按需编译，热态采样不含数值比较与落盘。仅有单窗或算子时间的项目不报告整片节时。

## 整个 DiT forward 的分块与位置表

在 GPU 4（L40S，350 W）上固定同一份 2K 输入、BF16 和 40 层逐层卸载。启用逐窗图文 K/V、残差切片、新几何 STA 块表与窗内 RoPE 后，每档分块均回放首窗及带两帧前缀中窗，三步分别比对。**18/18 个 velocity 的所有元素逐位相同。** 表中使用中窗，避开首窗的输入捕获。每档只有一次三步中窗样本，候选间最大的整窗差为 0.11 秒，保留已有 28,800 默认值。[逐次误差、时间、峰值](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/velocity.jsonl)

| FFN 分块 token | 中窗第 1 / 2 / 3 步，秒 | 中窗合计，秒 | 单步峰值 allocated，GiB |
| ---: | --- | ---: | ---: |
| 14,400 | 28.08 / 28.00 / 27.89 | 83.96 | 18.51 |
| 28,800 | 28.09 / 27.92 / 27.91 | 83.93 | 18.51 |
| 43,200 | 27.98 / 27.99 / 27.89 | 83.86 | 18.51 |

RoPE 缓存以单个去噪窗口为寿命，区分网格、设备和数据类型，显式 temporal IDs 仍按输入构造。设置 `SGLANG_WAN21_VSR_CACHE_ROPE=1` 可随 R1 窗口缓存一起启用。固定画布的局部掩码按 128-token tile 枚举完整/部分连接、边界有效像素和 pooled 后缀。独立开关为 `SGLANG_WAN21_VSR_GEOMETRY_MASK=1`，适用单 tile 128 token、无梯度且支持 forward-only BlockMask 的路径。两项均默认关闭。

## 图文 K/V 权重拆包

`SGLANG_WAN21_VSR_SPLIT_KV_WEIGHTS=1` 在模型加载时把每层可省略的连续 K/V 参数放到同 dtype 权重包尾部。当前窗 40 层的图文 K/V 均命中后，每层只预取前段。预取下一步留下的部分权重在作用域退出时释放。CPU 主权重保留完整，非连续参数继续按原 stride 加载。需要启用 R1 的逐窗 K/V 缓存，关闭拆包开关并重启 worker 可恢复原打包顺序。[打包与卸载](../../../../../python/sglang/multimodal_gen/runtime/utils/layerwise_offload.py) · [实际传输字节与精度](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/split.jsonl)

| 2K 中窗 | 第 1 / 2 / 3 步，秒 | 合计，秒 | 第 1 / 2 / 3 步 H2D，GiB |
| --- | --- | ---: | --- |
| 原打包，当前 R1 窗内缓存 | 28.09 / 27.92 / 27.91 | 83.93 | 历史同调度 3 步共 91.03 GiB |
| 投影权重置于尾部 | 27.33 / 27.17 / 27.27 | 81.76 | 30.84 / 22.28 / 22.83 |

六个 velocity 全部逐位相同。第二步 GPU 峰值由 18.51 降至 17.89 GiB。每种打包在独立进程只计一份中窗，约 2.16 秒的窗口时差也含打包后参数地址、不同测量时段等影响。按实传字节，拆包的三步总量为 75.95 GiB。首窗首步保存了一个全局及连续四个局部层相关激活和投影权重，其时长从性能比较中排除。包含该拆包策略的最终精确配置已通过 121 帧整片校验。[既有卸载对照](../../../../../output_results/vsr_wan21_14b/dit-policy-r1-t4vNgc/measurements.jsonl)

带前缀中窗的第二步耗时 27.17 秒。CUDA 事件测得 40 层 self-attention 模块合计 13.15 秒，图文 cross-attention 合计 3.49 秒，FFN 合计 6.90 秒。patch 为 12.50 毫秒，固定条件模式下的 timestep 模块为 0.76 毫秒。即使五窗所有时间步投影均免算，按此样本估算整片最多约省 0.012 秒，先停止跨窗口时间投影缓存。pre-hook 前后同一计算流事件共 0.11 毫秒，该测量无法覆盖并行复制对带宽的争用。首窗历史策略中 0 常驻 100.56 秒，20 层常驻 113.59 秒，重叠加 20 层常驻 101.68 秒；先保留 0 常驻、预取 1 层。主机 INT8 打包和动态驻留需更多暴露 H2D 等待的场景才有直接依据。

## 实张量算子筛选

以下热态数字为 CUDA 事件毫秒数。独立算子取预热后三次中位数；四层联跑取两次热样本的中位数，含两端换序。检查每次运行的完整输出。FFN 与双分支 cross 的完整块为 28,800 行，尾块为 14,400 行；self-attention 是 129,600 行。输入分别来自首步全局层 0、其后局部层 1 和局部层 1–4 的真实激活。[逐次毫秒、显存、误差](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/ops.jsonl) · [捕获与算子回放](bench_dit_ops.py)

| 局部/全局及位置 | 当前 → 候选，毫秒 | 数值和决定 |
| --- | ---: | --- |
| STA 完整调用，Flex 模板 | 179.98 → 308.97（64×64），393.82（32×64） | 两种调参均慢，最大差 0.015625。保留原模板。 |
| 全局完整调用，Flex 模板 | 186.01 → 307.27（64×64），307.64（32×64） | 最大差 0.03125。局部和全局可分别用 `VSR_FLEX_STA_KERNEL_OPTIONS`、`VSR_FLEX_GLOBAL_KERNEL_OPTIONS` 回放。 |
| 全局紧凑 top-k 表，真实 Q/K | 186.01 → 185.11 | 逐位一致，额外峰值少 156.58 MiB，单层速度差接近波动。保留容量候选 `SGLANG_WAN21_VSR_COMPACT_MASK=1`。 |
| 2K frame-major 专用 STA | 179.98 → 270.30（32 行），221.76（64 行） | kernel 直接按空间、帧索引读 K/V，与 pooled token 共用 softmax。两档均慢，最大差 0.03125，MAE 0.00000850。停在回放。 |
| RoPE 与局部 Q/K 打包 | 17.13 → 12.51 | 保留 frame-major K 供池化，Q/K 同步写入 STA 顺序。所有有效行、padding 和原序 K 均逐位一致。 |
| 连续四个 STA 层共用 tile 顺序 | 2560.15 → 2761.92 | 四层有效输出逐层均为零差异。计算行数从 129,600 增到 138,240，还须按原坐标池化。此实现增加约 202 毫秒，停止。 |

局部完整调用的事件分解中，FlexAttention 核为 155.10 毫秒，两次池化合计 4.07 毫秒，逆排为 4.43 毫秒；全局块评分与 top-k 为 7.76 毫秒，Flex 核为 159.58 毫秒。排序与块均值占实测全局段约 4.2%，保留原 FP32 次序和并列分数处理，优先优化覆盖面更大的部分。三种网格 `1×3×7`、`3×20×34`、`9×90×160` 的几何 mask，所有 partial/full 块数与完整索引表均精确匹配。当前进程第一次建 2K 表，通用编译路径 9.183 秒，几何直接建表 0.00760 秒；该数包含此形状触发的编译成本，热态查表命中不重复节省。[真实 STA 原型](sta_direct_replay.py) · [块表及分项结果](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/ops.jsonl)

| 图文条件、GEMM 与编译 | 当前 → 候选，毫秒 | 数值和决定 |
| --- | ---: | --- |
| 图文分支共享 Q 的双 softmax kernel | 3.845 → 4.477；尾块 2.058 → 2.153 | 比对图文求和后结果。完整块 MAE 0.0000228，最大差 0.001953。停止。 |
| 折叠文本 padding | 3.845 → 3.543；尾块 2.058 → 1.806 | 在该真实层验证到末尾 437 个 K/V 完全相等。折为一项并加 ln(437) 后完整块 MAE 0.0000442，最大差 0.001953。只保留实验。 |
| patch 条件投影跨步复用 | 12.30 → 46.16（命中步） | 固定 20 通道单算，动态 16 通道再算并加回。峰值增加，MAE 0.000142，最大差 0.015625。停止。 |
| self Q/K/V 一次线性层 | 90.09 → 88.67 | 三个实投影逐位相同。服务候选通过同一有序权重包的零拷贝视图计算，后文六步回放包含 V 的布局转换与完整 attention。 |
| 首层前缀投影命中形状 | 90.09 → 75.93 | 按同宽真实层数据，只重算后 7/9 行并拼回，三个投影逐位相同。仅首层在有前缀的窗内可复用，4 窗 × 2 次命中，按差值预估整片最多约 0.11 秒，还需保存三份前缀。停止。 |
| FFN eager / 编译 BF16 | 34.72 → 35.06 | 逐位一致，未观察到延迟改善。eager 与编译分别加手工 CUDA Graph 后为 35.21、35.17 毫秒，同样逐位匹配。 |
| 编译 FFN 两投影 FP8 | 35.06 → 23.77 | 权重预量化，激活动态 tensorwise scale，输出 BF16；手工图为 23.74 毫秒。单块 MAE 0.00882、最大差 0.25，130,335,329 元素有差异。采用用户冻结的逐帧门限单独验证视频闭环，暂不扩到其他 linears。 |
| 整局部 block 编译 | 646.18 → 639.93 | 首次调用 28.50 秒。每次都偏离冻结 block；热态 MAE 0.07648、最大差 26.875。编译器对现有 Triton kernel 的分析还报告了标量类型警告，未确定第一处偏差。停止整块编译和整块图捕获。 |

末层裁剪只能在完整 self-attention 完成后进行。按 12×2/9 + 6/9 折算，三步五窗中覆写的前缀和最终镜像尾部最多相当于约 3.33 次末层的后半段。真实中窗的 40 层 cross+FFN 合计 10.39 秒，即每层均值 0.260 秒；按平均层成本估算，整片上限仅约 0.87 秒，尚未扣除分类切片、归一化及输出重组。裁去行将无法提供当前验收逐项比较的完整 velocity，因此本轮保留完整末层。结构性方向中，专用 STA 已检验；分卡驻留和多视频逐层轮转由并行回放单独报告，离线按阶段重排由流水线回放单独报告。上述算子数字均不计作完整请求加速。

## 回放方式

容器沿用 Wan21 R1 镜像和 `benchmark_dual.sh` 的模型挂载，并挂入当前 `wan21_vsr` 目录及 `runtime/utils/layerwise_offload.py`。以下命令假定文档实验脚本位于 `/experiments`，冻结的 `reference-r1-stable/trace/full` 位于 `/trace`，输入目录位于 `/video`。抓取矩阵时在首步额外写入真实激活；`/scratch` 需有足够空间。

```bash
mkdir -p /scratch/ops
SGLANG_WAN21_VSR_GEOMETRY_MASK=1 SGLANG_WAN21_VSR_CACHE_ROPE=1 \
python /experiments/bench_dit_frozen.py --trace /trace \
  --video /video/wechat_20260806_140526.mp4 --capture /scratch/ops \
  --output /out/chunks.jsonl --chunks 28800 14400 43200

SGLANG_WAN21_VSR_GEOMETRY_MASK=1 SGLANG_WAN21_VSR_CACHE_ROPE=1 \
SGLANG_WAN21_VSR_SPLIT_KV_WEIGHTS=1 \
python /experiments/bench_dit_frozen.py --trace /trace \
  --video /video/wechat_20260806_140526.mp4 --capture-extra /scratch/ops \
  --output /out/split.jsonl --chunks 28800 --profile

python /experiments/bench_dit_ops.py --capture /scratch/ops --output /out/ops.jsonl
```

## 运行时精度候选

设置 `SGLANG_WAN21_VSR_BATCH_OPT=1` 后可单独启用以下实验。所有开关默认关闭。

- `SGLANG_WAN21_VSR_FP8_FFN=1` 对 SM89 的 1×129600×5120 BF16 输入和三档已测分块使用 tensorwise E4M3 GEMM。CPU 主权重维持 BF16，已加载 block 的上下投影权重只在本次 forward 转一次，所有 chunk 复用；激活逐 chunk 动态缩放，输出回到 BF16。真实整步会包含权重量化开销。可用 `SGLANG_WAN21_VSR_FP8_FFN_LAYERS` 指定从 0 开始的逗号分隔层号，默认全部 40 层。其他形状、设备或数据类型继续调用原 FFN。[实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/fp8_ffn.py)
- `SGLANG_WAN21_VSR_FOLD_TEXT_PADDING=1` 只在当前层的 K 和 V 逐位相同、且重复区连续延伸至末尾时合并。每层按实际后缀长度生成 log 权重；无重复维持原分支。视觉注意力继续单独 softmax。若同时启用固定文本 K/V 缓存，可以跨窗复用短表及其 bias。实张量 40 层均检测到 437 项连续重复。[首步逐层重复计数](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/worker.jsonl)

两项的整片闭环结果列在“121 帧轻微差异验收”。算子误差以模型激活值为单位，逐帧预算以 8-bit RGB 通道值为单位。

## 跨窗文本 K/V、相邻 QKV 权重与局部 RoPE

组合试验在拆包版本上同时打开 `SGLANG_WAN21_VSR_WORKER_TEXT_KV=1`、`SGLANG_WAN21_VSR_PACKED_QKV=1` 和 `SGLANG_WAN21_VSR_STA_ROPE=1`。两个真实窗口的六次 velocity **6/6 逐位一致**。每一步实际命中 40 个合并 QKV（80 个权重/偏置视图）和 32 个局部 RoPE 打包。首窗第一步文本与图像各投影 40 次。中窗第一步仅图像投影 40 次，两个窗口的后两步均复用图文投影。单个中窗三步合计 **82.45 秒、72.51 GiB H2D**，单拆包版本为 **81.76 秒、75.95 GiB H2D**。峰值由单拆包中窗的 18.26 GiB 到组合的 19.32 GiB。该组合确实减少传输，同时单窗时长和峰值未优于单拆包配置，保留独立开关。[各步命中、生效形状、传输和完整误差](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/worker.jsonl) · [设备](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/device.csv) · [组合源码摘要](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/worker-sources.sha256)

- CPU 合并包按每次执行、图像条件和文本条件三部分排列。窗内命中时跳过后两部分，换窗仅命中 worker 文本时跳过最后一部分。每次填充新窗前检查实际拼接文本与固定投影，并保留快照以发现原地修改。键包括实际张量、数据类型、设备、autocast、LoRA scale，以及 CPU 主权重写入版本或常驻参数的版本。设备/dtype 切换和离开适用请求时清缓存。全套 BF16 文本 K/V 约占 400 MiB。[卸载与 refit](../../../../../python/sglang/multimodal_gen/runtime/utils/layerwise_offload.py) · [缓存失效测试](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/cache-test.log)
- QKV 候选在既有 CPU 参数包内让三个权重相邻、三个 bias 相邻。运行时核对连续性、shape、相同底层存储和准确偏移，通过零拷贝视图执行一次 GEMM。未满足条件时走逐投影路径。STA 候选直接写入 Q/K 的 tile 顺序，保留一份旋转后的 frame-major K 生成与原路径相同的 pooled 后缀。[投影与回退](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py) · [RoPE kernel](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/rotary_kernel.py)

完整局部层的 CPU 权重 INT8 打包也进行了实测。所有二维权重使用逐张量对称缩放，其他参数保留 BF16，按 dtype 合并和锁页。每次先从主机传整层，候选在卡上解包为 BF16，随后在同一冻结输入上执行完整 block。BF16/INT8 实传字节为 807,758,848 / 404,057,088，热态 H2D 中位数 30.62 / 21.64 毫秒，候选解包与绑定 11.30 毫秒，传输到 block 返回总计 675.37 / 674.70 毫秒。候选输出 MAE 0.002295、最大差 0.25。这个串行测试已接近持平，进一步叠加预取后没有明确的关键路径收益，暂不引入生产卸载。[INT8 整层逐次证据](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/host-int8.jsonl)

## 共享卸载回归

在同一镜像的无 GPU 容器上，运行 VideoEdit 的 overlap、共享 CPU 权重、内存回收、常驻策略，既有小型 Wan VSR 的卸载测试和 Wan21 单元测试。94 项测试、40 个子测试通过，15 项仅支持 CUDA 的测试跳过。覆盖默认打包策略、共享页生命周期、受限预取、发生异常时回收、固定 prompt 改写与 dtype 切换后清缓存、精确识别相同 K/V 后缀。[测试日志与跳过项](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/offload-cpu.log)

通用卸载器现支持只提供跨窗后缀、两类后缀不相交，以及按字符串匹配互相包含的输入。只命中长期缓存时省略长期后缀，完整命中时省略长期与短期后缀的并集。小模型在七组配置中依次执行两类命中和全部加载，逐个核对所需权重的真实值与上传字节数。包含这项回归后，CPU 套件 95 项、47 个子测试通过，15 项仅支持 CUDA 的测试跳过。本轮 Wan21 跨窗后缀已包含在原有窗内后缀中，两种冻结包的参数顺序都保持相同。[七组端行为检查及完整记录](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/offload-suffixes-cpu.log)

单卡 GPU 扩展回归初次有四个失败。三个共享主存夹具使用容器的 overlayfs `/tmp` 存放 mmap；驱动在该文件映射的 `cudaHostRegister` 返回错误 1。用相同大小、类型和内容的张量在同一进程检查，调用后 `cudaPeekAtLastError` 仍为 1，读取并清除后为 0。迁至 tmpfs `/dev/shm` 后，注册、锁页状态和 H2D 回传值均正确，错误状态为 0。常驻策略的第四个用例在干净进程单独通过。修正三个 GPU 夹具的临时目录后，按原顺序重跑四项全部通过；整套 115 项、39 个子测试通过，单卡跳过一个需要两张卡的 dual-tile 用例。该双卡用例 `test_peer_tile_failure_and_retry` 已在两卡单独通过（16.72 秒），其快照与本次被跳过文件的 SHA-256 均为 `29484623757db3737fd4636b1be5be2d57a6b67f9b417fda07f51c0bdd714808`，其两个解码模块也逐字节一致。[双卡测试源码快照](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/full-tile-test.py) · [双卡通过日志](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/full-tile-fault.log)。此次修正限于 GPU 测试夹具。[原失败堆栈](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/final-unit.log) · [原生 CUDA 探针](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/offload-registration-probe.log) · [常驻隔离](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/offload-residency-isolated.log) · [四项重跑](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/final-unit-four.log) · [完整重跑](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/final-unit-rerun.log)

## 对照路线图的实验边界

| 路线图行 | 已核验的边界与停止依据 |
| --- | --- |
| §3.1 分块与中间存储 | 14400/28800/43200 三档均已覆盖两窗三步。首批整片用私有连续残差切片写回，同时每窗仅打包一次 36 通道。三档中窗三步相差 0.10 秒，保持默认 28800。每次固定形状前向的完整 velocity 均已比较，局部差异不会被最终裁切掩盖。[首批整片](dit_batch_r1_20261201.md) · [18 次对齐](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/velocity.jsonl) |
| §3.1 条件和位置 | RoPE 展开表按窗保存，每窗命中两次，FP32 的两张表按实际形状共 126.56 MiB。换网格、设备和 dtype 重建，显式 temporal IDs 逐次构造。时间投影最多仅省约 0.012 秒/片；单独开发长期缓存没有测得相应收益。图像、动态 Q/K、全局选块的寿命与变化分别处理。[RoPE 键](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py) · [实际条件投影计时](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/split.jsonl) |
| §3.1 图文缓存及拆包 | 历史整包与跨步复用组合、当前拆包、再加跨窗文本等组合分别有整片或六步记录。当前中窗分别为 91.03（历史整包）、75.95、72.51 GiB；最后一项还打开 QKV 与 STA RoPE，无法将该组合的时差单归因于文本缓存。[拆包](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/split.jsonl) · [文本命中计数](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/worker.jsonl) |
| §3.1 STA 布局、全局建表 | 局部四层共享需多算 8,640 行/层，慢约 202 ms。单层 Q/K 直写可少 4.62 ms。全局紧凑表减少工作区，同输入的速度差小于 1 ms；分段评分或另改排序不会消除占约 160 ms 的 Flex 内核。[逐次局部四层、全局算子及工作区](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/ops.jsonl) |
| §3.1 消费行裁剪 | 从实存模型输入检查到，中窗前两帧在三步的 36 通道输入完全一致、时间标号均为 0；首窗前两帧随步变化。只有首个 self-attention 混合前适合复用投影，约省 0.11 秒/片的形状上限。末层只保留了真实输入，最终 velocity 已逐步冻结，未另存末层完整输出或启用行裁剪。估算省时上限 0.87 秒/片。[六次输入的实际前缀检查](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/prefix-inputs.json) |
| §3.1 卸载与同步 | 历史首窗 0 常驻 / 重叠+0 / 重叠+16 层+预取 2 三步分别为 100.56 / 103.69 / 101.76 秒，峰值 18.99 / 18.99 / 31.78 GiB。没有把深度 2 与 16 层常驻混合的数据解释为单独预取收益。新路径按步记录 CUDA 事件，在事件完成前轮询取消，维持完成步进度。内部 hook 等待只是计算流测点，无法直接给出 PCIe 争用或完整 CPU 发射空隙。[历史策略原始数据](../../../../../output_results/vsr_wan21_14b/dit-policy-r1-t4vNgc/measurements.jsonl) · [事件与取消处理](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py) |
| §3.2 attention 调优 | 在同一真实选块和相同 Q/K/V 上比较现有模板与两组两级流水模板。完整 STA 与全局各慢至少 120 ms，未扩大组合搜索，也未让更慢、且存在舍入差异的内核进入后续自回归漂移测试。[独立的局部与全局回放](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/ops.jsonl) |
| §3.2 QKV、FFN 与逐点融合 | QKV 的三个输出逐位准确，整步命中和峰值已实测。既有 framewise 调制 21.85→6.05 ms、门控残差 38.00→6.20 ms，九帧、两帧和一帧样例均逐位准确。整 FFN 编译没有显示 BF16 热态收益。[逐点历史对照](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/framewise.json) · [真实 QKV 与 FFN](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/ops.jsonl) |
| §3.2 文本 padding | 各层重新判断实际连续 K/V，首步 40/40 层均有 437 项。CPU 测试覆盖 K 或 V 单独变化、无重复、全重复和 BF16 位模式。热态回放省 0.302 ms/完整块，首次建 bias 的判断有 GPU→CPU 同步；成品预算独立判定。[逐层尾部](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/worker.jsonl) · [边界回归](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/offload-cpu.log) |
| §3.2 编译和图 | 显式禁用编译器自动图后，以相同静态输入和权重测 eager/编译各自手工捕获。FFN 热态没有正收益，整块编译最大激活差 26.875，因此未扩展到跨窗换权重槽的整块图或多桶编译。[运行时形状、峰值及首次成本](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/ops.jsonl) |
| §3.2 FP8 与低精度打包 | 仅将 FFN 的两个线性层转 E4M3；保留真实 14400-token 尾块、原 2K 画布、BF16/FP32 的其余路径。PCIe 实验的整层 INT8 主机包可少传 403.7 MB，但串行 H2D→解包→block 仅净省 0.67 ms，且已有数值差异。未进一步构造直接消费 INT8 权重的 attention/FFN。[逐层字节、耗时和误差](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/host-int8.jsonl) |
| §6 双分支共 Q | 完整/尾块均保留两路独立 softmax，并比较求和结果。双分支原型在两种形状都慢，未扩展到融合输出投影、逐分支误差或五窗 velocity 漂移；原两分支继续采用各自内核。[28800 与 14400 实测](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/ops.jsonl) |
| §6 静态几何局部块表 | 同进程首次进入三种网格时，通用/几何建表分别为 4.901/0.132、6.158/0.00250、9.183/0.00760 秒。覆盖完整前向块表及六次首、中窗真实 velocity。相同桶的热态查表沿用同一缓存，首次编译减少的秒数只计入初次建表。[三网格实际表](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/ops.jsonl) |
| §6 patch 条件投影 | 实存六个模型输入的固定 20 通道在各自窗内逐位一致。拆 Conv3d 后，命中步从 12.30 增至 46.16 ms，还需约 1.24 GiB 固定投影缓存，因此保留原 GEMM 次序和完整权重。[输入一致性](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/prefix-inputs.json) · [实际卷积开销](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/ops.jsonl) |
| §6 Euler 和 CLIP 接口 | 采样器保留 FP32 非 FMA 更新和随机数消费；独立开关与事件进度在 session 中共用。CLIP 提前退出的五份真实视觉特征均一致。服务组合需继续逐个比较 15 个 velocity/Euler 和编码前后 RGB。[Euler 和 CLIP 实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py) · [五窗 CLIP](vae_execution_results.md) |

### GELU epilogue、首个 LayerNorm 与内存回收

同一 L40S 上分别使用全局层 0 的 FFN 输入、局部层 1 的 self-attention 前 hidden state 运行。每个算子先预热一次，再取三次热样本中位数，每次比较全部输出。[逐次误差、内核名、额外峰值](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/epilogues.jsonl)

| 形状与操作 | 原路径 → 候选，毫秒 | 精度和峰值 |
| --- | ---: | --- |
| FFN 28800 / 14400 行，首个 GEMM 带 GELU epilogue | 34.324→32.755 / 17.296→16.202 | CUDA profiler 看到 BF16 GEMM+GELU 内核。整 FFN 输出 MAE 0.000491 / 0.000485，最大差均为 0.125。完整块额外峰值 1518.75→1040.63 MiB。单次省约 1.57 ms，保持回放候选。 |
| 九帧 norm1 + 逐帧调制，单 kernel | 21.232→4.309（4 warps）/4.129（8 warps） | 8-warps 的 663,552,000 个 BF16 元素中有 38,721 个不同，MAE 1.22×10⁻⁸，最大差 0.015625。额外峰值 5063.49→1265.63 MiB。LayerNorm 归约次序改变，保留为独立轻档候选。 |
| FP32 RoPE 两张展开表，重建 → 窗内命中 | 0.541→0.023 | 两个输出逐位一致，额外分配 126.56→0 MiB，窗内仍需保留表本身。每片十次命中，按此样本节省约 5 ms。 |
| 五个 BF16 分块，整窗拼接 → 残差切片写回 | 4.279→4.124 | 整窗逐位一致，额外分配 1265.63→0 MiB。主要收益在内存寿命。 |

`SGLANG_WAN21_VSR_FUSED_NORM1=1` 在 R1 批优化、无梯度、SM89、[1,129600,5120] 连续 BF16 输入和九帧 FP32 调制时启用。实际调制张量按其 frame stride 读取，保留逐帧参数的存储布局。仅融合 self-attention 前的无仿射 LayerNorm 及其调制，保持残差、FFN 和采样原路径。快照的 trace 单独记录 15 步中实际调用的层数。[内核](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/framewise_kernel.py) · [冻结的独立试验配置](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/norm1-source.sha256)

全套 Wan21 GPU 单测在最终精确配置的基础快照上执行，95 项通过，覆盖预取 1/2、拆包开关、权重更新、切换 prompt 后恢复和失败清理。[GPU 单元测试](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/unit-gpu.log)

最终精确配置包含窗内图文 K/V 与卸载拆包、局部 STA 几何表、窗内 RoPE 表、采样器和其他流水线改动。121 帧五窗整片 286/286 个 trace 事件全部精确一致，成品 SHA-256 与冻结值相同。另一组九次顺序请求包括 1/2/32/33/34/61/62 帧、150 帧竖片和回到最初输入，九次均通过各自精确成品与 trace 检查。这些结果对应 `final.env` 中的组合，跨窗文本、合并 QKV、局部 RoPE 直写与精度实验开关单列。[精确配置](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/final.env) · [五窗 trace](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/final-trace/alignment.json) · [留出与回切](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/holdout/candidate/quality.json)

## R0 与 HTTP 服务回归

同环境第一个 R0 请求按历史配置使用整帧解码，与 `reference-r0-stable` 比对 286/286 个 trace 事件逐位相同，121 帧 MP4 字节完全相同，SHA-256 为 `4ee440a70c0a95944e28884bddc99bf4242c26ec8a5c0e5871d47e5c47e7c2ae`。该验证沿用已有参考，记录的带 trace 耗时仅供定位。[R0 全链路](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/r0/alignment.json) · [成品哈希](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/r0/results.json)

最终精确 R1 配置通过本轮 HTTP 20/20 项。包含坏请求、下载和推理超时、排他服务、取消、成功/失败回调隔离、mock S3 成功/失败和本地及 URL 完整请求。活动取消先观察到真实任务为 running、进度 11%，随后 DELETE 返回 200；任务终态为 failed，服务返回原因 `Request timed out.`，磁盘无该任务的交付 MP4。同一 worker 继续完成两个 121 帧请求，两次下载均与各自冻结成品逐字节相同。首次验证器等待公开接口未返回的 stage 字段而超时；正式重跑基于公开的 running 和完成步进度判断，[修订夹具](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/verify_http.py) 与 [首次日志](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/http/run.log)、[20 项完整结果](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/http-retry/checks/results.json) 可复查。

## 121 帧轻微差异验收

每帧要求 RGB 平均 SSIM ≥ 0.985 且 8-bit 通道最大差 < 5。下表各边界依次给出最差 SSIM、全片最大通道差及失败帧数，帧下标从 0 开始。

| 独立候选 | 编码前 RGB | 成品解码 RGB | 首个偏离与结论 |
| --- | --- | --- | --- |
| self-attention 前的 norm1+调制 | 0.997469 / 76 / 121 | 0.979642 / 74 / 121 | 15 步各命中 39 层，共 585 次。首个变化是第 1 步 velocity，两个边界均从帧 0 超限，当帧最大差分别为 26、29。媒体结构、PTS 和音轨精确匹配。关闭此配置。[实际命中](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fused-norm1/trace/full/norm1-hits.jsonl) · [逐帧记录](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fused-norm1/alignment.json) |
| FP8 FFN 全 40 层 | 0.991154 / 169 / 121 | 0.973691 / 158 / 121 | 首个变化是第 1 步 velocity。帧 0 的两个最大差分别为 52、48。结构、PTS 和音轨精确匹配；停止扩大 FP8 层覆盖，仅继续验证单末层。[逐帧记录](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fp8-all/alignment.json) |
| FP8 FFN 仅第 40 层 | 0.997266 / 95 / 121 | 0.979439 / 84 / 121 | 首个变化是第 1 步 velocity。帧 0 的两个最大差分别为 28、31。结构、PTS 和音轨精确匹配。即使缩小至最后一层也超限，关闭 FP8 FFN。[逐帧记录](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fp8-last/alignment.json) |
| 文本 padding 折叠 | 0.997414 / 72 / 121 | 0.979553 / 63 / 121 | 帧 0 的两个最大差为 23、25。结构、PTS 与音轨精确匹配。15 步共 3,000 个 cross-attention 块读取 76 项文本。按执行顺序，首个实际偏离是上游 `vae_encode[1]`，37 组中 36 组 LQ latent 已不同，因此该整片结果只判定当前组合越界，不能独立归因于折叠。关闭此配置。[命中](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fold-text/trace/full/light-hits.jsonl) · [两边界逐帧记录](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fold-text/alignment.json) |

## 全层 FP8 FFN 与融合 norm1 的组合计数

在单卡 L40S、2K 横屏、R1 tiled decode 的同一个直接推理 worker 上，可以同时设置 `SGLANG_WAN21_VSR_BATCH_OPT=1`、`SGLANG_WAN21_VSR_FP8_FFN=1`、`SGLANG_WAN21_VSR_FP8_FFN_LAYERS=all` 和 `SGLANG_WAN21_VSR_FUSED_NORM1=1`。norm1 在自注意力之前单独选择内核。首层 patch 投影的 token 视图不连续，沿用普通 norm1。FFN 在自注意力残差生成之后选择 FP8，所以首层也能执行 FP8。分块 28,800 时每层执行四个完整块及一个 14,400-token 尾块。两项已有单独实片结果；组合的命中、质量和速度分别以本轮实际文件为准。[执行分支](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py) · [FP8 独立实片计数](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fp8-all/trace/full/light-hits.jsonl) · [norm1 独立实片计数](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fused-norm1/trace/full/norm1-hits.jsonl)

单次组合验收在 worker 创建前额外设置 `SGLANG_WAN21_VSR_DIT_HITS`，指向输出目录中一个全新的 JSONL 文件。探针记录每次实际 DiT 调用中逐层完成的融合 norm1、FP8 FFN 和普通 FFN；被采样器复用而跳过的 DiT 调用不写记录。单片常规 15 次 DiT 的预期值为 600 个 FP8 层次、3,000 个 FP8 块、585 个融合 norm1。仅最后一窗最后一步复用 velocity 时，14 次 DiT 的预期值为 560、2,800、546。核验器要求每一步的每一层都满足预期，同时检查首层回退、输入布局及单进程顺序。多片复用同一个 worker 时，`--steps` 传入各片实际 DiT 次数的总和。[核验器](verify_light_hits.py)

```bash
python3 docs_always/add_new_mode/add_vsr/wan21_14b/opt/verify_light_hits.py \
  fp8-all-norm1 --check "$run_dir/dit-hits.jsonl" --steps 14
```
