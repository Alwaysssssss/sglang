# Wan2.1 14B 全链路优化实测

实验使用固定的 121 帧带音轨素材、seed 42、三步 student、960/128 解码网格和 L40S。计时复用 SwiftVR 的三次热态记录 695.31、694.84、695.09 秒。每个新请求在完成后与已验收的成品 SHA-256 对齐。首次引入的数值路径单独保留编码前 RGB 与交付视频，再按下述门限验收。[冻结基线](swiftvr_r1_baseline.json) · [同卡上一轮 596.56 秒的记录](dit_batch_r1_20261201.md)

单卡实验组合同卡复测三轮平均 520.61 秒，相对 SwiftVR 为 1.335×。原三轮含一次 145.57 秒的末窗停顿，整片均值为 567.80 秒。编码前与成品的最大通道差分别为 156、138。仅拆包的单卡无损配置为 587.53 秒/片。[单卡权重拆包与留卡对照](single_kv_tile_results.md) [完整组合和实测分布](single_combined_results.md)

## 部署选择

121 帧 R1 的最低已测热态延迟来自双 L40S，三轮平均 **486.52 秒/片**。按片与历史最快单卡 596.56 秒比较，缩短 110.03 秒（18.44%）。双卡峰值分配显存分别为 15.71 和 32.36 GiB，两卡同时占用的成本为 973.04 GPU·秒/片。单卡成本 596.56 GPU·秒/片。选择双卡可缩短单片交付时间；若需要处理积压视频，每卡独立 worker 的调度数据另见双卡报告。[双卡组合](r1_stage_overlap.env) · [单卡冻结组合](r1_single.env) · [部署命令](../wan21_14b_usage.md) · [双副本实验](parallel_execution_results.md)

| 同一输入、各自充分预热 | GPU 数 | 三轮热态请求，秒 | 均值，秒/片 | 首写均值，秒 |
| --- | ---: | --- | ---: | ---: |
| SwiftVR 冻结参考 | 1 | 695.31 / 694.84 / 695.09 | 695.08 | 见冻结记录 |
| 第一批 SGLang，单卡已测最快 | 1 | 596.19 / 597.12 / 596.35 | 596.56 | 125.17 |
| SGLang，双卡阶段重叠 | 2 | 485.87 / 488.53 / 485.16 | **486.52** | 218.28 |

双卡热测关闭 trace。worker 启动 138.91 秒，首片预热 487.51 秒，三轮热态中位数 485.87 秒，标准差 1.78 秒。每次独立比对 121 个编码前帧摘要和完整 MP4，四次全部逐字节一致，等价于双边界 SSIM=1、最大通道差=0。五窗分组推迟首写，单卡逐窗的首写更早。双卡加速的实测范围为 L40S、BF16、CPU VAE 缓存、1440×2560 横向生成、1440×2508 交付和 121 帧的五窗计划。双卡不同于单卡的硬件资源，以上数据按整片而非同卡数加速报告。[四次双卡原始记录](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-benchmark/summary.json) · [运行时校验](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-benchmark/results.json)

## 画质门限

对每一帧、每一处边界分别要求 RGB SSIM ≥ 0.985 且最大绝对通道差 < 5。两个边界为送入编码器的 8 位 RGB 和由成品 MP4 解出的 RGB。SSIM 取三通道平均，使用 11×11 高斯窗、σ=1.5。颜色标签、逐帧 PTS、音频包和帧数精确匹配。可逐位对齐的配置同时检查 R1 的全部 286 个事件。启用差异档的性能轮须携带先前同配置通过的成品摘要，每次请求生成的文件都须匹配。逐帧指标和超限帧保存在各候选的 alignment.json。[比较实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/compare.py) · [性能轮检查](compare_frozen_r1.py)

## 按阶段查阅

| 计划方向 | 实现、证据及停点 |
| --- | --- |
| DiT 分块、K/V、STA、稀疏选块、卸载、融合、编译和量化 | 冻结首窗和中窗的三步输入，分开检查单层、单窗和真实请求。记录 H2D 字节、计算耗时与输出差异。[DiT 实验表](dit_execution_results.md) |
| VAE 编解码、CLIP、卷积状态、分组融合与 5B 方案迁移 | 五窗共 37 组真实 LQ，六个空间块共 186 次解码。编译和布局候选以双边界门限裁决。[VAE 与 CLIP 结果](vae_execution_results.md) |
| 双卡副本、固定 tile、PP、TP、SP、同桶微批与逐层轮转 | 双卡路径分别统计单片延迟、吞吐、通信以及显存。[双卡实验表](parallel_execution_results.md) |
| Prepare、输入与输出 | 增加带内容校验的 LoRA 合并权重、prompt 缓存，复用本地媒体探测。对缺少帧数的容器按预览上限探测，顺序预读最多提前一组。输出端以两个有界 pinned 槽交接 RGB，写线程等对应 CUDA 事件再写管道。[缓存实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/startup_cache.py) · [预读实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/group_reader.py) · [输出实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/window_writer.py) |
| 跨阶段执行 | 逐窗与每五窗分阶段执行均已与 R1 对齐，286 个事件及 MP4 完全相同。带 trace 时首写分别为 182.72 与 593.44 秒。长视频以固定窗数组为界，小组内保持 HQ 前缀与 tile 历史顺序。流式交付优先逐窗执行。[逐窗记录](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/trace-0/full.json) · [五窗分组](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/trace-5/full.json) |

## 媒体与启动

11 种预览上限覆盖 1 至 1000 帧，包含少于上限、窗口边界、长于上限和带音轨截取。使用无 nb_frames 的容器，检查首帧解码像素和有效帧数；不能确定可显示帧数时回到完整探测。对同一份 121 帧编码前 RGB 单独改变 x264 preset，交付视频最差 SSIM 0.980934、最大通道差 27，121 帧超限。保留冻结编码配置。该样例媒体阶段的耗时也未触发进一步替换硬件编码器的条件。[探测记录](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/probe/results.json) · [编码对照](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/media-replay/quality.json)

持久缓存按权重、prompt 与相关配置的内容摘要区分，使用锁和原子替换发布合并工件。本机生成约 31 GiB 缓存，首次填充到 ready 约 326 秒，随后两个命中进程分别约 141 和 190 秒；已有未启用持久缓存的同卡测量为 126 秒。命中仍要读文件校验，这组挂载与负载没有显示启动收益。部署组合保留按原路径加载。

本机 128 个逻辑 CPU 和全部 GPU 对应同一个可见 NUMA 节点。对同一素材交错六次运行顺序 reader，128 核亲和范围为 0.492、0.435、0.422 秒，限制 8 核为 0.429、0.438、0.415 秒，六次输入 RGB 摘要一致。此测量只覆盖输入软解与读帧，节点间绑核差异需要有多节点拓扑的机器。[CPU 亲和性对照](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/reader-affinity/result.json)

五次 CLIP 视觉编码及像素预处理合计 0.80 秒，五个视觉特征的 SHA-256 各不相同。该片跨窗复用重复帧条件没有命中机会，替换整个视觉路径能节省的时间也以这段实测为上限。独立输入软解读取低于 0.50 秒，保留已对齐的色彩转换与编码器。当前机器只呈现单个 NUMA 节点和虚拟块设备，跨节点 NUMA 和物理 SSD 的收益未经测量。[条件回放原始记录](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/condition.json)

## 单卡实测与留出集

| 版本 | 三轮热态请求秒数 | 均值，秒/片 | 对齐 |
| --- | --- | ---: | --- |
| 冻结 SwiftVR | 695.31 / 694.84 / 695.09 | 695.08 | 冻结参考 |
| 第一批 DiT 与输出复制 | 596.19 / 597.12 / 596.35 | 596.56 | 全部精确，见第一批报告 |
| 第一批加媒体预取、异步输出，启动缓存命中 | 628.95 / 639.20 / 613.64 | 627.26 | 预热和三次热态 MP4 全部精确 |
| DiT 拆包/几何块表/RoPE、VAE mean/末组/融合、CLIP 提前返回、Euler、媒体异步 | 640.84 / 609.42 / 615.34 | 621.87 | 286 个事件及四次成品全部精确 |
| 精简组合，去掉媒体预取/异步交接及 VAE stream_blend | 625.08 / 612.47 / 616.48 | 618.01 | 预热、三次热态各自 121 帧编码前摘要与 MP4 精确 |

三轮媒体组合的 DiT 分别为 418.6、422.0、418.7 秒，Condition 为 82.5、82.9、69.8 秒，Decode 为 121.8、128.1、118.6 秒。同卡第一批三轮约为 416、65、110 秒。不同轮次的主机负载和缓存策略共同变化，不能从这两个批次分离预取本身的增量。[媒体组合热测与环境](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/benchmark/comparison.json)

完整单卡组合的标准差为 16.70 秒，三次中位数 615.34 秒，启动到 ready 为 124.76 秒。全部请求结束后，正在运行的 shell 脚本因其源码被编辑而在汇总处退出。四份成品、sidecar 与 results.json 都已落盘，对这些原始产物再次执行冻结基线比较通过。基准启动器现先冻结验收脚本并在启动前读入收尾命令。[单卡三轮报告](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/final-benchmark/comparison.json)

单卡精简组合的热态中位数 616.48 秒，标准差 6.44 秒，慢于已冻结的第一批配置 596.56 秒。上述对比复用此前同卡数据，多轮同时段的其他 GPU 工作会争用主机资源，不能作为交错配对的单开关效应。单卡延迟对照采用第一批冻结源码和两个环境变量。此次运行的其余优化均可按环境开关复现。[精简组合实测](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/lean-benchmark/comparison.json) · [第一批单卡环境](r1_single.env) · [第一批源码指纹](../../../../../output_results/vsr_wan21_14b/dit-batch-r1-5VlGZ7/benchmark/source.sha256)

另以先前精确通过 R1 的原生版本生成独立素材的冻结输出。单卡完整组合用同一 worker 顺序运行 1、2、32、33、34、61、62、150 帧，再切回首个 1 帧请求，合计 376 帧、997 个 trace 事件。两种方向、四个 seed、九次输出的所有事件和 MP4 均精确匹配。2K 专用算子的覆盖另以 121 帧生产桶核算。[留出集协议](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/holdout/protocol.json) · [逐请求结果](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/holdout/candidate/quality.json)

## 双卡单片

| 配置 | 带 trace 的服务处理 / 首写，秒 | 峰值 allocated，DiT / VAE GiB | 跨卡有效张量 |
| --- | --- | --- | --- |
| 同一 worker 单 GPU，逐窗 | 721.18 / 188.38 | 32.94（共用） | 0 |
| 两卡分阶段，逐窗串行 | 691.37 / 168.29 | 15.61 / 32.39 | 177.16 MiB |
| 两卡分阶段，五窗有界重叠 | 526.02 / 244.05 | 15.71 / 32.36 | 177.16 MiB |

以上三次为首片带 trace 的质量运行，均通过 286/286 事件、121 帧编码前 RGB 和成品 SHA-256 精确比较。重叠模式先完成五窗的编码与视觉条件，再让下一窗 DiT 与上一窗解码并行。它缩短全片用时并推迟首写。运行时只设置一个 SGLang worker，向容器传入两张可见 GPU，DiT 使用第一张，VAE 与视觉编码使用第二张；设备索引按容器内编号。启动同一 R1 服务时可通过 Docker 的 `--env-file` 载入组合。恢复逐窗单卡可移除该环境文件并重启 worker。[双卡配置](r1_stage_overlap.env) · [串行记录](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-split/full.json) · [重叠记录](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-overlap/full.json)

## 轻精度候选与回归

全层 FP8 FFN、仅最后一层 FP8 FFN、首个 LayerNorm 与调制融合、文本 padding 等价折叠都在 2K 主片实测。每种模式均通过计数器确认执行；即使仅改变最后一层，编码前首窗也已有超过 4 的通道误差。没有较宽门限的人工放行。阈值只用于验收，原来的无损基线及哈希对照仍保留。[四个候选的逐帧结果](light_execution_results.md)

共享路径另跑完整 R0 整帧解码，按相同请求序号对照冻结 R0，286 个事件、121 帧编码前 RGB 与成品 SHA-256 全部一致。R0 的历史请求间重复性问题仍按相同请求序号解释。[R0 对齐](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/r0/alignment.json) · [R0 文件核验](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/r0/results.json)

HTTP 回归 20/20 通过。使用常驻 worker 从提交至客户端下载完毕，本地路径 686.37 秒，HTTP URL 641.99 秒；两份带音轨的 121 帧 MP4 均与各自冻结参考逐字节相同。运行中的长片在进度 11% 时发出 DELETE，已确认结束且未交付半成品，同一 worker 随后正常交付完整请求。测试使用本地 HTTP fixture 和 mock 对象存储。首轮夹具错误地等待服务未公开的 stage 字段；改为以公开进度判断后重新跑了全套。[HTTP 结果及计时](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/http-retry/checks/results.json)

最终工作树在单 L40S 上通过 115 个测试和 39 个子测试，唯一要求两张可见卡的测试在相同源码快照上用两张卡独立通过。首轮的三个共享权重测试把 CUDA 锁页映射建在容器 overlayfs，残留错误又影响同进程下一项测试。将测试映射放到 tmpfs，独立重测原四项 4/4 通过，随后整套通过。[含最终设备路由的单卡 pytest](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/final-unit-route.log) · [双卡故障恢复 pytest](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/full-tile-fault.log)

在两个真实 CUDA 设备上，同时确认 GPU1 的上一窗解码卷积和 GPU0 的下一窗 DiT 已执行后，触发取消。生产 2K 路径清除了异步线程、future、CUDA 流和临时文件，同 worker 写回同一输出路径的 121 帧成品、编码前 RGB 与 286 个 trace 事件再次精确一致。小桶 576×1024 的原重叠路径也能复现自己的输出，但相对其冻结参考，编码前 1/34 帧超限（max 26），交付 34/34 帧超限（max 27）。据此将双卡路径的准入限制在已验证的 R1 配方。[2K 取消及恢复观测](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-cancel-r1/observations.json) · [2K 恢复 trace](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-cancel-r1-trace.json) · [小桶原结果](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-cancel/requests.json)

最终路由在同一个已经配置两张 GPU 的 worker 上实测。先处理 caption34（34 帧，VAE/CLIP 实际移回主卡），再切到已准入的 2K 五窗（121 帧，开启双卡重叠），最后回到 caption34。两次小桶跨卡激活传输均为零。三次分别对齐 103、286、103 个事件，189 帧编码前 RGB 及三份 MP4 均与各自冻结参考逐位一致。用户可从 sidecar 的实际设备、阶段重叠状态和回退原因核实每个请求的路由。[逐请求成品](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-mixed/requests.json) · [路由验收](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-mixed/alignment.json) · [完整 trace](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-mixed-traces.json)
