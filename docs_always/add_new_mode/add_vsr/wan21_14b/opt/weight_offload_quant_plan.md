# DiT 权重卸载、主存与量化计划

本计划有两个独立目标。降低延迟时以计算流等待权重的秒数和整片耗时决策；提高同机可部署副本数时以服务就绪、连续请求后的主机 PSS 及整机可用内存决策。两者均报告 VAE Encode/Decode 与 DiT 的显存峰值。当前 R1 使用 BF16、常驻 0 层和预取 1 层，约 30.09 GiB 是 block 权重的有效锁页张量，约 33.99 GiB 是五窗样例中的 VAE 缓存锁页张量；实际 RSS 还包括分配器大小取整和运行时开销。[使用配置](../wan21_14b_usage.md) · [历史 R1 资源](../../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/native/benchmark_2.json)

## 第一阶段　BF16 权重的传输与驻留

1. **实测暴露等待。** 在同卡真实首窗、中窗、末窗记录每层预取提交和完成、计算可开始及实际开始时刻、H2D 计数、worker 的 RSS/PSS、锁页分配和 CUDA allocated/reserved。先取当前 0/1 基线；再单独试开启重叠预取、增加少量常驻层、或加深预取，每轮只改一项。以最重 Encode 的峰值和下一窗重新载入一起验收。历史上常驻 20 层虽降低 H2D，首窗三步却从 100.56 变为 113.59 秒。[同窗策略数据](../../../../../output_results/vsr_wan21_14b/dit-policy-r1-t4vNgc/measurements.jsonl) · [卸载器](../../../../../python/sglang/multimodal_gen/runtime/utils/layerwise_offload.py)
2. **分离图文 K/V 权重。** A 沿用按层整包；B 只复用每层投影结果；C 在 B 上把文本 K/V 和图像 K/V 从 block 热包拆出。固定文本在 worker 初始化时投影一次，图像结果在本窗第一步算出并跨三步复用，换窗即失效。记录 A/B/C 的实际 H2D、计算流等待、新 cache 占用、首片和热态整片。理想 0 常驻模型可少传约 97.66 GiB/片，全层 BF16 图文 K/V 缓存约 601 MiB。先做文字包再加图片包，检查每个参数都归属唯一数据包，以及异步复制完成后的权重与模型版本匹配。[交叉注意力](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py) · [历史计算预算](optimization_evidence.md)
3. **约束锁页容量。** 对单 worker 比较默认整层锁页与 `SGLANG_VIDEOEDIT_OFFLOAD_PINNED_MB` 的受限 staging。根据机器预算和层大小选两档限额，分别计 pageable→pinned 的 CPU 复制、pinned→GPU 的时间、缺页、RSS/PSS 及热态吞吐。对多个同版本 worker，独立比较各自持有权重与 `SGLANG_VIDEOEDIT_SHARED_CPU_DIR` 的内容寻址只读共享。沿用卸载器要求的本地 tmpfs，共享方案和 staging 方案分开启动。记录总 PSS、tmpfs 大小、启动时峰值与两个请求并发时的 H2D 竞争；验证单进程退出、重启和不同权重版本共存。[开关与互斥约束](../../../../../python/sglang/multimodal_gen/runtime/utils/layerwise_offload.py) · [共享权重实现](../../../../../python/sglang/multimodal_gen/runtime/utils/shared_cpu_weights.py)
4. **按阶段分配显存。** 若 Denoise 有明显空余，回放在 DiT 期间多留层、Decode 前按实际消费者释放的策略。若主耗时在 VAE 缓存搬运，转试少量热 tile 留卡。每轮只改变一种驻留对象，验证首窗至末窗以及取消后的下一片，记录节省的暴露等待和分配重试。跨 GPU 型号时先复现相同卸载配置，再开全驻留比较。

第一阶段可以独立交付无损配置，包括镜像、环境覆盖项、最大可承载桶、冷/热内存和输入输出哈希。常驻参数或主存策略若只节约容量，应按每机吞吐与容量给出适用场景。若带来输出差异或无收益，恢复原分包、0/1 驻留策略及当前私有权重。

## 第二阶段　低精度计算与打包传输

Wan21 当前入口固定 DiT/VAE 的 BF16 配置，并拒绝通用 transformer 量化。下表各项均需要加载器或算子适配；从已合并 LoRA 的冻结 BF16 权重派生只读工件，保存模型指纹、量化方法、分组、scale 类型与布局。保持 VAE、CLIP、T5、归一化、softmax、top-k 打分及 Euler 更新为当前精度。用独立视频做校准和验收，覆盖三步、前缀、暗部、文字和高频运动。[入口约束](../../../../../python/sglang/multimodal_gen/runtime/pipelines/wan21_vsr_pipeline.py) · [计算与搬运预算](../inference_cost_analysis_20261130.md)

| 触发条件 | 最小实施单元和对照 | 继续或回退依据 |
| --- | --- | --- |
| FFN GEMM 占主要 GPU 时间 | 选一个 block 的两个 FFN 矩阵，在真实 14400、28800 行输入上比 BF16 与 FP8 W8A8。用相同编译策略，记录 scale、重排、GEMM、转换和完整分块。按目标内核实际支持的粒度比较动态 per-tensor 与静态校准，可再测每通道或每行 scale。 | 确认目标卡命中低精度核，统计溢出、层输出和三步漂移。单层通过再扩至全部 FFN，自注意力、交叉注意力的投影逐组加入。可另试 INT8 W8A8。 |
| H2D 等待突出 | 离线打包 FFN INT8 W8A16（权重 8 位、激活 16 位）。依次比较 BF16、INT8 传输后在 GPU 解包、INT8 传输加目标内核直接消费。包括 scale、padding、反量化临时张量和工作区。 | 相同驻留层数下看真实 H2D、等待、GEMM 和整片秒数；后续再评估将省下的显存用于驻留更多层。理论上 FFN 每次整模遍历少传约 5.27 GiB，部署值需实测。 |
| INT8 后容量仍不足 | W4A16 从单个 FFN 投影开始，扫描目标内核支持的 group size，测打包利用率与激活误差；对离群通道或敏感层保留 BF16/INT8。可在画质未达标时另开 QAT 实验。 | 对比不同分组的实占字节、反量化时间和最差帧。按层保留混合精度回退表。 |
| attention 或 VAE cache 成为剩余热点 | 保持 BF16 基线，分别对 QK 或 AV 单独试低精度；对 VAE 因果缓存另试按通道压缩传输，GPU 还原后连续解五窗。同一轮只改变一个组件。 | 分别报告选块漂移、窗间误差放大与有效传输吞吐。VAE 还需算入压缩和恢复时间，与原缓存精度逐窗对照。 |
| 权重核确实支持结构化稀疏 | 在 FFN 单矩阵上单独试 2:4 剪枝、微调与实际打包，以同精度稠密基线对照，确认硬件执行所选稀疏核，再和低精度组合。 | 记录模型工件、算子覆盖、GEMM 和训练后留出集质量。无稀疏加速或出现画质退化时保留稠密工件。 |

## 整片验收与回退

无损调度逐位核对各步 latent、五窗 RGB 和同编码器配置下的成品。量化逐级检查真实层输出、全局选块变化比例、各步 velocity、前缀与末窗误差，再比留出片编码前 RGB、最终 MP4、字幕和闪烁。预先记录可接受的质量与资源预算；将质量合格的最快配置同原 BF16 以相同输入、同卡、同驻留方式交错跑至少三对，再比较与新增驻留策略的组合。独立记录每片净节省、模型就绪时间、首片和每机吞吐。模型清单和开关决定每层精度，原 BF16 工件可直接启动原路径。[整片验收对照](lossless_r1_20261201.md) · [历史量化与回退依据](optimization_evidence.md)
