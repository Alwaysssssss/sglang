# Wan2.1 14B 无损推理加速

**同一张 L40S 上，121 帧 R1 热态请求从 658.42 秒降至 602.85 秒，每片节省 55.56 秒（8.44%）。** 首片节省 39.05 秒（5.71%）。两版都使用已经融合 RoPE 的代码、相同 student、seed 42、五窗三步与 960/128 解码网格。每版启动独立 worker，依次跑一次首片和一次热态；端到端计时不含模型加载。这是单段视频每种状态各一次的同卡观测。[完整对照数据](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/comparison.json)

| 指标 | 更新前首片 | 更新后首片 | 更新前热态 | 更新后热态 |
| --- | ---: | ---: | ---: | ---: |
| 完整请求（秒） | 683.70 | 644.65 | 658.42 | **602.85** |
| DiT 三步累计（秒） | 481.37 | 438.49 | 464.45 | **423.44** |
| VAE Decode（秒） | 123.74 | 123.89 | 114.14 | 112.76 |
| 首次写帧（秒） | 170.71 | 162.28 | 138.24 | 126.92 |
| 整片 PyTorch 峰值分配（GiB） | 34.15 | 34.15 | 34.15 | 34.15 |

热态 DiT 节省 41.01 秒。对两个实现各自在同一卡上顺序测量，调制、残差、mask 和缓存策略作为一组更改，端到端差值也包含其他阶段的波动。末窗结束记录的 VAE cache 从 33.99 降至 24.35 GiB，差值 9.64 GiB 对应最后一组之后省去的 encoder 状态回存。整片峰值仍出现在更早的阶段。[更新前各窗](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/baseline/repeat.json) · [更新后各窗](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/candidate/repeat.json)

**无损验收。** 两个首片请求的 121 个编码前 RGB24 逐帧 SHA256 均匹配冻结 trace。首片和热态共四份 MP4 均与冻结 R1 逐字节一致，SHA256 为 `e46628b4268642d9a40cf326ff1ffa2dc27053d1af9a108eab6bb8fb79061fe4`，其中包含 121 帧 2508×1440 H.264、24 FPS 和 220 个 AAC 包。另在 GPU 6 做了 R0 常规解码的 33 帧 576×320 冒烟对照，编码前 RGB 和两份成品也相同。R0 此轮覆盖该短片配置。[更新后逐帧指纹](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/candidate/first-rgb.sha256) · [媒体属性](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/candidate/ffprobe-full.json) · [热态 R1 成品](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/candidate/repeat.mp4) · [R0 更新前](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/r0-baseline/first-rgb.sha256) · [R0 更新后](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/r0-candidate/first-rgb.sha256)

本机镜像为 `sglang-vsr-wan21-14b:20261130-lossless`，可沿用现有 `restore` 或 `serve` 参数。镜像内 Wan21 包的所有 Python 文件已与工作区逐个核对 SHA256，镜像内 74 项测试通过。整片测量使用相同运行时代码的隔离快照，基线和候选都只在测试副本的 writer 中加入了首片 RGB 哈希采集。[使用说明](../wan21_14b_usage.md) · [镜像 ID](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/candidate-image-id.txt) · [镜像测试日志](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/image-tests.log) · [整片运行脚本](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/run.sh)

两组 R1 的四个请求和验证脚本均成功结束。两次关闭本地 worker 时均触发了框架的超时强制回收，随后确认 GPU 5 已无残留计算进程。请求耗时统计截止于成品返回。[基线运行日志](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/baseline/run.log) · [优化版运行日志](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/candidate/run.log)

## 实现及适用范围

这次以已经融合 RoPE 的 SGLang Wan21 为基线。正常的 Wan21 CLI、Python 和 HTTP 请求共用 `Wan21VSRPipeline`，三项改动在各自满足条件时自动使用。模型权重、三步 bridge Euler、逐窗前缀、VAE 解码网格、校色和编码参数均沿用同一份配置。[推理入口](../../../../../python/sglang/multimodal_gen/runtime/pipelines/wan21_vsr_pipeline.py)

- **逐帧调制和门控残差。** 在 DiT 自注意力和分块 FFN 中，用 Triton 单次遍历实现逐帧 FP32 缩放、加法和最终 BF16 写回。归一化继续走原算子。关闭乘加收缩以保留乘积的 FP32 舍入，按各帧参数的真实步幅寻址。快速路径适用于 NVIDIA SM80 及以上、无梯度、满足布局和精度要求的输入，其余输入走原 PyTorch 表达式。[DiT 调用点](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py) · [Triton 内核](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/framewise_kernel.py)
- **全局稀疏注意力。** 无梯度且 PyTorch 支持时，使用 `compute_q_blocks=False` 跳过反向索引构造，保留原有满宽 KV 索引、动态 top-k、块顺序与尾块长度。梯度路径和旧版 BlockMask 接口继续使用默认行为。[全局层实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sparse_attn.py)
- **末窗编码缓存。** 当 VAE cache 配置为卸载时，最后一个镜像组也完成编码后，直接重置独立的 LQ encoder 流。此时后续阶段只读已经生成的 LQ latent，前面各窗仍按原顺序 park/load。输出 decoder 流保留自己的时序状态。[请求生命周期](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py)

## 算子对照

在 L40S 上生成与 2K 相同形状的输入，窗口有 9 个 latent 帧，每帧 14,400 个 token，宽度为 5,120。FFN 主分块为两帧，尾块为一帧。各实现预热后交替计时七轮。两条路径在表内每种形状的全部 BF16 输出上逐位一致。[原始时间与峰值](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/framewise.json) · [回放脚本](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/bench_framewise.py)

| 运算 | 9 帧，原版 → 融合 ms | 2 帧，原版 → 融合 ms | 1 帧，原版 → 融合 ms | 9 帧新增峰值，原版 → 融合 GiB |
| --- | ---: | ---: | ---: | ---: |
| 逐帧调制 | 21.85 → 6.05 | 4.85 → 1.42 | 2.53 → 0.76 | 4.94 → 1.24 |
| 门控残差 | 38.00 → 6.20 | 8.51 → 1.47 | 4.32 → 0.79 | 7.42 → 1.24 |

专项回归覆盖跨帧切片、非对齐宽度、批量、梯度回退和乘积舍入后恰好抵消的输入。全局掩码测试另核对有梯度与无梯度的前向块索引。Wan21 相关测试共 74 项通过。[逐帧回归测试](../../../../../python/sglang/multimodal_gen/test/unit/test_wan21_vsr_framewise.py) · [测试日志](../../../../../output_results/vsr_wan21_14b/lossless-E7aBJX/tests-validated.log)
