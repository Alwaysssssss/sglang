# Wan2.1 14B R1 轻微数值差异档验收

**本批四个候选全部超出轻档门限。** 融合 Norm1、全层 FP8、仅末层 FP8、文本折叠均命中实际执行路径，且各自首窗就有编码前像素超过 4 级。发布配置继续使用 BF16 FFN、原 Norm1 和完整文本 K/V。四项均在主片阶段停止，未触发独立留出或热态性能测量。下列整片数据来自各候选独立的 121 帧质量运行。

对照使用已有的 SwiftVR 121 帧结果。主片在 1440×2560 画布上运行五窗，每窗三步，交付 1440×2508 RGB。每个候选都在已冻结的 R1 组合上单独开启一个开关。编码前 RGB24 和成品解码 RGB24 的每一帧均须满足三通道平均 SSIM ≥ 0.985、最大绝对通道差 < 5。报告保留所有帧的 MAE、PSNR、SSIM 和最大通道差。帧数、PTS、分辨率、色彩字段、音频包时间戳和内容要求一致。帧号从 0 开始。[主片与原算法摘要](swiftvr_r1_baseline.json) · [逐帧比较实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/compare.py)

## 主片实测

表中括号内为首次出现最差值的帧号，最后两列分别统计两条门限的超限帧数，每个边界共 121 帧。

| 候选 | 像素边界 | 最低 SSIM（帧） | 最大通道差（帧） | 最高 MAE（帧） | 最低 PSNR dB（帧） | SSIM < 0.985 | 通道差 ≥ 5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [融合 Norm1](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fused-norm1/alignment.json) | 编码前 | 0.997469（120） | 76（118） | 0.55624（120） | 46.701（120） | 0 | 121 |
| [融合 Norm1](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fused-norm1/alignment.json) | 成品解码 | 0.979642（120） | 74（119） | 1.79840（120） | 39.647（120） | 92 | 121 |
| [FP8 全层](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fp8-all/alignment.json) | 编码前 | 0.991154（120） | 169（119） | 1.27813（120） | 39.849（120） | 0 | 121 |
| [FP8 全层](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fp8-all/alignment.json) | 成品解码 | 0.973691（120） | 158（119） | 2.21823（120） | 37.171（120） | 120 | 121 |
| [FP8 第 39 层](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fp8-last/alignment.json) | 编码前 | 0.997266（120） | 95（117） | 0.58647（120） | 46.426（120） | 0 | 121 |
| [FP8 第 39 层](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fp8-last/alignment.json) | 成品解码 | 0.979439（120） | 84（117） | 1.81519（120） | 39.589（120） | 93 | 121 |
| [文本折叠](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fold-text/alignment.json) | 编码前 | 0.997414（120） | 72（118） | 0.55926（120） | 46.633（120） | 0 | 121 |
| [文本折叠](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fold-text/alignment.json) | 成品解码 | 0.979553（120） | 63（118） | 1.80105（120） | 39.632（120） | 93 | 121 |

- 融合 Norm1，总计 585/600 层命中，每步 39 层执行融合实现、1 层回退。结构核验通过，220 个音频包逐包一致。[逐步命中](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fused-norm1/trace/full/norm1-hits.jsonl)
- FP8 全层，实跑 600 层、3,000 个查询块。结构核验通过，220 个音频包逐包一致。[逐步命中](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fp8-all/trace/full/light-hits.jsonl)
- FP8 第 39 层，实跑 15 层、75 个查询块，其余 585 层按设计使用 BF16。结构核验通过，220 个音频包逐包一致。[逐步命中](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fp8-last/trace/full/light-hits.jsonl)
- 文本折叠，实跑 3,000 个折叠查询块、0 个回退查询块，压缩后长度（项数→调用数）为 76→3,000。结构核验通过，220 个音频包逐包一致。[逐步命中](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fold-text/trace/full/light-hits.jsonl)

四次运行均完成 286 个 trace 事件，两个边界各有 121 帧。融合 Norm1、全层 FP8 和末层 FP8 的首个差异均为第一个速度场，其前的条件输入与 SwiftVR 一致。文本折叠这次先在第 2 组 VAE 编码（索引 1）出现差异，37 组编码中有 36 组不同。第 1 组相同，输入像素事件相同，文本注意力随后实际使用了短表。该运行可以判定整个配置超限，编码器这部分差异在折叠执行之前就已产生，尚不能从这次整片比较单独确定折叠对画面误差的贡献。[折叠 trace](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/fold-text/trace/full/trace.jsonl) · [冻结 SwiftVR trace](../../../../../output_results/vsr_wan21_14b/reference-r1-controlled/trace/full/trace.jsonl)

## 核对执行路径

- FP8 用 E4M3 矩阵乘替换选定 block 的两次 FFN 线性层。2K L40S 主片每步有 40 个 block，每个 block 分 5 个查询块。全层候选应实跑 600 个 block、3,000 个查询块。仅末层候选应实跑 15 个 block、75 个查询块。
- 文本折叠逐层检查投影后末尾 K、V 的 BF16 位模式，只合并完全相同的连续后缀。已有真实首窗首步的 40 层均检出 437 项重复，512 项能缩至 76 项。缩短后的最后一个位置添加重复数的对数作为注意力偏置。计数器在实际执行 cross attention 后记录带偏置的查询块数、原长度回退数、真实压缩后长度。[首步实际逐层重复计数](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/worker.jsonl)
- 融合 Norm1 的守卫检查 shape、设备算力、dtype、步长及模型参数。逐步记录实际调用融合函数的 block 数。[FP8 与文本折叠计数实现](verify_light_hits.py) · [融合 Norm1 质量驱动](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/run-norm1.sh)

## 独立素材与性能口径

主片通过且路径命中后，以原始 SwiftVR 生成新素材的精度参考，使用相同权重和 seed 逐请求核验。留出素材包含暗场、纹理、字幕、动作及竖屏，覆盖 1、2、32、33、34、61、62、150 帧，末尾再次运行第一条请求。横屏生成 1440×2560，竖屏生成 2560×1440。已有 576×1024 的无损留出记录另存。此尺寸不能触发限定为 129,600 token 的 FP8 和 Norm1 路径。[留出驱动](verify_holdout.py) · [冻结输入校验和](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/holdout/input/inputs.sha256)

通过独立素材后，方可关闭中间张量 trace，运行完整预热和三次热样本。每个样本在 writer 逐帧匹配已通过门限的候选编码前 RGB SHA-256，写完后立即检查成品 MP4 SHA-256。比较脚本同时核对模型摘要、输入、窗口、步数、输出尺寸与帧率。轻档 writer 在计时区间内执行 CPU 哈希。原始 SwiftVR 性能使用冻结记录。[性能驱动](../benchmark_dual.sh) · [冻结参考核验](compare_frozen_r1.py) · [编码前哈希回归](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/light-gate-cpu.log)
