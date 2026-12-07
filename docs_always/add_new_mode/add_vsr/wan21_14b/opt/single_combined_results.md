# Wan2.1 14B 单卡组合实测

在原 L40S 上复测同一 121 帧实验配置，三次热态整片平均 **520.61 秒**，中位数 **512.42 秒**。相对冻结 SwiftVR 的 695.08 秒，加速 **1.335×**；相对已对齐的单卡 SGLang 596.56 秒，加速 **1.146×**。原批次包含一次 145.57 秒的末窗停顿，原始三轮均值 **567.80 秒**保留在下表。随后在同卡单独开启 K/V 权重拆包，满足用户画质门限的最快已测单卡配置更新为 **587.53 秒/片**。[无损拆包实测](single_kv_tile_results.md) [复测审计](../../../../../output_results/vsr_wan21_14b/r1-tail-recheck-V3AmSD/comparison.json) · [原批次审计](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/comparison.json)

## 同卡复测与末窗分段

沿用原批次的冻结模型、请求、镜像、GPU UUID、编译缓存及精度参考。新 worker 完整预热一片后，连续跑三片热测。诊断副本在原有 CUDA 调用边界读取主机单调时钟，保留原有同步位置。下表给出末窗墙钟，异步提交的工作可以在最后的同步处完成。[复测命令](../../../../../output_results/vsr_wan21_14b/r1-tail-recheck-V3AmSD/run.sh) · [逐段原始值](../../../../../output_results/vsr_wan21_14b/r1-tail-recheck-V3AmSD/tail_comparison.json)

| 请求 | 整片秒 | 末窗阶段秒 | 清理 CUDA 缓存秒 | 流式解码调用秒 | 最终同步秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 预热 | 581.36 | 5.99 | 0.99 | 3.53 | 1.46 |
| 热测 1 | 512.42 | 3.48 | 0.54 | 1.56 | 1.38 |
| 热测 2 | 538.96 | 3.45 | 0.47 | 1.48 | 1.51 |
| 热测 3 | 510.45 | 3.23 | 0.58 | 1.16 | 1.49 |

复测三轮整片样本标准差为 15.92 秒。每次请求的 121 帧编码前 RGB 指纹和整份 MP4 哈希均与原质量轮一致，因而沿用原画质结论。三次复测末窗均在四秒内完成；第一次试验中具体哪个调用发生长等待，历史数据无法还原。[热测与逐次对齐记录](../../../../../output_results/vsr_wan21_14b/r1-tail-recheck-V3AmSD/native/results.json)

## 原批次的热态整片耗时

| 请求 | 整片秒 | 首写秒 | DiT 各积分区间合计秒 | 最后一窗解码秒 | 与质量轮的两端输出 |
| --- | ---: | ---: | ---: | ---: | --- |
| 预热 | 545.20 | 137.59 | 346.04 | 7.71 | 121 帧 RGB 指纹和 MP4 哈希相同 |
| 热测 1 | 508.91 | 109.29 | 348.98 | 4.10 | 相同 |
| 热测 2 | 530.36 | 125.56 | 366.11 | 3.21 | 相同 |
| 热测 3 | 664.13 | 111.65 | 357.13 | 145.57 | 相同 |

三轮中位数 **530.36 秒**，样本标准差 **84.11 秒**。第三轮末窗解码耗时升至 145.57 秒，同期主机出现内存压力，GPU 状态采样超时。三轮全计入均值。均值相对 SwiftVR 节省 **127.28 秒/片（18.31%）**，相对无损单卡节省 **28.76 秒/片（4.82%）**。每轮热测的 PyTorch 峰值分配均为 32.94 GiB。三轮均复用了编译缓存。[逐次耗时](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/native/benchmark.json) · [第三轮逐窗记录](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/native/benchmark_2.json) · [主机采样](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/host-samples.jsonl)

### 第三轮末窗的计时边界

同一末窗都从 117 帧写到 121 帧，消费 1 枚新 latent，运行 6 个空间 tile。扣除每轮各自的末窗阶段耗时，原三轮其余部分为 504.81、527.15、518.56 秒。第三轮相对前两轮均值多 144.50 秒，其中 141.92 秒（98.2%）落在末窗阶段。[三次整片记录](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/native/results.json) · [第三轮逐窗记录](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/native/benchmark_2.json)

冻结代码在同步完 DiT 后启动单卡 `decode_seconds` 计时器，覆盖 DiT 权重释放、`torch.cuda.empty_cache()`、VAE 历史搬运、tile 解码与融合、GPU 同步。独立的阶段日志也测到 145.57 秒。后续写出为 0.15 秒，封装为 1.70 秒；SSIM 和哈希核验在请求返回后运行。[冻结计时代码](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/timing-package/session.py) · [阶段日志](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/native/run.log)

04:14:27 UTC 的主机采样记录到内存 PSI 的 10 秒均值为 23.43%，同次 GPU 状态查询超时。三个末窗的 PyTorch 锁页分配器都没有新增宿主分配或释放，三个热样本都没有新增编译缓存文件。原始记录只覆盖整段墙钟和部分主机时间点，无法将 145.57 秒具体归到一次 CUDA 调用或主机回收操作。[主机证据及时间范围](../../../../../output_results/vsr_wan21_14b/r1-tail-recheck-V3AmSD/historical-host-evidence.json)

## 质量与实际执行路径

首个质量样本的 286 个 trace 事件齐全，音频包、输出几何和视频时间戳均对齐。用户门限为两个边界的**每一帧**都满足 SSIM ≥ 0.985，且最大 RGB8 通道差 < 5。两个边界各有 121 帧超过最大通道差限制。[逐帧误差及媒体对齐](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/quality/alignment.json)

| 质量轮边界 | 全片最低 SSIM | 全片最大通道差 | SSIM 低于门限 | 最大差超过门限 |
| --- | ---: | ---: | ---: | ---: |
| 编码前 RGB24 | 0.978898 | 156 | 3 / 121 | 121 / 121 |
| 成品解码 RGB24 | 0.962177 | 138 | 120 / 121 | 121 / 121 |

五窗共执行 15 个 Euler 积分区间，实际调用 DiT 14 次，最后两段使用的 velocity 指纹相同。14 次中合计 560 个层次、2,800 个 FFN 查询块执行 FP8，546 个层次执行融合 Norm1。每次的首层输入为非连续布局，使用普通 Norm1。VAE decoder 完成 186 次编译调用，CLIP 提前返回 5 次，编码器实际使用 `libx264 fast`。[逐层命中](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/quality/dit-hits.jsonl) · [请求统计](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/quality/full.json)

预热和三次热测各自完成 121 帧编码前逐帧 SHA-256 与成品 MP4 SHA-256 核验。四次均复现上述质量轮，五份成品同一哈希。精度报告逐次保存；220 个音频包逐包相同。[预热](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/native/warmup.alignment.json) · [热测 1](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/native/benchmark_0.alignment.json) · [热测 2](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/native/benchmark_1.alignment.json) · [热测 3](../../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/native/benchmark_2.alignment.json)

## 测量设置

同一张 350 W L40S 运行一个 worker。输入为固定的 121 帧、24 FPS 视频，seed 42，以 2560×1440 画布处理五窗，裁切为 2508×1440 交付。解码 tile 为 960，重叠 128，VAE 缓存卸载到 CPU，DiT 逐层卸载并预取一层。沿用已有 SwiftVR 热态均值 695.08 秒，以及已逐位对齐的单卡 SGLang 热态均值 596.56 秒。[SwiftVR 冻结基线](swiftvr_r1_baseline.json) · [SGLang 三次热测和精度记录](dit_batch_r1_20261201.md)

| 部位 | 实验配置执行的操作 |
| --- | --- |
| DiT | 窗内 K/V 缓存和权重拆包、几何块表、RoPE 缓存、全 40 层 FP8 FFN、可融合层的 Norm1 |
| 采样 | 复用输入缓冲、Euler 更新优化；仅在末窗最后一个区间复用上一区间的速度场 |
| VAE 与 CLIP | VAE 编码只计算 posterior mean、省去末组的下一组历史、解码缓存预取、静态编译 decoder；CLIP 计算到所需的倒数第二层 |
| 媒体 | libx264 编码，CRF 12，单请求选用 `fast` preset |

VAE encoder 静态编译和 BF16 FFN 编译在既有回放中均未缩短热态时间。不同的 decoder 布局和 cuDNN 选核会改变同一组卷积，单项收益不能相加。可选的 `hot_tile` 在独立解码回放中增加 4.05 GiB 峰值分配，三个热样本 104.82–116.56 秒跨过 prefetch 的历史中位数 113.26 秒。本次使用普通预取。文本 padding 折叠和跨窗 K/V + QKV 打包组合也无整片净收益证据。[VAE 实验](vae_execution_results.md) · [DiT 实验](dit_execution_results.md)

## 复现

部署用法见单卡 CLI、Python 和 HTTP 示例。变更模型侧开关需要创建新 worker。x264 preset 可以逐请求指定。[使用指南](../wan21_14b_usage.md) · [实验配置](r1_single_experimental.env) · [无损配置](r1_single.env)

```bash
bash docs_always/add_new_mode/add_vsr/wan21_14b/opt/benchmark_single_candidate.sh \
  "$PWD/output_results/vsr_wan21_14b/r1-combined-new" 5
```

脚本先跑一次全片 trace，按帧对齐编码前 RGB24 和 MP4 解码 RGB24，同时核对输出几何、音频包和时间戳。随后用新 worker 跑一片预热、三片热测；计时从提交请求到成品返回，包括 writer 将 RGB24 暂存至 tmpfs 的开销。每轮结束立即核对全部编码前指纹及 MP4；两者与首个质量样本匹配时复用逐帧指标，否则对照原始参考重新计算两端全部帧的 SSIM 和最大通道差。画质判定分别写到每轮的 `*.alignment.json`。质量不合格的实验也能获得端到端计时。[实验驱动](benchmark_single_candidate.sh) · [质量与速度汇总](summarize_single_candidate.py)
