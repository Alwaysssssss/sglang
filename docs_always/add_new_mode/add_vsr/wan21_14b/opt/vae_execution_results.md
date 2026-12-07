# Wan2.1 14B 五窗 VAE 与 CLIP 候选

本批使用同一份 121 帧 R1 冻结样例。解码五窗分别消费 9、7、7、7、1 枚最终 HQ latent，画布 2560×1440，六个 960/128 空间块，BF16 VAE，开启 prefetch。参考五份 HQ 文件按 SHA-256 核验，每次解码后逐帧比较 121 个裁切前 FP32 哈希。生成 RGB24 时复用服务中的裁切、每帧均值/方差校色、取整和格式转换，对齐冻结样例的 2508×1440 RGB。计时只覆盖解码，校色和回读在计时区间外。[五窗回放](../benchmark_decode_replay.py) · [历史基线原始数据](../../../../../output_results/vsr_wan21_14b/decode-replay-BOcXs6/final-record.json)

| 实验开关 | 改变的操作 |
| --- | --- |
| `stream_blend` | 独立解出每个 latent 后，立即乘原 FP32 权重并累加到该窗对应时间切片。每个像素仍按原空间块遍历顺序累加。 |
| `reuse_history` | 普通因果 Conv3d 在计算流读完旧历史后，复用形状和 dtype 相同的两帧历史槽。单帧步先保留旧末帧，再写入新帧。上/下采样专用时间卷积继续原路径。 |
| `hot_tile` | 每窗保留左上块的 decoder 历史在 GPU，其他五块继续按配置卸载。 |
| `terminal_history` | 最后一组读入之前的卷积状态，跳过生成下一组所需历史。解码只在已有 terminal 或 prefetch 策略判定该块完结时生效。 |
| `decoder_layout` | 仅转换解码器的 Conv3d 权重为 channels_last_3d。 |
| `decoder_benchmark` | 单 worker 在每次 decoder forward 内开启 cuDNN 搜索，返回或异常时恢复先前值。 |
| `decoder_pad` | 将解码器的空间对称补零交给 Conv3d，继续显式处理时间轴的因果补齐及历史拼接。 |
| `decoder_compile`、`encoder_compile` | 编译对应模块的 forward，静态形状，关闭隐式 CUDA Graph。外层的时序、缓存卸载和空间融合仍由原循环执行。 |
| `mean_only` | R1 编码器末端的 1×1×1 posterior 投影仅计算前 16 个 mean 通道。 |
| `SGLANG_WAN21_VSR_CLIP_EARLY_EXIT=1` | 使用模型的原始 embeddings、前置 LayerNorm 和倒数第二层为止的视觉 encoder 层，直接返回目标特征。 |
| 回放参数 `--group-windows` | 对已冻结 HQ 按 1+2+2 窗解码，保留每块自身的因果状态。用于离线调度实验。 |

VAE 参数通过 `SGLANG_WAN21_VSR_VAE_EXPERIMENT` 按逗号组合，空值保留正常服务配置。单卡回放在 GPU 6 的 L40S 上运行，复用已保存的原算法输出和历史耗时。编码与 CLIP 的独立回放从同一输入视频顺序解码，包含最后六个镜像组，逐组检查输入像素、37 组 LQ latent 和五个 CLIP 特征的 SHA-256。[模型开关](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/vae_experiments.py) · [编码与 CLIP 对齐](benchmark_condition_replay.py)

## 首轮实测

每行是一个新进程的第一遍完整五窗，计入首次卷积选核。基线取自历史记录。冻结 prefetch 同卡首遍为 123.90 秒，三轮热态中位数为 113.26 秒。下表耗时仅用于筛选组合，其他卡同时执行了 DiT 和视频编码。峰值为当前回放进程的 PyTorch allocated 显存。[执行环境与原始记录](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/run-one.sh) · [热态历史分布](../../../../../output_results/vsr_wan21_14b/decode-replay-BOcXs6/summary.json)

| 五窗候选 | 解码秒 | 峰值 GiB | FP32 不同帧 / 121 | RGB24 不同帧 / 121 | 最差帧 MAE | 最低 PSNR dB | 最大通道差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [逐组融合 + 一块留卡 + 最终历史裁剪](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/stream_blend,hot_tile,terminal_history.json) | 118.67 | 19.39 | 0 | 0 | 0 | ∞ | 0 |
| [只搜 cuDNN](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/decoder_benchmark.json) | 139.36 | 15.46 | 121 | 121 | 0.13246 | 56.55 | 23 |
| [只改 Conv3d 布局](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/decoder_layout.json) | 111.59 | 14.67 | 121 | 121 | 0.13235 | 56.56 | 21 |
| [cuDNN 搜索 + 布局](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/decoder_layout,decoder_benchmark.json) | 125.23 | 14.67 | 121 | 121 | 0.13048 | 56.64 | 23 |
| [隐式空间补齐](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/decoder_pad.json) | 126.88 | 15.45 | 121 | 121 | 0.12824 | 56.71 | 17 |

保留左上 tile 的组合将缓存双向搬运从 194.83 降至 162.36 GiB，多占约 3.94 GiB 显存。三种选核/布局组合均未通过无损门限。编码端 `mean_only,terminal_history` 与 CLIP 提前返回合测，37 组预处理像素、37 组编码 latent、5 份视觉特征全部匹配冻结指纹。37 次编码累计 50.76 秒，5 次 CLIP 调用累计 0.80 秒，包含首次调用。[编码与 CLIP 每次对齐](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/condition.json)

隐式补齐还按原服务协议输出了成品 MP4。两份视频均有 121 帧，媒体字段一致，220 个音频包的时间与内容相同。编码后的 121 帧均有差异，最差帧为第 120 帧（从 0 计），MAE 1.6609，PSNR 40.53 dB，SSIM 0.98126。全片最大通道差为 25。该候选未加入无损组合。[成品逐帧质量](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/decoder_pad-delivery.json)

本轮采用用户指定的逐帧门限。编码前 RGB 与成品解码 RGB 均须满足 SSIM ≥ 0.985 且最大绝对通道误差 < 5。SSIM 沿用项目比较器，R/G/B 分通道使用 11×11 高斯窗、σ=1.5，裁有效区域后取均值。任一帧任一通道误差达到 5 即判定失败。三个布局/选核候选和隐式补齐在编码前均已越界。FP32 与 RGB24 相同的候选仍需核对成品、实际输入桶和留出素材。

环境为 PyTorch 2.11.0+cu128、cuDNN 91900、Transformers 4.57.3。GPU 6 功耗上限 350 W，驱动 595.84。[设备记录](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/device.csv) · [镜像 ID](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/image-id.txt) · [VAE/CLIP 权重与配置摘要](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/vae-weights.sha256)

## 离线合并相邻窗口

以 1+2+2 组合解码，按原五个交付窗分别校色并重封装。121 个 FP32 帧、121 个 RGB24 帧和完整 MP4 均与冻结结果逐位相同。五窗缓存搬运从 194.83 减少至 97.41 GiB，峰值从 15.46 增至 16.73 GiB。本轮三个解码组耗时 50.83、50.72、26.72 秒，合计 128.28 秒。首遍耗时未见稳定优势。该次实测支持在缓存带宽受限的离线场景试用。[逐组耗时与双层画质门限](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/grouped.json) · [交付 MP4](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/grouped.run0.mp4)

## 编译边界

Decoder 整模块静态编译生成 6 张图，Dynamo 记录 0 次 graph break，第二遍图数保持 6。空编译缓存首片 230.46 秒，热片 88.09 秒，峰值 17.55 GiB。热态比历史 prefetch 中位数短 25.17 秒，但两次运行的 121 个 FP32 帧与编码前 RGB 均偏离基线。两次 MP4 的 SHA-256 彼此相同。编码前最大通道差 23，最差帧 MAE 0.20784（第 120 帧），未通过用户上限。此项和单独的隐式补齐均未达标，停止两者的叠加实验。[编译回放逐次门限](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/decoder_compile.json) · [实际重编译 guard](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/decoder_compile.log)

Decoder 编译成品的最差帧为 120，MAE 1.67988，PSNR 40.45 dB，SSIM 0.98098。全片最大通道差 28。121 帧均已比较，媒体字段和 220 个音频包一致，成品也未通过轻微差异门限。[成品逐帧统计](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/decoder_compile-delivery.json)

Encoder 静态编译跑了两次 37 组，首遍编码累计 171.56 秒，热遍 52.86 秒，4 张图、0 次 graph break，峰值 allocated 37.22 GiB。两次的全部 37 组输入像素、5 份 CLIP 均准确，编码 latent 从第 0 组就出现差异，37 组均有变化，最差组 latent MAE 0.002674、最大绝对误差 0.08594。其热态编码时间高于本批已逐位对齐的 mean-only 组合首遍 50.76 秒。latent 差异须经过三步 DiT、VAE 和编码器形成成品，才能计算用户规定的逐帧 RGB 门限。[两次编码的逐组时长与误差](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/condition-compile.json)

已有四种缓存策略的测量也采用该输入、网格和精度对齐。历史 none、blend、prefetch 热态中位数为 117.69、124.50、113.26 秒。独立 terminal 热样本为 109.62、115.06 秒，该轮自身的 none 为 111.18、110.62 秒。由于采样窗口和机器负载不同，本批采用历史 prefetch 作为部署配置参照，不合并两轮的时长分布。[三模式原始汇总](../../../../../output_results/vsr_wan21_14b/decode-replay-BOcXs6/summary.json) · [terminal 与 none 原始回放](../../../../../output_results/vsr_wan21_14b/vae-three-CWIJnL/decode-replay.json)

## 双卡阶段的适用范围

以 A 卡运行 DiT、B 卡运行 VAE/CLIP 时，布局、隐式补零与区域编译绑定到 B 上已加载的编码器或解码器实例。mean-only 仅在 R1 编码端生效。复用、留卡和最终状态由每个请求的 StreamingVAE 持有，预取拷贝流显式绑定 VAE 设备。视觉特征在 B 计算后拷回 A 执行图像条件投影。解码取消信号在每个空间块与每个 latent 开始前检查。缓存卸载 auto 依据实际放置 VAE 的设备容量判定。cuDNN 搜索会切换进程级设置，串行返回时恢复原值。为保持 A 卡卷积设置独立，显式请求 `decoder_benchmark` 与异步阶段重叠时启动校验会报错。该候选已经因像素超限淘汰。[阶段放置](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py) · [交接与取消](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py) · [VAE 配置](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/vae_experiments.py) · [双卡阶段专用快照摘要](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-source.sha256)

编码器编译同时出现 latent 漂移和热态耗时增加，停止在编码回放这一层。该候选未做闭环输出，编码前和成品 RGB 门限均未判定。

## 稳态卷积历史

独立开启 `reuse_history` 时，只在当前卷积已消费旧值、两帧历史槽的设备、类型和形状匹配时覆盖原槽。复制量按实际写入原槽的字节统计，其中包含仍须执行的设备内复制。该数字不能当作总显存带宽或 PCIe 字节的下降量。

| 测量边界 | 复用槽次 | 写回原槽 GiB | 秒 | 峰值 allocated GiB | 精度 |
| --- | ---: | ---: | ---: | ---: | --- |
| [五窗解码](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/reuse_history.json) | 5,220 | 688.33 | 140.44 | 15.13 | 121 FP32、121 RGB24、MP4 SHA-256 完全一致 |
| [37 组编码与 CLIP](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/condition-reuse.json) | 770 | 333.09 | 50.77（编码） | 31.04 | 37 组输入、37 个 LQ latent、5 份视觉特征完全一致 |

相对已有 prefetch 回放，decoder 节约约 0.33 GiB 分配峰值，首遍多用 16.54 秒。目前保留作显存容量选项。编码回放的 50.77 秒与精确 mean-only 组合的 50.76 秒接近。单帧/四帧历史、空间补齐、末次状态、跨请求 reset、取消、双卡配置隔离及不同设备容量的回归共 9 项通过，已有 12 项流式回归通过。[专项回归](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/stage-fixtures-final.log) · [已有回归](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/vae-cpu-compat.log)

## 单个空间块留卡

在已有的 prefetch 上单独开启 `hot_tile`，左上块跨窗常驻 B 卡（单卡回放即 GPU 6），其余五块继续卸载。冷遍 123.52 秒，三个热样本分别为 116.56、109.48、104.82 秒，热中位数 109.48 秒。每次都重新读出并比较全部 121 个 FP32 帧和 121 个编码前 RGB，随后用原编码参数交付并对齐 MP4。四次均与冻结文件逐字节相同，编码前与成品解码的最大通道误差为 0，最差 SSIM 为 1。[四次逐帧及成品记录](../../../../../output_results/vsr_wan21_14b/vae-experiments-20261201/hot_tile-hot.json)

与已有 prefetch 热中位数相比，观测差为 3.78 秒，当前样本范围横跨历史中位数。每片缓存搬运从 194.83 降至 162.36 GiB。峰值 allocated 显存从 15.46 增至 19.51 GiB，最大 reserved 为 33.79 GiB，decoder 锁页缓存 20.29 GiB，按窗采集的最大进程 PSS 为 32.45 GiB。显存宽裕且主要压力来自缓存搬运时，可使用该配置；采用前应确认服务同卡 DiT 峰值、热态整片和多请求重复性。普通部署保持原 prefetch，避免把独立回放的计时波动计入服务收益。

## 组合实验的请求参数与计数

服务端在 `vae_stream_tiling=decode` 时读取 `SGLANG_WAN21_VSR_VAE_EXPERIMENT=decoder_compile`，`SGLANG_WAN21_VSR_CLIP_EARLY_EXIT=1` 控制 eval 模式的视觉编码器。HTTP `POST /v1/videos/restorations` 请求体顶层可传 `"x264_preset":"fast"`，Python 使用 `restore(..., x264_preset="fast")`，CLI 使用 `restore --x264-preset fast`。省略此参数或显式传 `slow` 都使用原 preset。源视频容器为 WebM 时 writer 使用 VP9，报告中的 `output_encoder_preset` 为 `null`。[请求定义](../../../../../python/sglang/multimodal_gen/runtime/entrypoints/openai/wan21_vsr_api.py) · [编码配置](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py)

完成的请求将实际使用的 `output_encoder` 和 `output_encoder_preset` 写入 sidecar。五窗 2K 样例解出 31 枚 latent，每枚分六块，编译 wrapper 成功返回应累计 `compiled_decoder_calls=186`，五个窗口应有 `clip_early_exit_calls=5`。两者都按本请求开始以来的增量统计。FP8 有单独的逐步命中计数。单卡逐窗模式的 `resources` 记录 DiT 设备分配峰值 `peak_allocated` 与窗末保留量 `reserved`，单位为字节。媒体异步、窗口分组或跨卡模式还记录 `peak_reserved`、`vae_peak_allocated`、`vae_peak_reserved`。[请求统计](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py) · [FP8 命中验证](verify_light_hits.py)

在 native 计时驱动上显式指定 `--cases benchmark --no-trace --candidate-quality-reference /reference` 可核对同一 worker 连续四次请求的数值漂移。`/reference` 包含冻结的 `full.mp4` 和 `trace/full`，当前候选先完成的双端逐帧报告放在 `native` 的同级目录 `quality/alignment.json`。计时包含 writer 向 tmpfs 复制本次真实 RGB24 的开销，逐帧哈希、FFmpeg 解码和 SSIM 计算在计时结束后执行。121 帧 2508×1440 的样例每次使用约 1.22 GiB tmpfs，比较结束即释放。

每次请求均产出 `native/<case>.alignment.json`。实际预编码帧的有序 SHA-256 和 MP4 的 SHA-256 与初次候选均相同时，`method=reused_quality_report`，该次报告沿用已实测的两组逐帧数值。任一指纹变化时，`method=recomputed`，两组逐帧指标均重新对照冻结的 SwiftVR。`passed` 综合两端逐帧门限和媒体结构，`results.json` 的 `candidate_quality_passed` 与其一致。显式候选模式在质量超限后继续收集其余热样本，比较过程出错会记入 `candidate_alignment_error` 并以非零状态退出。[计时驱动](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/verify_suite.py) · [逐请求核验](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/candidate_alignment.py)
