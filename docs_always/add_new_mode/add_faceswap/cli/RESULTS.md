# FaceSwap 服务实测与部署选择

[部署手册](DEPLOY.md) · [参数表](cli_parameters.md) · [逐项计时和质量 CSV](RESULTS.csv) · [八卡明细](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/measurements.csv) · [12 月 17 日批次](../../../../outputs/faceswap/cli-20261217T072700-1lEm/) · [12 月 18 日八卡补测](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/) · [对齐证据](../../../../outputs/faceswap/cli-20261217T072700-1lEm/trace-summary.json)

2026-12-18 更新。单卡、双卡、四卡和八卡共覆盖 64 组正式配置，**64/64** 通过验收。另保留 2 组上轮四卡 F2 作为同卡数对照、4 次缓存场景、3 次轨迹诊断及 2 份独立原版 A0。主表包含四卡 F2 对照，共 66/66 组通过，其中 29 次前向通过 18/18 组。每组在每个帧长各测一次。

八卡共 **16/16** 组通过。复核并沿用 12 月 17 日的两组 90 帧 E1，12 月 18 日补齐其余 12 组 E1、E2，按各帧长的 fast 排名追加 2 组八卡 F2。详见[八卡对照](#八卡整片性能与画质)。

## 结论

| 帧数 | 原版 A0 秒 | 最快合格的 29 次前向 | 比 A0 | 最快合格配置 | 比 A0 | 该组 GPU 秒 |
|---|---|---|---|---|---|---|
| 90 | 601.61 | E1 ulysses P2P · 131.16 s · 0.991152 / 48.48 dB | 4.59× | F2 SP8 ulysses P2P · 69.43 s · 0.990569 / 47.28 dB | 8.67× | 555.41 |
| 362 | 4937.53 | E1 ulysses P2P · 657.47 s · 0.991209 / 48.60 dB | 7.51× | F2 SP8 ulysses P2P · 269.86 s · 0.990247 / 45.95 dB | 18.30× | 2158.85 |

表内质量为平均 Y-SSIM / 全片 Y-PSNR。整片秒数取服务的 `total_excluding_load_s`。时间包含预处理、条件编码、视频与音频去噪、VAE、保存和后处理，扣掉 `load_models_s`。原版倍数是对 2026-12-15 历史计时的参考，不能单独说明并行效率。

如果交付要求这两段成片与原版逐字节相同，优先选通过七文件核对的 A2，单卡命令为 `GPU=0 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh A2 ulysses torch`。若要运行原始采样循环，选 A1。

三个采样档都保留 29 次调度更新。E1 也保留全部 29 次真实前向，成片与 A0 存在像素差异。E2 和 F2 分别执行 15 和 9 次真实前向，属于有损加速。

- 90 帧的 E1 ulysses P2P 对同采样单卡 A3 加速 3.60×。15 次前向中 E2 ulysses P2P 最快，用时 88.20 秒，平均 Y-SSIM 0.991059。速度优先的 F2 SP8 ulysses P2P 比画质门槛高 0.000569。
- 362 帧的 E1 ulysses P2P 对同采样单卡 A3 加速 6.23×。15 次前向中 E2 ulysses P2P 最快，用时 385.92 秒，平均 Y-SSIM 0.990985。速度优先的 F2 SP8 ulysses P2P 比画质门槛高 0.000247。

八卡最低延迟选 F2，两个长度均使用 Ulysses + P2P。与四卡 F2 相比，90 帧少用 16.8% 的时间，GPU 秒增加 66.3%。362 帧少用 36.8% 的时间，GPU 秒增加 26.4%。四卡 F2 的单位成片 GPU 秒更低。若希望为画质留出余量，尤其是 362 帧，可选八卡 E2。

## A1 单卡原始采样与 B2 双卡快速采样

A1 保留 29 次原始前向且首次请求时加载模型。B2 使用 TP2 和 15 次前向，模型预加载，启用快采样所需缓存。加速比包含这些差异。冷启动一列为启动到就绪加首个 HTTP 用时，下载单列。

| 帧数 | 配置 | 整片秒 | DiT 秒 | 启动到就绪秒 | 首个 HTTP 秒 | 冷启动至终态秒 | GPU 秒 | Y-SSIM | Y-PSNR dB | 比 A1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 90 | A1 | 557.86 | 507.35 | 78.59 | 702.75 | 781.34 | 557.86 | 1.000000 | ∞ | 1.00× |
| 90 | B2 | 198.41 | 146.84 | 254.95 | 199.01 | 453.96 | 396.81 | 0.991040 | 48.29 | 2.81× |
| 362 | A1 | 4629.71 | 4504.41 | 76.52 | 4813.86 | 4890.38 | 4629.71 | 1.000000 | ∞ | 1.00× |
| 362 | B2 | 1278.93 | 1153.83 | 267.99 | 1280.49 | 1548.48 | 2557.85 | 0.990958 | 48.13 | 3.62× |

- 90 帧的 B2 整片较 A1 缩短 64.4%，GPU 秒减少 28.9%。可核对 [A1 成片](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/A1_090_ulysses_torch_main/A1_090_ulysses_torch_main/result.mp4)、[B2 成片](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/B2_090_ulysses_torch_main/B2_090_ulysses_torch_main/result.mp4) 和 [B2 逐帧精度](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/B2_090_ulysses_torch_main/B2_090_ulysses_torch_main/quality.json)。
- 362 帧的 B2 整片较 A1 缩短 72.4%，GPU 秒减少 44.8%。可核对 [A1 成片](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/A1_362_ulysses_torch_main/A1_362_ulysses_torch_main/result.mp4)、[B2 成片](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/B2_362_ulysses_torch_main/B2_362_ulysses_torch_main/result.mp4) 和 [B2 逐帧精度](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/B2_362_ulysses_torch_main/B2_362_ulysses_torch_main/quality.json)。

## 单卡原始采样、TP2 与原版的对齐程度

A1 对照 A0 的严格检查使用 `parity.py` 的文件与媒体比较，再对七个文件逐个计算 SHA-256。A0 未保留逐步 latent，两个长度都无法证明其端到端轨迹严格一致。A1 与 B1 的音视频目标张量另用 `compare_trace.py` 对照。

| 帧数 | 组别 | 整片秒 | Y-SSIM | Y-PSNR dB | 输入及视频媒体一致 | 七文件同哈希 | 成片差异帧数 | 首个不同帧 | 轨迹对照 |
|---|---|---|---|---|---|---|---|---|---|
| 90 | A1 | 557.86 | 1.000000 | ∞ | 是 | 7/7 | 0 | — | 对 A0 无轨迹 |
| 90 | A2 | 496.26 | 1.000000 | ∞ | 是 | 7/7 | 0 | — | — |
| 90 | A3 | 472.19 | 0.991442 | 48.73 | 否 | 5/7 | 90 | 0 | — |
| 90 | B1 | 332.10 | 0.991135 | 48.46 | 否 | 5/7 | 90 | 0 | 对 A1 视频 29/29 步不同，音频 29/29 步不同，首差第 1 步 |
| 362 | A1 | 4629.71 | 1.000000 | ∞ | 是 | 7/7 | 0 | — | 对 A0 无轨迹 |
| 362 | A2 | 4554.84 | 1.000000 | ∞ | 是 | 7/7 | 0 | — | — |
| 362 | A3 | 4094.26 | 0.991228 | 48.61 | 否 | 5/7 | 362 | 0 | — |
| 362 | B1 | 2329.09 | 0.991225 | 48.59 | 否 | 5/7 | 362 | 0 | 对 A1 视频 29/29 步不同，音频 29/29 步不同，首差第 1 步 |

帧号从 0 开始，轨迹比较的步骤从 1 开始。362 帧 A1 的旧任务指标漏记追踪开关，启动快照和实际产出的 29 步摘要均已核对。现已补充该字段，不修改历史任务记录。B1 是并行所需的完整采样路径，关闭缓存和可选融合 VAE。与 A1 相比，音视频各 29 步的形状和 dtype 均相同。90 帧 A1 复用历史轨迹 `487449e9569d495f935e003873cc58a5`，362 帧 A1 及两个 B1 单独开追踪。四份跟踪任务的七文件均和各自关闭追踪的计时任务相同。

- 90 帧的音视频轨迹见 [A1](../../../../outputs/faceswap/lossless-20261214T024340-2ZRF/ref/487449e9569d495f935e003873cc58a5/latents.json)、[B1](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/B1_090_ulysses_torch_trace/B1_090_ulysses_torch_trace/latents.json) 和 [逐步差异](../../../../outputs/faceswap/cli-20261217T072700-1lEm/trace-90.json)。
- 362 帧的音视频轨迹见 [A1](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/A1_362_ulysses_torch_trace/A1_362_ulysses_torch_trace/latents.json)、[B1](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/B1_362_ulysses_torch_trace/B1_362_ulysses_torch_trace/latents.json) 和 [逐步差异](../../../../outputs/faceswap/cli-20261217T072700-1lEm/trace-362.json)。

## 按可用卡数选择部署

限定同帧长、新头像和新视频，按单卡、双卡、四卡和八卡分组。画质优先保留 29 次前向，速度优先允许所有达标组。15 次和 9 次采用预测校正，仍归为有损。仅需和 A0 在已测样本的七项文件保持一致时，可回退单卡 A1。没有任何组具备与 A0 全部逐步轨迹严格一致的证据。

| 帧数 | 卡数 | 29 次前向优先 | 速度优先 | 速度组真实前向 | 服务就绪秒 | 首条 HTTP 秒 | 下载秒 |
|---|---|---|---|---|---|---|---|
| 90 | 1 | A3 · 472.19 s · 0.991442 / 48.73 dB | A4 · 264.70 s · 0.991052 / 48.31 dB | 15 | 190.60 | 267.18 | 0.095 |
| 90 | 2 | C3 ulysses · 273.86 s · 0.991150 / 48.50 dB | C4 ulysses · 157.37 s · 0.991088 / 48.41 dB | 15 | 180.53 | 158.83 | 0.096 |
| 90 | 4 | D1 ulysses · 175.69 s · 0.991129 / 48.46 dB | F2 SP4 ulysses · 83.49 s · 0.990683 / 47.51 dB | 9 | 196.58 | 84.58 | 0.094 |
| 90 | 8 | E1 ulysses P2P · 131.16 s · 0.991152 / 48.48 dB | F2 SP8 ulysses P2P · 69.43 s · 0.990569 / 47.28 dB | 9 | 199.79 | 70.54 | 0.104 |
| 362 | 1 | A3 · 4094.26 s · 0.991228 / 48.61 dB | A4 · 2159.69 s · 0.990941 / 48.07 dB | 15 | 186.65 | 2161.14 | 0.141 |
| 362 | 2 | C3 ulysses · 2113.14 s · 0.991218 / 48.60 dB | C4 ring · 1143.48 s · 0.990951 / 48.18 dB | 15 | 181.99 | 1146.04 | 0.155 |
| 362 | 4 | D1 ulysses · 1220.99 s · 0.991221 / 48.58 dB | F2 SP4 ulysses · 426.83 s · 0.990268 / 46.11 dB | 9 | 191.63 | 427.63 | 0.139 |
| 362 | 8 | E1 ulysses P2P · 657.47 s · 0.991209 / 48.60 dB | F2 SP8 ulysses P2P · 269.86 s · 0.990247 / 45.95 dB | 9 | 205.73 | 271.25 | 0.144 |

从 `sglang/` 目录选一行执行。每个实例使用独立端口和目录，示例采用从 0 开始的物理卡号。切换配置前先按[手册](DEPLOY.md)停服。

| 适用范围 | 启动命令 |
|---|---|
| 90 帧原精度、362 帧原精度 | `GPU=0 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh A3 ulysses torch` |
| 90 帧速度、362 帧速度 | `GPU=0 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh A4 ulysses torch` |
| 90 帧原精度、362 帧原精度 | `GPU=0,1 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh C3 ulysses torch` |
| 90 帧速度 | `GPU=0,1 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh C4 ulysses torch` |
| 90 帧原精度、362 帧原精度 | `GPU=0,1,2,3 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh D1 ulysses torch` |
| 90 帧速度、362 帧速度 | `F2_SOURCE=D2 GPU=0,1,2,3 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh F2 ulysses torch` |
| 90 帧原精度、362 帧原精度 | `GPU=0,1,2,3,4,5,6,7 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh E1 ulysses p2p` |
| 90 帧速度、362 帧速度 | `F2_SOURCE=E2 GPU=0,1,2,3,4,5,6,7 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh F2 ulysses p2p` |
| 362 帧速度 | `GPU=0,1 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh C4 ring torch` |

## F2 的选择与采样收益

每个帧长从 21 个双卡、四卡和八卡 fast 组合中独立选择，保留 TP、SP、算法、传输和优化设置。上轮四卡 F2 仅参加四卡部署与实测性能对照。

| 帧数 | 合格多卡 fast / 已测 | 入选配置 | 15 次秒 | 9 次秒 | 同配置加速 | 9 次 Y-SSIM | 9 次 Y-PSNR dB | 9 次验收 |
|---|---|---|---|---|---|---|---|---|
| 90 | 21/21 | E2 ulysses P2P | 88.20 | 69.43 | 1.27× | 0.990569 | 47.28 | 是 |
| 362 | 21/21 | E2 ulysses P2P | 385.92 | 269.86 | 1.43× | 0.990247 | 45.95 | 是 |

- 90 帧 [入选顺序](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/selected-90.json) 对应命令为 `F2_SOURCE=E2 GPU=0,1,2,3,4,5,6,7 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh F2 ulysses p2p`。
- 362 帧 [入选顺序](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/selected-362.json) 对应命令为 `F2_SOURCE=E2 GPU=0,1,2,3,4,5,6,7 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh F2 ulysses p2p`。

| 帧数 | 配置对 | 传输 | 29 次秒 | 15 次秒 | 加速 | SSIM 变化 |
|---|---|---|---|---|---|---|
| 90 | A3 → A4 | — | 472.19 | 264.70 | 1.78× | -0.000390 |
| 90 | C3 → C4 | torch | 273.86 | 157.37 | 1.74× | -0.000062 |
| 90 | D1 → D2 | torch | 175.69 | 108.94 | 1.61× | -0.000045 |
| 90 | E1 → E2 | torch | 170.78 | 109.54 | 1.56× | -0.000092 |
| 90 | E1 → E2 | p2p | 131.16 | 88.20 | 1.49× | -0.000092 |
| 362 | A3 → A4 | — | 4094.26 | 2159.69 | 1.90× | -0.000287 |
| 362 | C3 → C4 | torch | 2113.14 | 1151.62 | 1.83× | -0.000299 |
| 362 | D1 → D2 | torch | 1220.99 | 641.76 | 1.90× | -0.000291 |
| 362 | E1 → E2 | torch | 789.35 | 447.39 | 1.76× | -0.000224 |
| 362 | E1 → E2 | p2p | 657.47 | 385.92 | 1.70× | -0.000224 |

表中各对保持其余开关不变，SP 固定 Ulysses。B1/B2 和 C1/C2 的缓存策略也改变，无法把两者的全部差值归给采样。所有任务都保留 29 次调度更新。真实前向索引按 0 起算。

- exact 的 29 次前向为 `0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28`。
- fast 的 15 次前向为 `0, 1, 3, 5, 8, 11, 14, 17, 20, 22, 24, 25, 26, 27, 28`。
- faster 的 9 次前向为 `0, 1, 6, 11, 16, 21, 24, 26, 28`。

## 八卡整片性能与画质

1 × 8 表示 TP1 × SP8。两个帧长均一次处理全部源帧。E1 保留 29 次真实前向，E2 使用 15 次，F2 使用 9 次。每次新建服务并预加载模型，使用新头像和新视频。以下时间均以秒计。配置链接打开成片，逐帧指标见[明细表](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/PROGRESS.md)。

| 帧数 | 组别与算法 | 整片 | DiT | 比 A0 | GPU 秒 | Y-SSIM | Y-PSNR dB | 最差帧 SSIM | 首个不同帧 | 对 A0 同哈希文件 | 验收 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 90 | [E1 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/E1_090_ulysses_torch_main/E1_090_ulysses_torch_main/result.mp4) | 170.78 | 130.13 | 3.52× | 1366.24 | 0.991152 | 48.48 | 0.990052 | 0 | 5/7 | 通过 |
| 90 | [E1 ulysses P2P](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/E1_090_ulysses_p2p_main/E1_090_ulysses_p2p_main/result.mp4) | 131.16 | 90.66 | 4.59× | 1049.27 | 0.991152 | 48.48 | 0.990052 | 0 | 5/7 | 通过 |
| 90 | [E2 ulysses](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_090_ulysses_torch_main/E2_090_ulysses_torch_main/result.mp4) | 109.54 | 70.78 | 5.49× | 876.32 | 0.991059 | 48.35 | 0.989913 | 0 | 5/7 | 通过 |
| 90 | [E2 ulysses P2P](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_090_ulysses_p2p_main/E2_090_ulysses_p2p_main/result.mp4) | 88.20 | 49.55 | 6.82× | 705.60 | 0.991059 | 48.35 | 0.989913 | 0 | 5/7 | 通过 |
| 90 | [E2 hidden](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_090_hidden_torch_main/E2_090_hidden_torch_main/result.mp4) | 113.20 | 75.51 | 5.31× | 905.62 | 0.991059 | 48.35 | 0.989913 | 0 | 5/7 | 通过 |
| 90 | [E2 kv](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_090_kv_torch_main/E2_090_kv_torch_main/result.mp4) | 173.56 | 134.22 | 3.47× | 1388.49 | 0.991059 | 48.35 | 0.989913 | 0 | 5/7 | 通过 |
| 90 | [E2 ring](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_090_ring_torch_main/E2_090_ring_torch_main/result.mp4) | 144.63 | 107.02 | 4.16× | 1157.00 | 0.991041 | 48.31 | 0.989772 | 0 | 5/7 | 通过 |
| 90 | [F2 SP8 ulysses P2P](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/F2_090_ulysses_p2p_main/F2_090_ulysses_p2p_main/result.mp4) | 69.43 | 30.74 | 8.67× | 555.41 | 0.990569 | 47.28 | 0.989331 | 0 | 5/7 | 通过 |
| 362 | [E1 ulysses](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E1_362_ulysses_torch_main/E1_362_ulysses_torch_main/result.mp4) | 789.35 | 696.78 | 6.26× | 6314.84 | 0.991209 | 48.60 | 0.990264 | 0 | 5/7 | 通过 |
| 362 | [E1 ulysses P2P](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E1_362_ulysses_p2p_main/E1_362_ulysses_p2p_main/result.mp4) | 657.47 | 564.53 | 7.51× | 5259.76 | 0.991209 | 48.60 | 0.990264 | 0 | 5/7 | 通过 |
| 362 | [E2 ulysses](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_362_ulysses_torch_main/E2_362_ulysses_torch_main/result.mp4) | 447.39 | 354.83 | 11.04× | 3579.10 | 0.990985 | 48.19 | 0.990043 | 0 | 5/7 | 通过 |
| 362 | [E2 ulysses P2P](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_362_ulysses_p2p_main/E2_362_ulysses_p2p_main/result.mp4) | 385.92 | 292.29 | 12.79× | 3087.32 | 0.990985 | 48.19 | 0.990043 | 0 | 5/7 | 通过 |
| 362 | [E2 hidden](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_362_hidden_torch_main/E2_362_hidden_torch_main/result.mp4) | 508.21 | 415.64 | 9.72× | 4065.66 | 0.990985 | 48.19 | 0.990043 | 0 | 5/7 | 通过 |
| 362 | [E2 kv](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_362_kv_torch_main/E2_362_kv_torch_main/result.mp4) | 652.13 | 559.22 | 7.57× | 5217.02 | 0.990985 | 48.19 | 0.990043 | 0 | 5/7 | 通过 |
| 362 | [E2 ring](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_362_ring_torch_main/E2_362_ring_torch_main/result.mp4) | 485.42 | 392.81 | 10.17× | 3883.33 | 0.990911 | 48.12 | 0.989936 | 0 | 5/7 | 通过 |
| 362 | [F2 SP8 ulysses P2P](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/F2_362_ulysses_p2p_main/F2_362_ulysses_p2p_main/result.mp4) | 269.86 | 176.18 | 18.30× | 2158.85 | 0.990247 | 45.95 | 0.988901 | 0 | 5/7 | 通过 |

### 四卡与八卡的取舍

在相同帧长和真实前向次数下，两种卡数各取通过画质门槛的最快配置。时间缩短比例为 1 减八卡整片时间与四卡整片时间之比。GPU 秒比大于 1 表示八卡占用的总计算资源更多。下表包含算法和传输差异。

| 帧数 | 前向 | 四卡组 | 八卡组 | 四卡秒 | 八卡秒 | 四卡 / 八卡 | 时间缩短 | GPU 秒比 | 八卡 SSIM 变化 |
|---|---|---|---|---|---|---|---|---|---|
| 90 | 29 | D1 ulysses | E1 ulysses P2P | 175.69 | 131.16 | 1.34× | 25.3% | 1.49× | +0.000022 |
| 90 | 15 | D2 ulysses | E2 ulysses P2P | 108.94 | 88.20 | 1.24× | 19.0% | 1.62× | -0.000024 |
| 90 | 9 | F2 SP4 ulysses | F2 SP8 ulysses P2P | 83.49 | 69.43 | 1.20× | 16.8% | 1.66× | -0.000114 |
| 362 | 29 | D1 ulysses | E1 ulysses P2P | 1220.99 | 657.47 | 1.86× | 46.2% | 1.08× | -0.000013 |
| 362 | 15 | D2 ulysses | E2 ulysses P2P | 641.76 | 385.92 | 1.66× | 39.9% | 1.20× | +0.000054 |
| 362 | 9 | F2 SP4 ulysses | F2 SP8 ulysses P2P | 426.83 | 269.86 | 1.58× | 36.8% | 1.26× | -0.000021 |

### 八卡传输对照

读写拓扑检查确认 56 个有向 GPU 对均支持 peer access。新进程直接选 `p2p` 时，旧代码只检查能力，部分卡对尚未启用。第一次 E1 90 帧 P2P 启动出现异常，保留了[未完成任务的日志](../../../../outputs/faceswap/cli-20261217T072700-1lEm/diagnostic/cold-E1_090_ulysses_p2p_main/)，未将其作为完整样本。修复仅涉及 [P2P 初始化](../../../../python/sglang/multimodal_gen/runtime/faceswap/parallel_p2p.py)，在每对设备间用 PyTorch 传 1 字节，之后按原逻辑收发。所有 P2P 正式结果来自修复后的新进程。

独占 8 卡用 [peer_probe.py](../../../../outputs/faceswap/cli-20261217T072700-1lEm/peer_probe.py) 发送每方向 6 MiB 的 BF16 切片，每轮取 12 批平均耗时，再取 3 轮中位数。冷启动从 [247.069 ms](../../../../outputs/faceswap/cli-20261217T072700-1lEm/peer-probe-eight-clean.log) 降至 [5.422 ms](../../../../outputs/faceswap/cli-20261217T072700-1lEm/peer-probe-eight-fixed.log)。该测量仅覆盖传输。下表分列去噪与整片。

| 帧数 | 组别 | torch 去噪秒 | P2P 去噪秒 | torch 整片秒 | P2P 整片秒 | 整片节约 | 成片同哈希 |
|---|---|---|---|---|---|---|---|
| 90 | E1 | 130.13 | 90.66 | 170.78 | 131.16 | 23.2% | 是 |
| 90 | E2 | 70.78 | 49.55 | 109.54 | 88.20 | 19.5% | 是 |
| 362 | E1 | 696.78 | 564.53 | 789.35 | 657.47 | 16.7% | 是 |
| 362 | E2 | 354.83 | 292.29 | 447.39 | 385.92 | 13.7% | 是 |

在相同帧长、采样和算法下，4 对 Ulysses 结果中，每对 torch 与 P2P 的 7 项产物 SHA-256 均相同。P2P 整片耗时缩短 13.7% 至 23.2%。范围仅覆盖上述四次配对。与独立原版 A0 的差异另列在八卡整片表中。

### 八卡启动与资源

每卡峰值范围为请求期间 8 张卡各自采样峰值的最小值和最大值，单位 MiB。预加载时间包含在启动到就绪内。常驻层数按 GPU 0 至 7 的顺序列出。

| 帧数 | 组别与算法 | 启动到就绪秒 | 预加载秒 | 首条 HTTP 秒 | 下载秒 | 每卡峰值范围 MiB | 常驻层数 |
|---|---|---|---|---|---|---|---|
| 90 | E1 ulysses | 210.96 | 129.93 | 172.95 | 0.110 | 38809–40413 | 31 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 90 | E1 ulysses P2P | 210.89 | 130.72 | 132.83 | 0.093 | 38633–40141 | 31 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 90 | E2 ulysses | 197.79 | 118.43 | 110.68 | 0.087 | 38809–40413 | 31 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 90 | E2 ulysses P2P | 204.80 | 124.73 | 90.67 | 0.088 | 38633–40257 | 31 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 90 | E2 hidden | 203.60 | 125.03 | 114.68 | 0.097 | 38387–40695 | 31 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 90 | E2 kv | 201.68 | 122.49 | 174.97 | 0.090 | 39789–40927 | 31 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 90 | E2 ring | 201.86 | 120.88 | 146.84 | 0.096 | 38645–40353 | 31 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 90 | F2 SP8 ulysses P2P | 199.79 | 118.10 | 70.54 | 0.104 | 38633–40257 | 31 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 362 | E1 ulysses | 207.69 | 126.68 | 790.92 | 0.140 | 40699–42349 | 26 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 362 | E1 ulysses P2P | 198.64 | 117.12 | 658.55 | 0.134 | 40863–42325 | 26 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 362 | E2 ulysses | 205.85 | 124.50 | 449.86 | 0.150 | 40699–42349 | 26 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 362 | E2 ulysses P2P | 195.75 | 115.06 | 387.62 | 0.137 | 40863–42325 | 26 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 362 | E2 hidden | 206.71 | 125.54 | 510.00 | 0.169 | 40463–43067 | 26 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 362 | E2 kv | 205.91 | 125.02 | 654.50 | 0.144 | 41973–45327 | 25 / 47 / 47 / 47 / 47 / 47 / 47 / 47 |
| 362 | E2 ring | 205.89 | 125.42 | 487.96 | 0.130 | 41481–43071 | 26 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |
| 362 | F2 SP8 ulysses P2P | 205.73 | 125.43 | 271.25 | 0.144 | 40863–42325 | 26 / 50 / 50 / 50 / 50 / 50 / 50 / 50 |

## 缓存场景

在 D2 Ulysses、torch 传输、15 次前向下比较。主表每个样本新建实例，两段输入的头像内容相同。预热单独建实例，开启头像预计算。重复请求在主表实例使用新的任务 ID。预加载模型、预计算静音引导和 AdaLN 不计作头像或视频命中。

| 帧数 | 场景 | 启动就绪秒 | 头像预计算秒 | 整片秒 | HTTP 秒 | 下载秒 | 命中项 | 与主表成片同哈希 |
|---|---|---|---|---|---|---|---|---|
| 90 | 新头像和新视频 | 188.51 | — | 108.94 | 110.73 | 0.099 | 无 | 是 |
| 90 | 预热头像和新视频 | 201.67 | 18.35 | 95.52 | 96.64 | 0.090 | 描述、头像处理、条件、参考 VAE | 是 |
| 90 | 重复请求 | — | — | 78.36 | 80.51 | 0.029 | 描述、头像处理、条件、参考 VAE、视频准备、引导 VAE | 是 |
| 362 | 新头像和新视频 | 186.39 | — | 641.76 | 642.41 | 0.122 | 无 | 是 |
| 362 | 预热头像和新视频 | 205.51 | 17.56 | 687.27 | 688.48 | 0.126 | 描述、头像处理、条件、参考 VAE | 是 |
| 362 | 重复请求 | — | — | 580.61 | 582.11 | 0.087 | 描述、头像处理、条件、参考 VAE、视频准备、引导 VAE | 是 |

头像预计算秒为启动记录的 `head_s`，头像预处理 `head_prepare_s` 另列。预热把部分开销移到就绪前。重复请求没有新启动。

90 帧预热头像后整片少用 13.42 秒。362 帧预处理从 18.88 秒降至 10.66 秒，去噪却从 548.48 秒增至 606.24 秒，整片多用 45.52 秒。这里给出单次观测，不能据此认定预热会改变去噪速度。两种帧长的重复请求都更快。

## 主表全部配置

每行链接到实际的逐帧质量报告。SP1 不显示 SP 算法。效率为同采样单卡基准耗时 ÷ 本组整片耗时 ÷ 卡数。29 次前向以 A3 为基准，15 次以 A4 为基准。F2 缺少同条件的 9 次前向单卡基准，效率留空。`∞` 表示亮度像素零均方误差。

### 90 帧

| 组别与算法 | TP×SP | 前向 | 整片秒 | 去噪秒 | 对 A0 | 并行效率 | Y-SSIM | Y-PSNR dB | 最差帧 SSIM | 验收 |
|---|---|---|---|---|---|---|---|---|---|---|
| [A1](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/A1_090_ulysses_torch_main/A1_090_ulysses_torch_main/quality.json) | 1×1 | 29 | 557.86 | 507.35 | 1.08× | — | 1.000000 | ∞ | 1.000000 | 通过 |
| [A2](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/A2_090_ulysses_torch_main/A2_090_ulysses_torch_main/quality.json) | 1×1 | 29 | 496.26 | 442.95 | 1.21× | — | 1.000000 | ∞ | 1.000000 | 通过 |
| [A3](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/A3_090_ulysses_torch_main/A3_090_ulysses_torch_main/quality.json) | 1×1 | 29 | 472.19 | 431.62 | 1.27× | — | 0.991442 | 48.73 | 0.990317 | 通过 |
| [A4](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/A4_090_ulysses_torch_main/A4_090_ulysses_torch_main/quality.json) | 1×1 | 15 | 264.70 | 226.69 | 2.27× | — | 0.991052 | 48.31 | 0.989750 | 通过 |
| [B1](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/B1_090_ulysses_torch_main/B1_090_ulysses_torch_main/quality.json) | 2×1 | 29 | 332.10 | 280.77 | 1.81× | 71.1% | 0.991135 | 48.46 | 0.990014 | 通过 |
| [B2](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/B2_090_ulysses_torch_main/B2_090_ulysses_torch_main/quality.json) | 2×1 | 15 | 198.41 | 146.84 | 3.03× | 66.7% | 0.991040 | 48.29 | 0.989701 | 通过 |
| [B3](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/B3_090_ulysses_torch_main/B3_090_ulysses_torch_main/quality.json) | 2×1 | 15 | 191.09 | 153.13 | 3.15× | 69.3% | 0.991043 | 48.29 | 0.989783 | 通过 |
| [C1 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C1_090_ulysses_torch_main/C1_090_ulysses_torch_main/quality.json) | 1×2 | 29 | 281.32 | 230.15 | 2.14× | 83.9% | 0.991143 | 48.50 | 0.990050 | 通过 |
| [C2 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C2_090_ulysses_torch_main/C2_090_ulysses_torch_main/quality.json) | 1×2 | 15 | 171.95 | 121.36 | 3.50× | 77.0% | 0.991098 | 48.42 | 0.989929 | 通过 |
| [C2 hidden](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C2_090_hidden_torch_main/C2_090_hidden_torch_main/quality.json) | 1×2 | 15 | 175.00 | 122.27 | 3.44× | 75.6% | 0.991098 | 48.42 | 0.989929 | 通过 |
| [C2 kv](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C2_090_kv_torch_main/C2_090_kv_torch_main/quality.json) | 1×2 | 15 | 193.16 | 132.27 | 3.11× | 68.5% | 0.991098 | 48.42 | 0.989929 | 通过 |
| [C2 ring](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C2_090_ring_torch_main/C2_090_ring_torch_main/quality.json) | 1×2 | 15 | 176.72 | 122.45 | 3.40× | 74.9% | 0.991002 | 48.21 | 0.989698 | 通过 |
| [C3 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C3_090_ulysses_torch_main/C3_090_ulysses_torch_main/quality.json) | 1×2 | 29 | 273.86 | 230.26 | 2.20× | 86.2% | 0.991150 | 48.50 | 0.990014 | 通过 |
| [C4 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C4_090_ulysses_torch_main/C4_090_ulysses_torch_main/quality.json) | 1×2 | 15 | 157.37 | 120.71 | 3.82× | 84.1% | 0.991088 | 48.41 | 0.989849 | 通过 |
| [C4 hidden](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C4_090_hidden_torch_main/C4_090_hidden_torch_main/quality.json) | 1×2 | 15 | 165.22 | 120.22 | 3.64× | 80.1% | 0.991088 | 48.41 | 0.989849 | 通过 |
| [C4 kv](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C4_090_kv_torch_main/C4_090_kv_torch_main/quality.json) | 1×2 | 15 | 164.69 | 127.68 | 3.65× | 80.4% | 0.991088 | 48.41 | 0.989849 | 通过 |
| [C4 ring](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C4_090_ring_torch_main/C4_090_ring_torch_main/quality.json) | 1×2 | 15 | 163.85 | 125.39 | 3.67× | 80.8% | 0.991010 | 48.21 | 0.989739 | 通过 |
| [D1 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/D1_090_ulysses_torch_main/D1_090_ulysses_torch_main/quality.json) | 1×4 | 29 | 175.69 | 136.52 | 3.42× | 67.2% | 0.991129 | 48.46 | 0.989934 | 通过 |
| [D2 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/D2_090_ulysses_torch_main/D2_090_ulysses_torch_main/quality.json) | 1×4 | 15 | 108.94 | 71.36 | 5.52× | 60.7% | 0.991084 | 48.39 | 0.990005 | 通过 |
| [D2 hidden](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/D2_090_hidden_torch_main/D2_090_hidden_torch_main/quality.json) | 1×4 | 15 | 119.39 | 80.15 | 5.04× | 55.4% | 0.991084 | 48.39 | 0.990005 | 通过 |
| [D2 kv](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/D2_090_kv_torch_main/D2_090_kv_torch_main/quality.json) | 1×4 | 15 | 147.44 | 108.20 | 4.08× | 44.9% | 0.991084 | 48.39 | 0.990005 | 通过 |
| [D2 ring](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/D2_090_ring_torch_main/D2_090_ring_torch_main/quality.json) | 1×4 | 15 | 135.71 | 92.03 | 4.43× | 48.8% | 0.991058 | 48.32 | 0.989976 | 通过 |
| [D2 usp](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/D2_090_usp_torch_main/D2_090_usp_torch_main/quality.json) | 1×4 | 15 | 120.22 | 80.78 | 5.00× | 55.0% | 0.990995 | 48.27 | 0.989437 | 通过 |
| [E1 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/E1_090_ulysses_torch_main/E1_090_ulysses_torch_main/quality.json) | 1×8 | 29 | 170.78 | 130.13 | 3.52× | 34.6% | 0.991152 | 48.48 | 0.990052 | 通过 |
| [E1 ulysses P2P](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/E1_090_ulysses_p2p_main/E1_090_ulysses_p2p_main/quality.json) | 1×8 | 29 | 131.16 | 90.66 | 4.59× | 45.0% | 0.991152 | 48.48 | 0.990052 | 通过 |
| [E2 ulysses](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_090_ulysses_torch_main/E2_090_ulysses_torch_main/quality.json) | 1×8 | 15 | 109.54 | 70.78 | 5.49× | 30.2% | 0.991059 | 48.35 | 0.989913 | 通过 |
| [E2 ulysses P2P](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_090_ulysses_p2p_main/E2_090_ulysses_p2p_main/quality.json) | 1×8 | 15 | 88.20 | 49.55 | 6.82× | 37.5% | 0.991059 | 48.35 | 0.989913 | 通过 |
| [E2 hidden](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_090_hidden_torch_main/E2_090_hidden_torch_main/quality.json) | 1×8 | 15 | 113.20 | 75.51 | 5.31× | 29.2% | 0.991059 | 48.35 | 0.989913 | 通过 |
| [E2 kv](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_090_kv_torch_main/E2_090_kv_torch_main/quality.json) | 1×8 | 15 | 173.56 | 134.22 | 3.47× | 19.1% | 0.991059 | 48.35 | 0.989913 | 通过 |
| [E2 ring](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_090_ring_torch_main/E2_090_ring_torch_main/quality.json) | 1×8 | 15 | 144.63 | 107.02 | 4.16× | 22.9% | 0.991041 | 48.31 | 0.989772 | 通过 |
| [F1 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/F1_090_ulysses_torch_main/F1_090_ulysses_torch_main/quality.json) | 2×2 | 15 | 130.63 | 91.70 | 4.61× | 50.7% | 0.991062 | 48.36 | 0.990030 | 通过 |
| [F2 SP4 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/F2_090_ulysses_torch_main/F2_090_ulysses_torch_main/quality.json) | 1×4 | 9 | 83.49 | 44.73 | 7.21× | — | 0.990683 | 47.51 | 0.989558 | 通过 |
| [F2 SP8 ulysses P2P](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/F2_090_ulysses_p2p_main/F2_090_ulysses_p2p_main/quality.json) | 1×8 | 9 | 69.43 | 30.74 | 8.67× | — | 0.990569 | 47.28 | 0.989331 | 通过 |

### 362 帧

| 组别与算法 | TP×SP | 前向 | 整片秒 | 去噪秒 | 对 A0 | 并行效率 | Y-SSIM | Y-PSNR dB | 最差帧 SSIM | 验收 |
|---|---|---|---|---|---|---|---|---|---|---|
| [A1](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/A1_362_ulysses_torch_main/A1_362_ulysses_torch_main/quality.json) | 1×1 | 29 | 4629.71 | 4504.41 | 1.07× | — | 1.000000 | ∞ | 1.000000 | 通过 |
| [A2](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/A2_362_ulysses_torch_main/A2_362_ulysses_torch_main/quality.json) | 1×1 | 29 | 4554.84 | 4045.87 | 1.08× | — | 1.000000 | ∞ | 1.000000 | 通过 |
| [A3](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/A3_362_ulysses_torch_main/A3_362_ulysses_torch_main/quality.json) | 1×1 | 29 | 4094.26 | 3998.68 | 1.21× | — | 0.991228 | 48.61 | 0.990299 | 通过 |
| [A4](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/A4_362_ulysses_torch_main/A4_362_ulysses_torch_main/quality.json) | 1×1 | 15 | 2159.69 | 2063.10 | 2.29× | — | 0.990941 | 48.07 | 0.989986 | 通过 |
| [B1](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/B1_362_ulysses_torch_main/B1_362_ulysses_torch_main/quality.json) | 2×1 | 29 | 2329.09 | 2203.40 | 2.12× | 87.9% | 0.991225 | 48.59 | 0.990277 | 通过 |
| [B2](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/B2_362_ulysses_torch_main/B2_362_ulysses_torch_main/quality.json) | 2×1 | 15 | 1278.93 | 1153.83 | 3.86× | 84.4% | 0.990958 | 48.13 | 0.989982 | 通过 |
| [B3](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/B3_362_ulysses_torch_main/B3_362_ulysses_torch_main/quality.json) | 2×1 | 15 | 1236.73 | 1145.44 | 3.99× | 87.3% | 0.990959 | 48.14 | 0.990010 | 通过 |
| [C1 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C1_362_ulysses_torch_main/C1_362_ulysses_torch_main/quality.json) | 1×2 | 29 | 2164.44 | 2038.57 | 2.28× | 94.6% | 0.991233 | 48.61 | 0.990240 | 通过 |
| [C2 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C2_362_ulysses_torch_main/C2_362_ulysses_torch_main/quality.json) | 1×2 | 15 | 1222.99 | 1072.28 | 4.04× | 88.3% | 0.990927 | 48.10 | 0.989996 | 通过 |
| [C2 hidden](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C2_362_hidden_torch_main/C2_362_hidden_torch_main/quality.json) | 1×2 | 15 | 1214.55 | 1073.59 | 4.07× | 88.9% | 0.990927 | 48.10 | 0.989996 | 通过 |
| [C2 kv](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C2_362_kv_torch_main/C2_362_kv_torch_main/quality.json) | 1×2 | 15 | 1280.29 | 1130.02 | 3.86× | 84.3% | 0.990927 | 48.10 | 0.989996 | 通过 |
| [C2 ring](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C2_362_ring_torch_main/C2_362_ring_torch_main/quality.json) | 1×2 | 15 | 1190.22 | 1046.72 | 4.15× | 90.7% | 0.990955 | 48.18 | 0.989990 | 通过 |
| [C3 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C3_362_ulysses_torch_main/C3_362_ulysses_torch_main/quality.json) | 1×2 | 29 | 2113.14 | 2017.83 | 2.34× | 96.9% | 0.991218 | 48.60 | 0.990281 | 通过 |
| [C4 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C4_362_ulysses_torch_main/C4_362_ulysses_torch_main/quality.json) | 1×2 | 15 | 1151.62 | 1056.55 | 4.29× | 93.8% | 0.990918 | 48.09 | 0.990017 | 通过 |
| [C4 hidden](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C4_362_hidden_torch_main/C4_362_hidden_torch_main/quality.json) | 1×2 | 15 | 1211.00 | 1060.80 | 4.08× | 89.2% | 0.990918 | 48.09 | 0.990017 | 通过 |
| [C4 kv](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C4_362_kv_torch_main/C4_362_kv_torch_main/quality.json) | 1×2 | 15 | 1186.07 | 1093.10 | 4.16× | 91.0% | 0.990918 | 48.09 | 0.990017 | 通过 |
| [C4 ring](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/C4_362_ring_torch_main/C4_362_ring_torch_main/quality.json) | 1×2 | 15 | 1143.48 | 1050.91 | 4.32× | 94.4% | 0.990951 | 48.18 | 0.989978 | 通过 |
| [D1 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/D1_362_ulysses_torch_main/D1_362_ulysses_torch_main/quality.json) | 1×4 | 29 | 1220.99 | 1125.07 | 4.04× | 83.8% | 0.991221 | 48.58 | 0.990231 | 通过 |
| [D2 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/D2_362_ulysses_torch_main/D2_362_ulysses_torch_main/quality.json) | 1×4 | 15 | 641.76 | 548.48 | 7.69× | 84.1% | 0.990931 | 48.08 | 0.989938 | 通过 |
| [D2 hidden](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/D2_362_hidden_torch_main/D2_362_hidden_torch_main/quality.json) | 1×4 | 15 | 825.77 | 733.55 | 5.98× | 65.4% | 0.990931 | 48.08 | 0.989938 | 通过 |
| [D2 kv](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/D2_362_kv_torch_main/D2_362_kv_torch_main/quality.json) | 1×4 | 15 | 860.08 | 759.73 | 5.74× | 62.8% | 0.990931 | 48.08 | 0.989938 | 通过 |
| [D2 ring](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/D2_362_ring_torch_main/D2_362_ring_torch_main/quality.json) | 1×4 | 15 | 771.30 | 677.54 | 6.40× | 70.0% | 0.990938 | 48.13 | 0.989924 | 通过 |
| [D2 usp](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/D2_362_usp_torch_main/D2_362_usp_torch_main/quality.json) | 1×4 | 15 | 729.17 | 636.43 | 6.77× | 74.0% | 0.990906 | 48.00 | 0.989965 | 通过 |
| [E1 ulysses](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E1_362_ulysses_torch_main/E1_362_ulysses_torch_main/quality.json) | 1×8 | 29 | 789.35 | 696.78 | 6.26× | 64.8% | 0.991209 | 48.60 | 0.990264 | 通过 |
| [E1 ulysses P2P](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E1_362_ulysses_p2p_main/E1_362_ulysses_p2p_main/quality.json) | 1×8 | 29 | 657.47 | 564.53 | 7.51× | 77.8% | 0.991209 | 48.60 | 0.990264 | 通过 |
| [E2 ulysses](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_362_ulysses_torch_main/E2_362_ulysses_torch_main/quality.json) | 1×8 | 15 | 447.39 | 354.83 | 11.04× | 60.3% | 0.990985 | 48.19 | 0.990043 | 通过 |
| [E2 ulysses P2P](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_362_ulysses_p2p_main/E2_362_ulysses_p2p_main/quality.json) | 1×8 | 15 | 385.92 | 292.29 | 12.79× | 70.0% | 0.990985 | 48.19 | 0.990043 | 通过 |
| [E2 hidden](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_362_hidden_torch_main/E2_362_hidden_torch_main/quality.json) | 1×8 | 15 | 508.21 | 415.64 | 9.72× | 53.1% | 0.990985 | 48.19 | 0.990043 | 通过 |
| [E2 kv](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_362_kv_torch_main/E2_362_kv_torch_main/quality.json) | 1×8 | 15 | 652.13 | 559.22 | 7.57× | 41.4% | 0.990985 | 48.19 | 0.990043 | 通过 |
| [E2 ring](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/E2_362_ring_torch_main/E2_362_ring_torch_main/quality.json) | 1×8 | 15 | 485.42 | 392.81 | 10.17× | 55.6% | 0.990911 | 48.12 | 0.989936 | 通过 |
| [F1 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/F1_362_ulysses_torch_main/F1_362_ulysses_torch_main/quality.json) | 2×2 | 15 | 695.85 | 603.29 | 7.10× | 77.6% | 0.990959 | 48.14 | 0.990010 | 通过 |
| [F2 SP4 ulysses](../../../../outputs/faceswap/cli-20261217T072700-1lEm/cases/F2_362_ulysses_torch_main/F2_362_ulysses_torch_main/quality.json) | 1×4 | 9 | 426.83 | 333.76 | 11.57× | — | 0.990268 | 46.11 | 0.988932 | 通过 |
| [F2 SP8 ulysses P2P](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/cases/F2_362_ulysses_p2p_main/F2_362_ulysses_p2p_main/quality.json) | 1×8 | 9 | 269.86 | 176.18 | 18.30× | — | 0.990247 | 45.95 | 0.988901 | 通过 |

### 同卡优化前后

各格为前者整片秒数除以后者。大于 1 表示后者更快。B2/B3 和 C2/C4 均采用 15 次前向。C1/C3 同为 29 次，但同时改变缓存和算子设置。A1/A2 也改变了预加载策略。

| 帧数 | A1/A2 | A2/A3 | B2/B3 | C1/C3 | C2/C4 Ulysses | C2/C4 Hidden | C2/C4 KV | C2/C4 Ring |
|---|---|---|---|---|---|---|---|---|
| 90 | 1.12× | 1.05× | 1.04× | 1.03× | 1.09× | 1.06× | 1.17× | 1.08× |
| 362 | 1.02× | 1.11× | 1.03× | 1.02× | 1.06× | 1.00× | 1.08× | 1.04× |

## 精度门槛及最差值

每个请求以同长度 A0 为参考。先检查提示词、描述、头像、输入、引导、帧数、分辨率、时间戳、色彩与音轨，再检查成片各项指标。下表在同一帧长和前向档内逐列取最差值，各列可能来自不同任务。64×64 滑窗穷举所有有效位置，检查局部误差。相邻帧差分用于量化时序偏差。

| 帧数 | 前向 | 通过 / 总数 | 平均 SSIM 最低 | 全片 PSNR 最低 | 最差帧 SSIM | 最差帧 PSNR | 最大 Y MAE | 最大 UV MAE | 最大局部 RMSE | 最大时序 MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| 90 | 29 | 9/9 | 0.991129 | 48.455 | 0.989934 | 47.685 | 0.592 | 0.374 | 2.446 | 0.747 |
| 90 | 15 | 22/22 | 0.990995 | 48.208 | 0.989437 | 46.522 | 0.611 | 0.382 | 4.848 | 0.756 |
| 90 | 9 | 2/2 | 0.990569 | 47.282 | 0.989331 | 46.424 | 0.658 | 0.394 | 6.307 | 0.783 |
| 362 | 29 | 9/9 | 0.991209 | 48.581 | 0.990231 | 47.822 | 0.583 | 0.373 | 2.599 | 0.719 |
| 362 | 15 | 22/22 | 0.990906 | 48.002 | 0.989924 | 47.260 | 0.645 | 0.385 | 4.344 | 0.739 |
| 362 | 9 | 2/2 | 0.990247 | 45.954 | 0.988901 | 44.131 | 0.890 | 0.416 | 5.698 | 0.771 |

按[验收判据](cli_requirement.md)逐条判断。原精度平均 Y-SSIM ≥ 0.99，快速档严格 > 0.99。全片 PSNR ≥ 40 dB，最差帧 SSIM ≥ 0.98、PSNR ≥ 35 dB。Y 和 UV 的 MAE 均 ≤ 1，局部 RMSE ≤ 12，时序 MAE ≤ 1.5。以上只反映与这两段原版成片的接近程度。两个输入均无音轨，带音频素材的泛化和身份识别准确率未测量。

### 四卡 F2 抽帧复核

[90 帧对照](../../../../outputs/faceswap/cli-20261217T072700-1lEm/review/compare90.png) 按顺序为第 43、57、58、59、89 帧。[362 帧对照](../../../../outputs/faceswap/cli-20261217T072700-1lEm/review/compare362.png) 为第 198、200、223、224、225 帧。左列为 A0，右列为 F2。两组都覆盖最低 SSIM 帧、最大时序误差帧、最差局部区域所在帧及其邻帧。

90 帧最大 64×64 区域误差出现在第 58 帧，左上角为 (219, 82)，RMSE 6.16。362 帧对应第 224 帧，左上角为 (335, 79)，RMSE 5.70。两个区域都靠近头发。抽帧中眼、鼻、嘴及面部轮廓未见明显错位，低头相邻帧未见明显跳变。该项仅为抽查，时序指标使用全片逐帧数据。

### 八卡抽帧复核

- [90 帧对照](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/review/compare90.png) 左列为 A0，右列为 F2 SP8 ulysses P2P，选取第 43、57、58、59、89 帧。最低 SSIM 在第 89 帧，最大相邻帧差分误差在第 43 帧。第 58 帧的局部误差最大，区域左上角 (218, 87)，64×64 区域 RMSE 为 6.31。
- [362 帧对照](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/review/compare362.png) 左列为 A0，右列为 F2 SP8 ulysses P2P，选取第 198、200、219、220、221 帧。最低 SSIM 在第 198 帧，最大相邻帧差分误差在第 200 帧。第 220 帧的局部误差最大，区域左上角 (378, 119)，64×64 区域 RMSE 为 5.68。

90 帧样本的最大局部误差位于发髻附近，362 帧样本位于发饰和头发附近。对照图中未见眼、鼻、嘴或面部轮廓明显错位。90 帧样本的第 57 至 59 帧和 362 帧样本的第 219 至 221 帧中，低头动作连贯。抽查仅覆盖图示帧，时序误差另按全部相邻帧计算。

## 计时、资源和证据

本次实测日期为 2026-12-17 和 2026-12-18。每个服务实例串行执行请求。不同实例可在互不重叠的 GPU 上同时运行，共享 CPU、PCIe 和文件系统，短时波动会影响小幅排名。八卡组独占计算设备。没有同条件多次计时，预热和重复场景均独立列出。

- `launch_s` 为启动脚本到健康检查成功，包括预检和控制器初始化。`preload_s` 包含预加载、预计算及相关初始化。`http_s` 为提交到轮询终态，轮询间隔约 2 秒。`download_s` 单列。A1 启动时不预加载，首请求的 `load_models_s` 扣除 H3 加载，头像描述模型初始化仍可能计入 `prepare_s`。A0 使用[原始明细](../../../../../faceswap/runs/frame_lengths/20261215T011118Z-hQOnoA/timings.csv)的 `e2e_minus_load_s`，扣除了全部模型加载。

- 各阶段包含关系不同，不可简单相加。单卡去噪取日志 `Prepare DiT` 结束到 `Offload DiT` 开始，多卡取 `denoise.parallel.dit_s`。A0 去噪取原报告 `sampling_steps_s`。重叠编码时分列文本、引导解码与 VAE、重叠墙钟时间和参考图处理。没有独立计时的项留空。`Run DiT` 的原始区间还包含解码及保存，未用作纯去噪。

- HTTP 请求均明确填写 `preserveAudio=true`，包括 A1 在内的实际后处理全走 `parallel_post`。不能由本次配对计算该开关的单独收益。结果下载逐字节比对磁盘文件。七文件 SHA 与媒体严格检查分列记录，轨迹诊断只用于对齐。

- `gpu_s` 为卡数乘整片秒数。物理卡顺序见 `gpu`，`sampled_device_max_mib` 是提交到终态内每 5 秒采样设备总占用的最大值，可能漏掉短峰值。A0 沿用历史采样。`torch_peak_gib` 是引擎记录的分配峰值，口径与设备总占用不同。常驻层数来自去噪指标。

- `RESULTS.csv` 中所有路径相对 `sglang/`。`path` 下含 `result.mp4`、`metrics.json`、`quality.json`、`hashes.json`。质量报告保留最差帧、局部坐标和逐帧误差。任务父目录含请求、响应、服务日志和实际启动命令。A0 路径指向独立原版。

- A1 362 帧、A2 90 帧、B1 90 帧在新导出功能上线前启动，使用 `config-run.json` 留存的启动参数和解析结果。其余实例由 `deployment-*.json` 记录实际开关。已用 [check_runs.py](../../../../outputs/faceswap/cli-20261217T072700-1lEm/check_runs.py) 逐项复核包括早期实例在内的执行计划与 56 项显式配置等价。`config.json` 是 H3 模板，真正的帧长以任务 `metrics.json`、请求和解码帧数为准。

### 复现环境

- SGLang `83358163137d80857764279163f7957fbeb80381`，含[本地改动](../../../../outputs/faceswap/cli-20261217T072700-1lEm/source-status.txt)和[源码摘要](../../../../outputs/faceswap/cli-20261217T072700-1lEm/sha256-source.txt)。[挂载配方](../../../../outputs/faceswap/cli-20261217T072700-1lEm/infer_headswap.py) SHA-256 为 `5f76de7bdcfc021722e4e43ce6bf7ae499e9bb4c92b9825aae2655236e2dcb15`。
- 镜像 `faceswap-l40s:service`，ID `sha256:e0f5e750c61e51fecf5dc5144f59402f285c74fe5cc1f199c9dd8f71fe9e7703`。控制器 Python 3.12.16、Torch 2.14.1。[模型进程](../../../../outputs/faceswap/cli-20261217T072700-1lEm/engine.txt) Python 3.11.10、Torch 2.5.1+cu124、CUDA 12.4、FA2 2.7.0.post2、FFmpeg 8.0.1。OMP、MKL 各 8 线程。
- 8 × [NVIDIA L40S](../../../../outputs/faceswap/cli-20261217T072700-1lEm/gpu-ids.csv)，驱动 595.112.07，PCIe [PHB](../../../../outputs/faceswap/cli-20261217T072700-1lEm/topology.txt)，[双向读写检查](../../../../outputs/faceswap/cli-20261217T072700-1lEm/peer.txt)，[逐卡采样](../../../../outputs/faceswap/cli-20261217T072700-1lEm/gpu.csv)。
- [权重记录](../../../../outputs/faceswap/cli-20261217T072700-1lEm/weights.txt)含 MiniMax-H3 `transformer_ref`、Qwen3-VL-4B-Instruct 配置与换脸 LoRA 摘要。静态合并 strength 2.0、alpha 128，seed 42，BF16 主干与原 FP32 敏感计算，VAE 混合精度、全局 FA2。两段都单次完整处理，1024×576、最终 25 fps。

- 八卡补测核对了[源码摘要](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/sha256-source.txt)、[镜像](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/image.txt)、[模型环境](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/engine.txt)、[权重](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/weights.txt)、[GPU 列表](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/gpu-ids.csv)、[拓扑](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/topology.txt)和[双向 peer access](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/peer.txt)。[逐卡显存与利用率采样](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/gpu.csv)和[实际参数复核](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/check_runs.py)按新批次单独保存。CSV 中 `batch` 区分测试日期，`scope=prior_f2` 标记上轮四卡对照。

### 自动测试

- [单卡测试](../../../../outputs/faceswap/cli-20261217T072700-1lEm/test-single-final.log) 运行 219 项，通过，依赖多张 GPU 的 Exchange 测试类在单卡跳过。[原生 API 集成](../../../../outputs/faceswap/cli-20261217T072700-1lEm/test-native-final.log) 1 项通过。
- [本轮八卡测试](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/test-eight.log) 启用 `FACESWAP_TEST_LONG=1`，45 项通过，耗时 88.255 秒，覆盖多卡 Exchange、长序列、P2P 和混合并行。[上轮八卡测试](../../../../outputs/faceswap/cli-20261217T072700-1lEm/test-eight-final.log) 同样通过。各测试套件有重复，未合并计数。
- [八卡命令复核](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/command-validation.log) 逐项比较了 12 组补测和 10 种可能的 F2 启动参数。14 组新请求的实际配置全部通过[运行记录核查](../../../../outputs/faceswap/cli-sp8-20261218T034401-wEtr/checked.log)。
- [参数解析检查](../../../../outputs/faceswap/cli-20261217T072700-1lEm/check_commands.py) 覆盖 67 个固定配置和 42 个可能的 F2 来源，共 109 种展开。服务请求覆盖测试确认对单个任务改动采样不会改写部署默认值。

