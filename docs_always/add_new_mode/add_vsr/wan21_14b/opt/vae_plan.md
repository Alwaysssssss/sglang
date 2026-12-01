# VAE 编解码、因果缓存和分块网格实施计划

首个实验只用现有开关，在同一张 L40S 上比较当前默认的 `terminal` 与 `prefetch`。目标是量出 CPU 缓存搬运占用的**关键路径秒数**，以及为隐藏这段时间实际多花的显存。固定 DMD student、三步 DiT 和 960/128 网格；优先复用 R1 的五窗真实 latent。[服务参数和模式](../wan21_14b_usage.md) · [解码回放](../benchmark_decode_replay.py)

## 已有基线

- 121 帧样例的编码流共读 37 组，保留末窗的 6 组镜像输入。解码流只消费 31 个新 latent，五窗依次消费 9、7、7、7、1 个。每个空间块有独立的时序历史。已实现单组编码简化、选择性保存 CLIP 输入帧、末窗丢弃 encoder 历史和末窗逐 tile 释放 decoder 状态。后两项触发条件和实现不同，需要分别记录。[已上线的实现与数字](已实现的无损加速.md) · [请求执行](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py)
- 历史独立解码回放以旧 `none` 为对照，`prefetch` 五窗中位数 117.69 → 113.26 秒，峰值 11.62 → 15.46 GiB，双向缓存搬运 219.18 → 194.83 GiB。此差值同时包含融合权重复用、下一块预取和末窗释放。12 月 1 日默认 `terminal` 已释放末窗状态，须与它重新配对测量。[回放数据](../../../../../output_results/vsr_wan21_14b/decode-replay-BOcXs6/summary.json)
- 已有一次 L40S 上整片 R1 开启 VAE 全缓存留卡的 OOM 记录。缓存有效字节、PyTorch 预留显存、整卡剩余显存及锁页分配要分别采集。首选按 tile、按槽有限留卡。[全留卡失败现场](../../../../../output_results/vsr_wan21_14b/r1-cache-none-Wc6By3/restore.log)

## 固定网格的实施顺序

| 实验与状态 | 独立实施内容 | 判定与下一步 |
| --- | --- | --- |
| 预取净收益，可直接测 | 用现有回放分别测 `none`、`terminal`、`blend`、`prefetch`，每次从新流开始。先用 `none/terminal` 量末窗回存，用 `none/blend` 量融合复用，再用 `terminal/prefetch` 比较可部署组合。纯预取效应另设相同融合、相同末窗释放的串行对照，或在非末窗比较 `blend/prefetch`。 | 报告每窗 H2D/D2H 字节、计算流等待、第一帧和五窗时间、分配/预留峰值。若独立回放有收益，转入有 DiT 权重卸载的完整请求，复核峰值所在阶段。 |
| 末次历史写入，需开发 | 在 `StreamingVAE.encode/decode` 明确传递本流的末组标志；在因果卷积与上采样模块区分本次读取和留给下一次的 clone。只裁掉确认再无消费者的历史写回。编码末组包含镜像，解码末组按每个 tile 的最后一个 latent 判定。 | 保留上次历史参与最后一次卷积，检查首片仅一组、单窗及多窗尾部；逐组 latent、末帧像素和输入给后续层的张量均核对。观察 R0 卷积工作区选择，出现像素差异时恢复原寿命。 |
| 固定预算下部分留卡，需开发 | 为 `_move_cache` 增加每槽字节、等待时间与复用距离记录。基于各阶段显存余量，先固定保留一个 tile 或一组高频小槽；再试按节省的暴露秒数/常驻 GiB 选槽。按原 dtype 和原顺序读写，跨请求清空。 | 对比 CPU 全卸载；记录整片而非仅解码回放的峰值、host pinned 和 copy stream 等待。若多占显存压缩 cuDNN 工作区、触发重新分配或推高端到端耗时，降低预算直至回到全卸载。 |
| 卷积与缓存布局，需开发 | 冻结 encoder 首帧、四帧组、decoder 首个/第二个/稳定 latent 的状态，分别计时 Conv3d、历史拼接、cache clone、空间 attention 和上采样。先试一次复用尺寸固定的历史拼接缓冲，再单独试热点卷积的 channels-last-3d 布局或 cuDNN 算法。 | 包含两端布局转换、额外工作区和动态切桶。按层查首个 BF16 差异，候选布局只有通过逐帧校验才归入无损路线。热点子段的编译/捕获对照单列。[编译计划](compile_cuda_graph_plan.md) |
| 离线按 tile 连续解两窗，需开发 | 首窗照常输出。待后续两个 DiT 窗的新 latent 齐备后，每个 tile 连续消费这两窗的状态再换块。每个输出窗分别按原行列顺序累加 FP32 tile，并保留校色所需统计量。五窗按 1+2+2 处理。 | 把保留的两窗 latent、RGB 累加器和新增等待计入峰值及耗时。两个组内边界理论少传约 97.41 GiB，按真实字节和完成时间验证。若首写、显存或离线吞吐不合预算，恢复逐窗解码。[调度预算](../inference_cost_analysis_20261130.md) |

上述改动的主要落点是 `StreamingVAE._decode_tile_cache`、`_move_cache`、`encode/decode` 和卷积层的 `feat_cache` 更新。新增异步流时，每次复用前等待该缓存最后一次读写完成；取消、异常、末窗以及接着执行下一个视频均走同一清理路径。[流式 VAE](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py) · [VAE 网络](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/autoencoder_kl_wan.py)

## 单独验收有损网格

1. 在同一份 121 帧 HQ latent 上固定缓存策略，把 960 方块改为 1440，重叠均为 128。现有回放固定 960/128，第一轮可直接用服务参数对照；若扩展回放，应从新流、空缓存开始并保存浮点帧。1440×2560 画布从 6 块变为 2 块，单块空间 attention 的成本会上升。历史两窗组合实验同时改过 DiT 常驻层数，不能据其整片差值预测本网格收益。[旧配置对照](../../../../../output_results/vsr_wan21_14b/stage-budget-r1-mPPmM4/comparison.json)
2. 若两块方案的峰值过高，开发独立高、宽的矩形 tile；先测 784×1344，固定重叠后检查 2×2 块的贴边起点、实际重叠、四块交点和逐像素权重和，再补竖屏桶。若速度受融合制约，再单独扫 overlap；每组重新初始化空间网格和各 tile 的因果历史。
3. 每组输出整帧、重叠条带、四块交点、首窗和末窗边界的 MAE、PSNR、最差帧及最大差位置。先看裁切校色后的 RGB，再看同编码参数下的成品；有高清真值时另报恢复质量。在独立的字幕、细纹、低照和运动片上按约定画质预算决定是否作为可选配置。[成品逐帧统计](../../../../../output_results/vsr_wan21_14b/tile-quality-review-ceEdIn/decoded.json)

## 交付

每项提交独立参数或可逆改动、冻结输入指纹、逐窗 JSON、内存曲线、一致性或画质表。无损项按同环境重复请求比较全部 37 个编码 latent、121 帧浮点解码和 RGB24；计时轮关闭 trace，基线与候选完整预热后同卡交错至少三对。输出每片实际节省秒数和资源增量，只有组合回归通过后再选择默认策略。[编码和解码已存回放](../../../../../output_results/vsr_wan21_14b/vae-three-CWIJnL/summary.json)
