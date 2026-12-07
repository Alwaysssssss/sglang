# 单卡 BF16 权重拆包和 VAE 缓存留卡

在固定的 121 帧 R1 主片上，**只开启 K/V 权重拆包**是本批最快的逐位对齐配置，热态 **587.53 ± 0.48 秒/片**。相对冻结 SwiftVR 加速 **1.183×**，相对历史无损单卡减少 **9.03 秒/片（1.51%）**。加入 tile 留卡后变为 612.99 秒/片。[推荐的单卡配置](r1_single_split_kv.env) · [仅拆包的逐次审计](../../../../../output_results/vsr_wan21_14b/r1-split-hot-tile-20261202T092534/split-only/comparison.json)

## 整片热测

| 单卡配置 | 预热秒 | 三次热测秒 | 热态平均秒 | 峰值分配 GiB | 对齐 |
| --- | ---: | --- | ---: | ---: | --- |
| 历史 SGLang 基础配置 | 636.62 | 596.19 / 597.12 / 596.35 | 596.56 | 32.94 | 逐位一致 |
| 基础配置 + K/V 权重拆包 | 620.20 | 587.83 / 587.77 / 586.97 | **587.53** | 32.94 | 逐位一致 |
| 基础配置 + 拆包 + 左上 tile 留卡 | 780.72 | 620.03 / 612.40 / 606.54 | 612.99 | 37.00 | 逐位一致 |

两组新样本使用同一 GPU、镜像、输入、权重、种子、代码快照与计时驱动，依次在两个新 worker 上各运行预热和三次热测。两组共八个计时请求均逐帧核对编码前 RGB24，并核对整份 MP4。仅拆包组直接复用联合质量轮已与 SwiftVR 匹配的全部帧指纹和 MP4 哈希作为参照，八个请求的双端最低 SSIM 均为 1、最大通道差均为 0。历史基础配置来自更早的冻结批次。上述新配置的速度与画质结论覆盖这条主片。[联合配置审计](../../../../../output_results/vsr_wan21_14b/r1-split-hot-tile-20261202T092534/comparison.json) · [仅拆包各轮对齐记录](../../../../../output_results/vsr_wan21_14b/r1-split-hot-tile-20261202T092534/split-only/native/results.json)

仅拆包时，DiT 三轮平均 405.56 秒，历史基础配置为 415.87 秒。同批加上 tile 留卡，两组的解码阶段均值从 109.88 秒降至 109.39 秒，条件准备阶段则从 66.14 秒升至 90.23 秒，整片用时增加 25.46 秒。保留一块历史确实减少 CPU 和 GPU 间的搬运，但这条单卡流水线的整片表现更适合普通预取。两组末窗解码均约 4.67 秒。[仅拆包逐窗数据](../../../../../output_results/vsr_wan21_14b/r1-split-hot-tile-20261202T092534/split-only/native/benchmark_0.json) · [联合配置逐窗数据](../../../../../output_results/vsr_wan21_14b/r1-split-hot-tile-20261202T092534/native/benchmark_0.json)

本批沿用 121 帧 R1 主片、同一张 350 W L40S、2560×1440 生成画布、2508×1440 成品和 24 FPS。每窗执行三次 BF16 DiT，全片 15 次，x264 使用 CRF 12、`slow`。对照值来自冻结 SwiftVR 的 695.08 秒和第一批 SGLang 单卡的 596.56 秒。[SwiftVR 基线](swiftvr_r1_baseline.json) · [既有无损单卡](dit_batch_r1_20261201.md)

在基础配置上，`SGLANG_WAN21_VSR_SPLIT_KV_WEIGHTS=1` 让逐层卸载器在窗内已有图文 K/V 的步骤跳过相应权重后缀。`SGLANG_WAN21_VSR_VAE_EXPERIMENT=hot_tile` 将左上解码块的历史保留到下一窗，其余五块继续走 CPU 缓存预取。两个开关可以分别启用。[联合配置](r1_single_split_hot_tile.env)

### 执行路径与画质

联合配置的质量轮命中 15 次 DiT 调用，286 个中间事件与 SwiftVR 完全一致。121 帧编码前 RGB24 和成品解码 RGB24 均为逐帧 SSIM 1、最大通道差 0，输出 MP4 的 SHA-256 相同。[主片逐帧核验](../../../../../output_results/vsr_wan21_14b/r1-split-hot-tile-20261202T092534/quality/alignment.json)

前四窗结束时，每窗仍有 4.06 GiB 左上块历史位于 GPU，末窗结束时为 0。解码 tile 缓存双向累计搬运为 162.36 GiB，普通预取在同几何的独立回放为 194.83 GiB。整片质量轮 GPU 峰值分配为 37.00 GiB；既有单卡记录为 32.94 GiB。双向搬运量从缓存转移操作实际统计，窗末读数使用张量大小和设备元数据。[逐窗留卡及搬运记录](../../../../../output_results/vsr_wan21_14b/r1-split-hot-tile-20261202T092534/quality/full.json) · [既有预取回放](vae_execution_results.md)

### 复现

```bash
d=docs_always/add_new_mode/add_vsr/wan21_14b/opt
bash "$d/benchmark_single_candidate.sh" --require-quality \
  "$PWD/output_results/vsr_wan21_14b/r1-split-kv-new" 5 "$d/r1_single_split_kv.env"
```

复测留卡组合时，选用 `r1_single_split_hot_tile.env` 并指定新的输出目录。

`--require-quality` 先检查完整主片两端的逐帧指标和媒体结构，达标后才启动预热和三次热态计时。热测仍在每次请求后对齐全部编码前帧及成品。
