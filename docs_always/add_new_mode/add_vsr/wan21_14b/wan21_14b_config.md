# Wan2.1 14B VSR 推理配置

固定 121 帧 R1 主片上，**最快的无损配置是双 L40S 阶段流水线，486.52 秒/片，较原始 SwiftVR 加速 1.429×**。单 L40S 实验组合为 **520.61 秒/片，1.335×**。若交付要求仍是每帧 SSIM ≥ 0.985 且最大通道差 < 5，选双卡无损配置。单卡实验组合超出了这个范围，下面附有两份成品可直接对看。

| 配置 | 三次热测（秒/片） | 平均耗时 | 对 SwiftVR 加速 | 编码前 RGB（最低 SSIM / 最大通道差） | 成品解码 RGB（最低 SSIM / 最大通道差） |
| --- | --- | ---: | ---: | ---: | ---: |
| 双卡无损 | 485.87 / 488.53 / 485.16 | **486.52 秒** | **1.429×** | 1 / 0 | 1 / 0 |
| 单卡实验 | 512.42 / 538.96 / 510.45 | **520.61 秒** | **1.335×** | 0.978898 / 156 | 0.962177 / 138 |

两行均与原始单卡 SwiftVR 的 **695.08 秒/片** 比较，衡量的是单片端到端延迟。输入为 `wechat_20260806_140526.mp4`，121 帧、24 FPS、seed 42，生成画布 2560×1440，成品 2508×1440。每个 worker 先预热一整片，随后三次从接收请求计时到返回完整 MP4。质量取全部帧中的最低 SSIM，以及所有像素 RGB8 单通道绝对差的最大值。[冻结基线](opt/swiftvr_r1_baseline.json) · [双卡逐次记录](../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-benchmark/summary.json) · [单卡复测与逐次对齐记录](../../../../output_results/vsr_wan21_14b/r1-tail-recheck-V3AmSD/comparison.json)

若只有一张 L40S 且仍要满足上述门限，最快已验收结果为 **587.53 秒/片，1.183×**，两端逐帧均为 SSIM 1、最大差 0。换用下述单卡实验组合，同卡平均再省 **66.92 秒/片**。[单卡无损配置](opt/r1_single_split_kv.env) · [单卡无损实测](opt/single_kv_tile_results.md)

## 配置一 · 双卡无损

- **卡间调度**　一个 worker 使用两张 L40S，逻辑 `cuda:0` 运行 DiT，`cuda:1` 运行 VAE 和 CLIP。设置 `VAE_DEVICE=1`、`STAGE_OVERLAP=1`、`OFFLINE_WINDOWS=5`（三个环境变量均以 `SGLANG_WAN21_VSR_` 开头）。先准备五窗的条件，再由主卡计算下一窗 DiT，同时由副卡解码上一窗。DiT 保持 BF16，每窗执行三次，全片共 15 次。[双卡配置文件](opt/r1_stage_overlap.env)
- **推理与编码**　开启窗内 K/V 缓存及权重拆包、几何掩码和 RoPE 缓存、解码缓存预取、CLIP 提前返回、采样及媒体处理优化。VAE 使用 `mean_only,terminal_history,stream_blend`，成品使用 `libx264 slow`、CRF 12。预热和三次热测都逐帧核对了 121 帧编码前 RGB，四份 MP4 均与参考文件逐字节一致。[执行与精度记录](opt/pipeline_execution_results.md) · [无损输出视频](../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-benchmark/benchmark_0.mp4)
- **适用范围**　486.52 秒对应上表的横屏尺寸、121 帧五窗、960/128 解码分块和 CPU VAE 缓存。其他尺寸、帧数或运行参数若触发单卡回退，可在请求结果中查看 `stage_fallback_reason` 和 `vae_device`。[双卡启用条件](wan21_14b_usage.md)

## 配置二 · 单卡实验，允许超出原精度门限

- **DiT 与采样**　保留窗内 K/V 缓存及权重拆包、几何掩码和 RoPE 缓存。开启全 40 层 FP8 FFN 和融合 Norm1，每次前向有 39 层命中融合。仅在末窗最后一个 Euler 区间复用上一步速度场。全片仍执行 15 个积分区间，实际调用 DiT **14 次**。[单卡实验配置文件](opt/r1_single_experimental.env) · [逐层执行记录](../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/quality/dit-hits.jsonl)
- **VAE、CLIP 与编码**　VAE 使用 `mean_only,terminal_history,decoder_compile`，对整个 decoder 做静态编译，并保留解码缓存预取。CLIP 算到所需的倒数第二层即返回。成品使用 `libx264 fast`、CRF 12，`fast` 需要作为请求参数传入。[实测配置与原始计时](opt/single_combined_results.md)
- **画质与计时**　编码前有 3/121 帧、成品有 120/121 帧低于 SSIM 门限。两个边界各有 121/121 帧的最大通道差超限。表中采用同卡完整复测的三轮，末窗解码为 3.48、3.45、3.23 秒。先前出现 145.57 秒末窗停顿的批次单独保存在原始记录中。复测的预热和三次热测均复现了实验质量轮的逐帧 RGB 指纹与 MP4 哈希。[逐帧精度报告](../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/quality/alignment.json) · [实验输出视频](../../../../output_results/vsr_wan21_14b/r1-single-combined-20261202T030409/quality/full.mp4)

## 启用方式

在含当前仓库代码的推理环境中，从仓库根目录打开 Bash，启动前只加载所选配置。下例沿用项目的模型、输入和输出挂载。GPU 编号是示例，请按当前环境的可见设备替换。每次调用 `restore` 都会新建 worker，服务模式切换配置时需要重启 worker。[模型和目录挂载](wan21_14b_usage.md)

```bash
restore_r1() (
  set -e
  for setting in "${!SGLANG_WAN21_VSR_@}" "${!VSR_FLEX_@}" "${!VSR21_@}"; do
    unset "$setting"
  done
  unset VSR_X264_PRESET SGLANG_VIDEOEDIT_RESIDENT_LAYERS \
        SGLANG_VIDEOEDIT_OVERLAP_PREFETCH SGLANG_VIDEOEDIT_AUTO_RESIDENCY
  set -a
  source "docs_always/add_new_mode/add_vsr/wan21_14b/opt/$1.env"
  set +a
  CUDA_VISIBLE_DEVICES="$2" python -m sglang.multimodal_gen.runtime.wan21_vsr.cli restore \
    --model-path /models/wan21 --base-transformer /models/teacher \
    --lora-dir /models/student/lora --train-args /models/student/train_args.json \
    --input /workspace/vsr-source/test-data-v1/wechat_20260806_140526.mp4 \
    --dit-layerwise-offload --dit-offload-prefetch-size 1 --infer-chunk-tokens 28800 \
    --vae-stream-tiling decode --vae-cache-offload cpu --vae-tile 960 --vae-tile-overlap 128 \
    --seed 42 --crf 12 --x264-preset "${VSR_X264_PRESET:-slow}" --output "$3"
)
```

定义函数后，按需执行其中一行。

| 配置 | 启动命令 |
| --- | --- |
| 双卡无损 | `restore_r1 r1_stage_overlap 0,1 /output/r1-lossless.mp4` |
| 单卡实验 | `restore_r1 r1_single_experimental 0 /output/r1-experimental.mp4` |
