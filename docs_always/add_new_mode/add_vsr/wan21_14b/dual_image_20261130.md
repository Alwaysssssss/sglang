# Wan2.1 VSR 双实现镜像与单卡对照

## R1 完整视频结果

同一镜像、同一张 NVIDIA L40S、同一段 121 帧视频，原算法与 SGLang 的输出逐字节相同。SGLang 在三轮热态测试中平均每片多用 8.60 秒（+1.22%），PyTorch 峰值分配显存约低 1.6 GiB。结果适用于本次分块解码、单请求串行和固定输入配置。

| 单卡指标 | 原算法 | SGLang 八阶段实现 |
| --- | ---: | ---: |
| 三轮端到端用时（秒） | 703.89 / 703.04 / 704.47 | 712.10 / 713.16 / 711.93 |
| 平均耗时 ± 样本标准差（秒/片） | 703.80 ± 0.72 | 712.40 ± 0.67 |
| 平均吞吐（输出帧/秒） | 0.1719 | 0.1698 |
| PyTorch 峰值分配显存（GiB） | 35.7 | 34.1 |
| 预热请求（秒） | 730.06 | 742.36 |

预热与正式三轮共得到四对成品。每对的 121 帧 RGB 解码结果及时间戳、视频和音频流属性、220 个 AAC 包及时间戳均一致。八份 MP4 的 SHA256 均为 `e46628b4268642d9a40cf326ff1ffa2dc27053d1af9a108eab6bb8fb79061fe4`。[成品哈希清单](../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/artifact-sha256.txt) · [逐帧与音轨核对](../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/benchmark_2-media.json)

每片包含 5 个窗口、15 次 DiT forward。原算法日志中的三轮 DiT 用时均为 518.3 秒，SGLang 三轮对窗口内各步求和后平均为 523.1 秒。表中显存取两侧 `max_memory_allocated`，驱动预留、CUDA 上下文及 NCCL 分配另计。[原算法日志](../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/reference/run.log) · [SGLang 窗口记录](../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/native/benchmark_2.json)

[原算法计时](../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/reference/benchmark.json) · [SGLang 计时](../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/native/benchmark.json) · [原算法成品](../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/reference/benchmark_0.mp4) · [SGLang 成品](../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/native/benchmark_0.mp4)

### SGLang 八阶段耗时

单张 L40S 处理整段 121 帧视频，每轮共 5 个窗口。下表从预热后的三轮日志中提取各阶段的 `finished in` 记录。每轮先累加该阶段的全部调用，再计算三轮平均。占比以端到端平均耗时 712.40 秒为分母。[逐阶段运行日志](../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/native/run.log) · [端到端计时](../../../../output_results/vsr_wan21_14b/dual-20261130/r1-gpu4/native/benchmark.json)

| 阶段 | 每片调用次数 | 第 1 轮（秒/片） | 第 2 轮（秒/片） | 第 3 轮（秒/片） | 三轮平均（秒/片） | 端到端占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prepare · 初始化读写器、规划窗口 | 1 | 0.06 | 0.08 | 0.06 | 0.07 | 0.01% |
| Read · 读取和预处理输入帧 | 37 | 3.14 | 3.17 | 2.96 | 3.09 | 0.43% |
| Encode · VAE 编码输入帧 | 37 | 58.40 | 58.36 | 59.14 | 58.63 | 8.23% |
| Condition · 构造前缀、掩码和 CLIP 条件 | 5 | 2.65 | 2.65 | 2.65 | 2.65 | 0.37% |
| Denoise · 每窗执行 3 步 DiT 去噪 | 5 | 523.30 | 523.48 | 522.53 | 523.10 | 73.43% |
| Decode · VAE 分块解码 | 5 | 113.05 | 113.66 | 112.99 | 113.24 | 15.89% |
| Write · 裁剪、校色、量化并写帧 | 5 | 7.34 | 7.36 | 7.29 | 7.33 | 1.03% |
| Finalize · 关闭写入器、封装视频和音轨 | 1 | 3.63 | 3.68 | 3.68 | 3.67 | 0.51% |
| **请求端到端** | **1** | **712.10** | **713.16** | **711.93** | **712.40** | **100%** |

Read 和 Encode 按帧组各执行一次。首窗处理 9 组，后续 4 个窗口各复用 2 组、新处理 7 组，因此每片各调用 37 次（9 + 4 × 7）。其中 31 组来自原视频，6 组用于末窗镜像填充。**37 次 Read 合计平均 3.09 秒/片，37 次 Encode 合计平均 58.63 秒/片**，折合单次分别约 84 毫秒和 1.58 秒。[逐组执行逻辑](../../../../python/sglang/multimodal_gen/runtime/pipelines/wan21_vsr_pipeline.py) · [窗口复用和取帧逻辑](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py)

八个阶段平均合计 711.77 秒，与请求端到端计时相差 0.62 秒（按舍入前数据计算）。

## 镜像与复现

本机 Docker 标签为 `sglang-vsr-wan21-14b:20261130`，镜像 ID 为 `sha256:6712d5688833a626b197b998729870f7cd460d1762b704bbce4d126774c7a9b4`。基础镜像为 `vsr3:20261117`（`sha256:047b6a97705d5240dd10f040df4b1a1c5b45a7efed218bfb000419ce5db1e61c`）。构建时打包了本分支工作区的 SGLang 八阶段实现和原仓库的 Wan2.1 推理源码。容器内原算法入口为 `/workspace/vsr-source/scripts_wan21/infer_sr_ar.py`，SGLang 入口为 `python -m sglang.multimodal_gen.runtime.wan21_vsr.cli`。两者共用 torch 2.11.0+cu128、diffusers 0.36.0、transformers 4.57.3 和 FFmpeg 8.0.1。[构建日志](../../../../output_results/vsr_wan21_14b/dual-20261130/build.log)

从 SGLang 仓库根目录执行以下命令。脚本使用本机权重和输入的只读挂载，第二条命令在 GPU 4 上以 R1 分块解码重新运行两个实现。输出目录须为新目录。

```bash
d=docs_always/add_new_mode/add_vsr/wan21_14b
bash "$d/build_dual.sh" /afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3
VSR_INPUT_DIR="$PWD/output_results/vsr_wan21_14b/flow-opt-20261130/input" \
bash "$d/benchmark_dual.sh" output_results/vsr_wan21_14b/repeat-r1 4 decode live
```

## 对照口径

- 两边使用同一个 DMD student `dmd_v4_euler_step300/lora`、teacher 合并权重、训练配方和输入 `wechat_20260806_140526.mp4`。固定 seed 42、BF16、三步 bridge Euler 和 2K 桶。输入为 864×496，121 帧。生成尺寸为 2560×1440，裁切后输出为 2508×1440。[输入、配方与 student 哈希](../../../../output_results/vsr_wan21_14b/dual-20261130/input-sha256.txt)
- R1 的原算法和 SGLang 在同一张 L40S 上串行测试，各容器仅可见该卡。原算法使用 block offload（2 个 GPU slots），SGLang 使用框架逐层卸载（prefetch=1），两者均将 VAE cache 卸载到 CPU，使用分块解码。原算法直接调用其 Engine，SGLang 经过 DiffGenerator、scheduler 和 worker。
- 各自以新进程加载模型，完整预热一次，再连续计时三次。端到端时间从提交已加载模型的请求到 MP4 写完返回，包含读帧、超分、编码和音轨封装。每次处理 121 帧，吞吐按 121 除以端到端秒数计算。计时期间关闭张量采集。每对同序号 MP4 均使用 FFmpeg 核对全部解码 RGB 帧、媒体字段，以及音频包的数据哈希和时间戳。
- 镜像内 Wan21 单测 31 项通过。GPU 0 的第一次原算法试跑遇到同卡另一进程占用约 15.3 GiB，分配 3.96 GiB 时 OOM。该次在独立目录保存，性能统计使用 GPU 4 的重跑。[单测日志](../../../../output_results/vsr_wan21_14b/dual-20261130/unit.log) · [GPU 0 日志](../../../../output_results/vsr_wan21_14b/dual-20261130/r1/reference/run.log)

## R0 短片中间结果

在另一张单独可见的 L40S（宿主 GPU 6）上，两套实现依次处理同一视频的前 33 帧，生成 576×320，使用常规 VAE 解码。70 个对应采集点的指纹全部相同。全部 33 帧编码前 RGB 的 MAE、MSE 和最大通道误差均为 0。最终 MP4 的 33 帧画面、媒体字段和 61 个 AAC 包也全部相同。此项覆盖一个窗口，完整 2K 视频的结论见 R1 对照。[张量与 RGB](../../../../output_results/vsr_wan21_14b/dual-20261130/r0-smoke/trace.json) · [成品媒体](../../../../output_results/vsr_wan21_14b/dual-20261130/r0-smoke/media.json)
