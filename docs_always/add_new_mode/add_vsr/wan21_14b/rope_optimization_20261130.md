# Wan2.1 14B VSR 单卡 RoPE 优化

同一张 NVIDIA L40S（GPU 5）上，优化后 SGLang 热态处理 121 帧用 **662.39 秒**。相比优化前 SGLang 的 706.81 秒，每片节省 **44.42 秒（6.28%）**；相比同卡原算法的 698.74 秒，节省 **36.36 秒（5.20%）**。模型加载后，每组顺序执行一次首片和一次热态复跑。数字对应这段视频上的单次观测。[原始计时和分阶段结果](../../../../output_results/vsr_wan21_14b/rope-ab-82DT9e/review/timings.json) · [物理 GPU](../../../../output_results/vsr_wan21_14b/rope-ab-82DT9e/after/device.csv)

| 同卡同输入 | 初始化（秒） | 首片（秒） | 热态整片（秒） | 热态 DiT（秒） | 热态输出帧/秒 | 整片峰值显存分配（GiB） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原算法 | 97.26 | 730.39 | 698.74 | 512.00 | 0.17317 | 35.7 |
| SGLang 优化前 | 142.42 | 726.26 | 706.81 | 506.57 | 0.17119 | 34.15 |
| SGLang 优化后 | 119.53 | 707.02 | **662.39** | **464.86** | **0.18267** | 34.15 |

初始化单独计时。SGLang 热态的 DiT 节省 41.71 秒，VAE Decode 两轮分别为 115.90 和 116.53 秒。首片的 DiT 节省 42.83 秒，但解码由 124.67 增至 147.04 秒，首片端到端仅节省 19.25 秒。优化前后整片峰值均为 34.15 GiB。首次候选请求生成了融合内核的编译缓存，热态请求没有新增编译文件。[基线请求](../../../../output_results/vsr_wan21_14b/rope-ab-82DT9e/before/results.json) · [候选请求](../../../../output_results/vsr_wan21_14b/rope-ab-82DT9e/after/results.json)

**成品一致性。** 三种实现各生成两份 MP4，规格均为 2508×1440、24 FPS、121 帧。六份成品与历史冻结参考的文件 SHA256 均为 `e46628b4268642d9a40cf326ff1ffa2dc27053d1af9a108eab6bb8fb79061fe4`。复核脚本逐帧解码 RGB24，并比较时间戳、流属性及 220 个 AAC 包的内容与时间戳。[逐帧 MD5 与 PTS](../../../../output_results/vsr_wan21_14b/rope-ab-82DT9e/review/frame-md5.csv) · [媒体对照](../../../../output_results/vsr_wan21_14b/rope-ab-82DT9e/review/media.json) · [原始输入](../../../../output_results/vsr_wan21_14b/rope-ab-82DT9e/input/wechat_20260806_140526.mp4) · [优化版视频](../../../../output_results/vsr_wan21_14b/rope-ab-82DT9e/after/repeat.mp4) · [原算法视频](../../../../output_results/vsr_wan21_14b/rope-ab-82DT9e/reference/repeat.mp4)

## 计算改动

121 帧的 R1 输入需要 5 个窗口，每窗经过 3 个 DiT 步骤和 40 层自注意力。每片因此执行 600 次 Q、K 旋转位置编码。每个 2K 窗口有 129,600 个 token、40 个头，每头 128 维。单个 BF16 Q 张量约 1.24 GiB。

旧实现分别处理 Q 和 K，在偶数和奇数通道上依次用 PyTorch 做乘、加减和切片写入。新的 Triton 内核一遍读取 Q 和 K，各写一份最终输出。内核关闭乘加融合，沿用原实现的舍入顺序。角频率为 FP32 时乘、加减均用 FP32，角频率为 BF16 时各乘积先舍入至 BF16。模型的加载路径以及两种精度的测试见[微基准脚本](../../../../output_results/vsr_wan21_14b/rope-fused-20261130/benchmark.py)。

融合路径用于支持 BF16 的 NVIDIA GPU 上的连续 BF16 推理张量，频率表须满足单 batch 广播布局，每头 128 维。梯度开启、其他布局和数据类型沿用原先的 PyTorch 计算。[调用入口](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py) · [Triton 内核](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/rotary_kernel.py) · [回归测试](../../../../python/sglang/multimodal_gen/test/unit/test_wan21_vsr_rotary.py)

## 单次 Q/K 旋转的开销

独占 L40S 6，使用形状 `[1, 129600, 40, 128]` 的连续 BF16 Q、K，预热两次，交替执行原实现和融合实现各五次。下表为 CUDA event 计时中位数。显存指算子在已有输入之上的峰值分配，包含输出。[全部样本](../../../../output_results/vsr_wan21_14b/rope-fused-20261130/full.json) · [GPU 进程记录](../../../../output_results/vsr_wan21_14b/rope-fused-20261130/exclusivity.json)

| 频率精度 | 原实现 | 融合实现 | 原峰值增量 | 融合峰值增量 |
| --- | ---: | ---: | ---: | ---: |
| FP32，模型加载路径 | 82.105 ms | 8.349 ms | 6.18 GiB | 2.47 GiB |
| BF16 | 58.134 ms | 8.161 ms | 4.33 GiB | 2.47 GiB |

两种精度下，Q、K 各 663,552,000 个 BF16 输出元素均与原实现逐位相同。额外检查了正负零、次正规数和舍入边界，每种频率、每个输出各 131,072 个元素，也全部相同。5 项专项测试均在 GPU 上通过。[GPU 测试日志](../../../../output_results/vsr_wan21_14b/rope-fused-20261130/run.log)

## 复现整片对照

基础镜像为 `vsr3:20261117`。优化前用 `sglang-vsr-wan21-14b:20261130-rope-base`（ID `cc4bd950febc`），优化后用 `sglang-vsr-wan21-14b:20261130-rope2`（ID `d8b1a1e723c5`）。后者在前者上复制两个运行时文件及一个测试文件。镜像中也包含冻结的原算法。其余 SGLang 代码和依赖相同。[基线源快照与输入哈希](../../../../output_results/vsr_wan21_14b/rope-ab-82DT9e/sha256.txt) · [候选源码清单](../../../../output_results/vsr_wan21_14b/rope-ab-82DT9e/candidate-source/source.sha256)

在仓库根目录执行以下命令。每组使用新容器及独立编译缓存，模型加载后连续恢复两次同一段 121 帧原片。按 `full` 记录首片、`repeat` 记录热态，关闭 trace。三个程序应在同一张空闲卡顺序执行。下面使用新目录名，以保留已测结果。

```bash
r=output_results/vsr_wan21_14b/rope-ab-82DT9e
b=sglang-vsr-wan21-14b:20261130-rope-base
c=sglang-vsr-wan21-14b:20261130-rope2
bash "$r/run-clip.sh" native "$b" repro-before 5
bash "$r/run-clip.sh" native "$c" repro-after 5
bash "$r/run-clip.sh" reference "$c" repro-reference 5
```
