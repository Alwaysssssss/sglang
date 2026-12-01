# Wan2.1 VSR 单卡流程优化

## 121 帧全片结果

优化版在单张 L40S（GPU 5）上完整预热后连续三次恢复同一段 864×496 输入。2508×1440、24 FPS 输出每片耗时 703.76、702.23、711.10 秒，平均 **705.70 ± 4.74 秒**，吞吐 0.1715 输出帧/秒。每片 DiT 的 15 步平均合计 511.18 秒，三轮分别为 511.47、510.97、511.12 秒。预热耗时 735.34 秒，独立记录。[本轮计时](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/r1/native/benchmark.json) · [窗口耗时与资源](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/r1/native/benchmark_2.json)

| 同一输入和 R1 解码配置 | GPU | 端到端均值 ± 样本标准差（秒/片） | DiT 总时间均值（秒/片） | PyTorch 峰值分配（GiB） |
| --- | --- | ---: | ---: | ---: |
| 原算法，上一轮三次 | 4 | 703.80 ± 0.72 | 518.3 | 35.7 |
| 优化前 SGLang，上一轮三次 | 4 | 712.40 ± 0.67 | 523.10 | 34.1 |
| 优化后 SGLang，本轮三次 | 5 | 705.70 ± 4.74 | 511.18 | 34.1 |

相对上一轮 SGLang，实测均值减少 6.70 秒（0.94%），其中 DiT 减少 11.91 秒。相对上一轮原算法，端到端均值仍多 1.90 秒（0.27%）。跨卡、跨时段的数字包含主机和设备波动。GPU 5 上后续原算法预热写到 89/121 帧时，八卡出现 Xid 79，驱动报告 Xid 154、节点需要重启。GPU 5 的原算法与优化前 SGLang 均无完整热态样本，本轮不能据此判断 0.27% 差距的方向是否稳定。[历史同卡对照](dual_image_20261130.md) · [原算法中断日志](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/r1/reference/run.log) · [内核记录](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/xid.log)

**输出精确一致。** 优化版的预热及三轮计时成品分别与先前冻结的同序号原算法 MP4 对照。每对的全部 121 帧 RGB、帧时间戳、流属性和 220 个 AAC 包精确一致。八份文件 SHA256 均为 `e46628b4268642d9a40cf326ff1ffa2dc27053d1af9a108eab6bb8fb79061fe4`。R0 的 576×320、33 帧诊断中，70 个中间采集点与所有编码前 RGB 也精确一致。[四组媒体核对](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/r1/against-frozen-reference/) · [文件哈希](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/r1/artifact-sha256.txt) · [R0 指纹与像素](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/r0/trace.json) · [优化版成品](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/r1/native/benchmark_0.mp4)

第一次试跑期间，共享 `test-data-v1` 路径上的输入由 121 帧变为 50 帧，原算法读取中断。正式复测从 `test-data` 复制了与历史输入 SHA256 相同的 121 帧原片，两个实现均只读挂载此副本。后续复现脚本也先快照输入并保存哈希。[冻结原片](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/input/wechat_20260806_140526.mp4) · [输入哈希](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/input-sha256.txt)

## 把工作移到首次需要它的位置

| 计算或数据搬运 | 原 SGLang 实现 | 本轮实现 |
| --- | --- | --- |
| 固定 prompt 的 DiT 文本投影 | 每个 DiT forward 一次，每片 15 次 | 模型加载并合并 LoRA 后算一次，worker 生命周期内复用。T5 编码原已在初始化完成 |
| 三步 Euler 的标量时间步 | 每窗口每步创建 CUDA 标量 | worker 初始化时按配方生成三项。前缀置零仍按当前窗口处理 |
| 图像条件的 DiT 投影及图文拼接 | 每个窗口三步分别执行 | Condition 阶段每窗口一次，同窗三步共享。CLIP 的输入随窗口变化 |
| 交叉注意力的文本、图像 K/V | 每个 FFN 分块投影同一上下文 | 每层每次 forward 投影一次，各分块只生成自己的 query。2K 配置共 40 层、15 个 forward、每层 5 个块，每种 K/V 的投影组数从 3000 降至 600 |
| STA 的 gather 索引及池化分母 | 重做索引截断，分别为 K、V 创建计数张量 | 在已有的有界布局缓存内按网格和设备创建一次。恰好整除的网格直接求和 |
| STA 的 K/V 排列 | 先分配局部序列，随后拼接全局后缀，复制整个序列 | 一次分配最终布局，写入池化后缀和对齐补零。小规模计时之外另核对了完整成品 |
| FFmpeg 写帧 | CPU 重排 RGB，每帧构造 bytes，每次最多写 4096 字节 | GPU 上排列成连续 RGB24，直接传递数组缓冲区。编码器启动时设置非阻塞管道，按实际写入长度推进，管道满时仍能检查取消 |

输入帧、连续 VAE 的因果缓存、窗口前缀和随机数均属于当前请求。K/V 只活到本次 block 返回，便于逐层卸载并隔离下一个窗口。单卡测试沿用预取深度 1、BF16、分块 VAE 解码以及已有的编码参数。

两个直接验证重复计算的测试覆盖独立和融合 K/V 投影。旧代码每层三个分块观察到三组投影，改动后各一组。[旧代码测试](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/red.log) · [优化后单测](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/unit.log)

在 L40S 上对一个接近 2K 窗口的 BF16 张量比较 K/V 整理，先检查输出逐元素相同，再预热 4 次、计时 16 次。原路径 8.70 ms，新路径 4.34 ms。另用非整除网格、整除网格以及非连续输入测试池化，8 组均与原实现精确一致。[K/V 整理计时](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/sta-packing-gpu7.log) · [池化对照](../../../../output_results/vsr_wan21_14b/flow-opt-20261130/pooling-check.log)

## 复现

本次实测镜像为 `sglang-vsr-wan21-14b:20261130-flow1`（`sha256:d1a994201aca6f29641cddb658ea410a7872f9841b0af337758d16c5c0395cef`）。以下命令从仓库根使用该镜像与冻结输入复测，指定 GPU 5 和一个新的结果目录。

```bash
d=docs_always/add_new_mode/add_vsr/wan21_14b
VSR_INPUT_DIR="$PWD/output_results/vsr_wan21_14b/flow-opt-20261130/input" VSR_IMAGE=sglang-vsr-wan21-14b:20261130-flow1 bash "$d/benchmark_dual.sh" output_results/vsr_wan21_14b/repeat-flow1 5 decode live
```

从当前工作区另行构建可执行 `bash "$d/build_dual.sh" /afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3 sglang-vsr-wan21-14b:local-flow`，基础镜像为 `vsr3:20261117`。基准进行期间工作区另有视频读写等编辑，表中数字对应上述固定镜像。
