# Wan21VSR 热态推理的阶段衔接优化

本轮使用 R1 分块解码和固定的 121 帧视频，输入为 864×496，输出为 2508×1440。推理分为 5 个窗口，Read 和 Encode 各执行 37 次。端到端计时从已加载的 worker 接收请求开始，到成品返回结束。[输入与代码快照哈希](../../../../output_results/vsr_wan21_14b/handoff-20261130-VrmBjd/input-and-source-sha256.txt)

## 各处改动与独立测量

| 衔接位置 | 实现 | 验证结果 |
| --- | --- | --- |
| FFmpeg 读帧 → CPU 张量 | 顺序帧直接共享可写缓冲区。40 帧回看缓存只复制新帧，移除逐组拼接整段历史的数组复制。片尾按原索引取镜像帧。 | 每个版本交错测 6 次，37 组的取帧和关闭解码器平均从 2.448 秒降至 0.449 秒。含镜像填充的 145 个帧位置 RGB 哈希一致。范围为 CPU 取帧，不含上传和缩放。[读帧微基准](../../../../output_results/vsr_wan21_14b/handoff-20261130-VrmBjd/read-cpu-benchmark.json) |
| 输入帧 → 输出校色 | 色彩校正启用时，仅为包含实际输出帧的输入组计算参考颜色统计。末窗的镜像组仍按原样送入 VAE。 | 本片有 6 个纯填充组，参考统计从 37 组降为 31 组。 |
| RGB 帧 → FFmpeg 写管道 | 对大帧尝试申请 1 MiB 管道缓冲；系统限制扩容时沿用已有容量。每帧开始及长写入期间检查取消，轮询间隔上限为 200 ms。 | 在 121 帧真实 RGB 上，独立计数轮的写系统调用尝试从 23,428 次降至 1,578 次，管道内取消检查从 23,428 次降至 125 次。三轮无插桩写入均值为 3.437 秒和 3.419 秒，差异处于轮间波动范围内。所有输出文件哈希一致。[写帧微基准](../../../../output_results/vsr_wan21_14b/handoff-20261130-VrmBjd/write-cpu-benchmark.json) |
| Prepare → Finalize | 首次探测输入时保留音轨编码类型，MP4 封装复用该信息。旧格式元数据仍支持按需探测。 | 在同一成品视频流和 AAC 源音轨上交错测 6 次，单独 remux 平均从 0.406 秒降至 0.318 秒，每片少启动一次 ffprobe，成品 SHA256 一致。[封装微基准](../../../../output_results/vsr_wan21_14b/handoff-20261130-VrmBjd/remux-cpu-benchmark.json) |

50 项 Wan21VSR 单测通过，覆盖读帧回看、提前 EOF、写管道取消及多种容器的音轨处理。[单测结果](../../../../output_results/vsr_wan21_14b/handoff-20261130-VrmBjd/unit-final.log)

## 全片验证

使用同一段 121 帧输入、保存的编码前 RGB 和源音轨回放两个版本的媒体处理流程。两次回放的 MP4 文件 SHA256 相同，逐帧核对的 121 帧画面、媒体属性及 220 个音频包均一致。在固定的 CPU 测试张量上，跳过 6 组纯填充颜色统计后，全部 121 帧的参考均值和标准差仍逐字节一致。[媒体核对](../../../../output_results/vsr_wan21_14b/handoff-20261130-VrmBjd/replay-media.json) · [优化前回放](../../../../output_results/vsr_wan21_14b/handoff-20261130-VrmBjd/replay-before.json) · [优化后回放](../../../../output_results/vsr_wan21_14b/handoff-20261130-VrmBjd/replay-after.json)

GPU 整片对照使用固定输入和同一张 L40S，每个版本计划先跑一片预热，再跑一片热态请求。基线首片完成，用时 731.22 秒。2026-11-30 10:42:55 UTC，基线第二片运行时，8 张 GPU 同时报 Xid 79，宿主及新容器均无法取得设备句柄。优化后的热态整片耗时有待设备恢复后测量。[基线请求结果](../../../../output_results/vsr_wan21_14b/handoff-20261130-VrmBjd/before/results.json) · [内核事件](../../../../output_results/vsr_wan21_14b/handoff-20261130-VrmBjd/gpu-xid.log)

## 窗口写帧与下一窗输入重叠

窗内裁剪、校色、量化和 GPU → CPU 传输结束后，将本窗的 CPU RGB 缓冲交给一个后台线程，按帧序写入 FFmpeg。主线程随后处理下一窗的 Read 和 Encode，在 Condition 前确认上窗写入结果并发布实际写帧数。每个请求最多保留一个正在写入的窗口。最后一窗在封装前排空。单窗请求和启用对齐采集的请求同步写入。[请求实现](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py) · [写线程实现](../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/window_writer.py)

**独立媒体回放。** 使用已保存的 121 帧 2508×1440 RGB 和源音轨，保持 33、28、28、28、4 帧的分窗，与同步写帧交错对照 4 轮。四个窗间各留 2 秒模拟下一窗输入处理时，主线程在提交和等待写帧上平均耗时从 1.751 秒降至 0.066 秒。含 8 秒模拟间隔、编码器排空和封装的平均耗时从 15.186 秒降至 13.635 秒。去掉模拟间隔后，总耗时为 10.053 秒和 9.864 秒，各轮增减方向不同。两次预热和 16 次正式输出的 MP4 哈希全部相同，抽取两份逐帧比较，121 帧画面、时间戳和 220 个音频包一致。[回放记录](../../../../output_results/vsr_wan21_14b/async-write-20261130/cpu/replay-results.json) · [成品比较](../../../../output_results/vsr_wan21_14b/async-write-20261130/cpu/media.json)

63 项测试通过，其中 60 项在 CPU 上验证，3 项 CUDA 用例在 GPU 上验证。覆盖写帧背压、帧序、编码错误、取消、清理以及实际写帧进度。[CPU 单测](../../../../output_results/vsr_wan21_14b/async-write-20261130/unit.log) · [CUDA 单测](../../../../output_results/vsr_wan21_14b/async-write-20261130/unit-cuda.log)

### 单卡 121 帧热态推理对照

两边都包含上一轮读帧、写管道和音轨探测改动。固定模型代码快照、输入、seed、R1 解码设置和 FFmpeg 参数，使用同一张 L40S 和同一个常驻 worker。完整预热一次后，按“同步、异步、异步、同步、同步、异步”的顺序执行 6 个完整请求。两边使用相同的主机计时点，记录读帧、VAE 编码和每帧写管道的起止时间。表中“与下一窗输入重叠”取写管道调用与下一窗 Read/Encode 主机时间区间的交集。[请求计时与汇总](../../../../output_results/vsr_wan21_14b/async-write-20261130/full/summary.json) · [测量入口](../../../../output_results/vsr_wan21_14b/async-write-20261130/bench.py) · [计时点](../../../../output_results/vsr_wan21_14b/async-write-20261130/bench-dispatch.py)

| 指标 | 同步写帧 | 异步写帧 |
| --- | ---: | ---: |
| Write 主线程耗时（秒/片，三轮平均） | 2.61 | 1.18 |
| 写管道与下一窗输入重叠（秒/片，三轮平均） | 0.00 | 1.22 |
| Finalize 耗时（秒/片，三轮平均） | 3.82 | 3.74 |
| 端到端三轮耗时（秒/片） | 751.30 / 722.29 / 727.99 | 714.48 / 709.10 / 713.24 |
| 端到端平均 ± 样本标准差（秒/片） | 733.86 ± 15.37 | 712.27 ± 2.82 |
| PyTorch 峰值分配显存（GiB） | 34.15 | 34.15 |

Write 主线程耗时平均减少 **1.43 秒/片（54.7%）**，其中实测 **1.22 秒/片**的管道写入与下一窗输入处理重叠。端到端均值相差 21.59 秒，同时 VAE Decode 均值从 128.46 秒降至 116.66 秒，15 个去噪步之和从 515.38 秒降至 512.26 秒。三轮数据不足以将整片差值都归因于写帧。

预热与正式运行共 7 份 MP4，SHA256 全部相同，五个窗口累计写帧数均为 33、61、89、117、121。第一对同步与异步成品也逐帧核对了 121 帧画面、媒体属性、220 个音频包及时间戳。[全部成品哈希](../../../../output_results/vsr_wan21_14b/async-write-20261130/full/all-sha256.txt) · [媒体核对](../../../../output_results/vsr_wan21_14b/async-write-20261130/full/first-pair-media.json)
