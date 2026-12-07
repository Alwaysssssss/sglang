# Wan2.1 VSR R1 双卡实验

## 实验范围

本轮把原单卡解码产生的五窗真实 HQ latent 直接送入两个 L40S。每个 tile 的解码权重与因果卷积历史固定在同一卡，归属按行列序号取模。A 卡执行 post-quant，并把逐窗输入复制至 B；同一对的两个 tile 由两个线程提交计算。A 卡按行列原序逐块融合。B 卡回传解码器原始 BF16，每个值在 A 卡精确扩为 FP32 后乘权、累加、归一化和裁限。队列最多有一个远端 tile。该入口面向冻结 latent 的离线实验。[双卡回放入口](replay_parallel_decode.py) · [单卡历史回放](../../../../../output_results/vsr_wan21_14b/decode-replay-BOcXs6/summary.json)

每个窗口在读取时间后，按显示顺序取完整、未校色的 2560×1440 FP32 RGB 帧，直接计算连续张量字节的 SHA-256 并与历史单卡记录比较。输入及权重文件也计算 SHA-256。首窗、中间三窗、末窗分别产出 33、28、28、28、4 帧，任一帧不同即停止。模型使用历史回放相同的 `vsr3:20261117` 镜像、BF16、960/128、CPU 历史缓存，双卡实验在末窗省略历史回存。每个窗口两张卡各解码三个 tile。[历史逐帧与输入哈希](../../../../../output_results/vsr_wan21_14b/decode-replay-BOcXs6/final-record.json)

## 双卡解码实测

| GPU 5 + 6，960/128 | 窗 1 | 窗 2 | 窗 3 | 窗 4 | 窗 5 | 合计 | FP32 RGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 首次，秒 | 35.85 | 35.29 | 38.25 | 38.60 | 3.04 | 151.03 | 121/121 逐位相同 |
| 同进程第二次，秒 | 41.89 | 41.57 | 30.35 | 29.65 | 2.92 | 146.38 | 121/121 逐位相同 |

两轮 allocated 峰值均为 A 11.79 GiB、B 10.24 GiB。每片 A→B 54.49 MiB、B→A 1.87 GiB。A 端等待远端 tile 的 GPU 事件区间合计分别为 1.73、2.38 秒；此项包含依赖等待。单卡历史 none 热态中位数为 117.69 秒，prefetch 为 113.26 秒。双卡 CPU 缓存组合第二轮比历史 prefetch 慢 33.13 秒，消耗 292.77 GPU·秒/片解码。两者日期、设备组合、cache 调度和同机负载不同。当前证据支持保留单卡生产解码。该实验未产生 H.264 封装文件，精度结论截至 FP32 解码帧。[双卡原始窗口、卡号与哈希](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/cpu.json) · [单卡窗口记录](../../../../../output_results/vsr_wan21_14b/decode-replay-BOcXs6/summary.json)

本机 PCIe 拓扑为 PHB，GPU 5/6 均属 NUMA 节点 0，读写 P2P 均可用。双卡源与目标缓冲均常驻显存，5 次复制逐次同步后计算中位数。1.84 MB latent 单向为 14.80–17.41 GB/s；22.12 MB RGB tile 为 25.01–25.13 GB/s；1.327 GB hidden 为 26.31–26.33 GB/s，单次约 50.4 ms。首轮双向复制共用默认流，存在隐式依赖；该数值不代表同时收发上限。每个方向的接收内容逐字节检查。[实测链路样本](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/cpu.json)

### 将各卡的三个 tile 历史留在显存

同样的六块和五窗在 GPU 4/6 上运行。首轮和第二轮各自逐帧验证未校色 FP32、经过原配方校色与裁剪的编码前 RGB24，随后各自编码并与参考交付比较。每轮的 121 帧均逐位一致；两份最终 MP4 逐字节相同，音频包和视频时间戳相同。编码前和交付的最差帧最大通道差均为 0，SSIM 均为 1。[五窗与交付证据](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/gpu.json) · [本轮应用的代码摘要](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/pair2-source.sha256)

| 显存缓存的双卡解码 | 窗 1 | 窗 2 | 窗 3 | 窗 4 | 窗 5 | 解码墙钟 | A / B 峰值 allocated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 首轮，秒 | 14.05 | 11.55 | 11.57 | 11.58 | 1.66 | 50.41 s | 19.91 / 18.36 GiB |
| 同进程第二轮，秒 | 13.65 | 11.59 | 11.61 | 11.61 | 1.67 | 50.11 s | 19.91 / 18.36 GiB |

每片传 54.49 MiB post-quant 输入和 1.87 GiB BF16 tile。第二轮显式回传和计算流等待共 0.105 秒，主线程等待远端 Python 任务返回共 0.033 秒。其 50.11 秒解码消耗 100.22 GPU·秒；双卡 CPU cache 的热样本为 146.38 秒，单卡历史 CPU prefetch 为 113.26 秒。历史单卡的缓存位置、当时负载与本次不同，因此该差值同时包含缓存驻留与并行计算。各轮时间均排除逐帧核验、编码和封装。[CPU 缓存的双卡样本](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/cpu.json) · [完整双卡运行记录](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/gpu_tiles.log)

### 生产入口与调度

在两个不同的可见 CUDA 设备上使用 `SGLANG_WAN21_VSR_VAE_DEVICE=1`、`SGLANG_WAN21_VSR_DUAL_TILE=1`，并显式设置 `SGLANG_WAN21_VSR_OFFLINE_WINDOWS` 覆盖整片窗口数（本例为 5），可为 1440×2560 的 960/128 网格启用双卡解码。VAE 卡持有原始模型与融合缓冲；DiT 卡仅增持一份 decoder 权重和三个 tile 的因果缓存。每个请求分别创建和回收两边的历史与一个远端线程；设备间使用 CUDA 事件交接，取消检查在每个 tile 的每个 latent 之前执行。末窗结束清空 tile 历史。生产入口仅在横屏 1440×2560 生成、1440×2508 输出、121 帧和已验收的完整五窗配方启用；尺寸、片长及分组未覆盖等情况进入同 worker 单卡逐窗路径。两个双卡开关同时启用时由 VAE 卡解码整窗，并与另一卡的下一窗 DiT 重叠。sidecar 的 `dual_tile_requested` 与 `dual_tile_active` 区分请求和实际执行， `dual_tile_bytes` 单列归属分卡的 latent 和 BF16 RGB 传输，并保留阶段分卡计数。[生产实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/dual_tile_decoder.py) · [请求选择及回收](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py) · [完整请求试验启动参数](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/run-native-tile.sh)

原生 2K 请求的同步逐窗方案首写 134.84 秒，完整交付 661.84 秒，五窗 DecodeStage 合计 74.55 秒。DiT / VAE 两卡峰值 27.93 / 39.25 GiB。前 33 帧 RGB 逐位一致，下一窗的第 9 个连续 LQ 编码组（从 0 起）开始偏离；第 33 帧编码前像素 `(y=63,x=728,R)` 从参考 140 变为 145。完整比对发现编码前 88/121 帧超限，最差 SSIM 0.997621、最大通道误差 74；交付端 121/121 帧超限，最差 SSIM 0.979738、最大通道误差 70。流结构、时间戳及音频仍对齐。该方案超出逐帧门限。独立的双卡故障测试在远端 tile 抛错后拒绝继续使用半成品缓存，重建请求后两窗在不同 CUDA 流下逐位复现。[逐窗及显存](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/full-tile/full.json) · [首个偏差](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/full-tile/first-divergence.json) · [编码前及交付端全帧](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/full-tile/alignment.json) · [双卡故障测试](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/full-tile-fault.log)

同一份权重与代码仅将离线组上限设为 5，先完成全部 LQ 编码，再按原顺序执行五窗 DiT，最后按窗做双卡解码。该次提交到交付 602.93 秒、首写 523.02 秒，五窗 DecodeStage 合计 73.11 秒；DiT / VAE 峰值为 19.02 / 32.36 GiB，逐窗记录的进程 PSS 最大 44.87 GiB。全 286 个跟踪事件逐位相同，121/121 编码前 RGB 最大通道差 0，最差 SSIM 1。完整 MP4 与基准 `e46628b4…61fe4` 字节相同。每次 2K 请求在已有阶段交接 177.16 MiB 之外，另传 54.49 MiB post-quant latent 和 1.87 GiB BF16 tile。生产入口仅允许显式离线组覆盖整片时启用常驻 tile，其它长度和调度继续用既有窗口解码。与下一节的阶段重叠候选相比，该单次有跟踪的作业交付更晚 75.28 秒，首写更晚 278.97 秒。[全预编码逐窗统计](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/full-tile-group/full.json) · [全 121 帧逐帧校验](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/full-tile-group/alignment.json) · [整片交付 SHA 和时间](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/full-tile-group/results.json) · [同快照启动参数](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/run-native-tile-group.sh)

## DiT / VAE 阶段分卡完整请求

GPU 4 保留 DiT 和 Euler 历史，GPU 6 执行 VAE 与 CLIP。两次运行均使用同一条 121 帧 2K R1 素材、seed 42、960/128 网格、CPU VAE 缓存和媒体优化，并打开跟踪。同步分卡逐窗执行。阶段重叠方案先准备五个窗口的编码和条件，主线程进行本窗 DiT，单独的 VAE 线程解码上一窗。两种方案都只将必要的 latent 及条件移过卡界，共 185,766,400 字节。比对覆盖全部 286 个事件、编码前 121 帧、最终 MP4 全文件 `e46628b4…61fe4`。[同步分卡精度](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-split/alignment.json) · [阶段重叠精度](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-overlap/alignment.json)

| 单个跟踪请求 | 提交到交付 | 首次写出 | DiT / VAE 峰值 allocated | 完片双卡成本 |
| --- | ---: | ---: | ---: | ---: |
| 同步分卡，逐窗交错 | 692.22 s | 168.29 s | 15.61 / 32.39 GiB | 1,384.44 GPU·秒 |
| 五窗成组，上一窗解码与本窗去噪重叠 | 527.65 s | 244.05 s | 15.71 / 32.36 GiB | 1,055.30 GPU·秒 |

这次完整请求提早 164.57 秒交付（23.8%），首写推迟 75.77 秒。同步路径每窗累计交付 33、61、89、117、121 帧分别用时 170.29、307.36、447.40、583.19、686.60 秒；重叠路径分别为 245.86、336.38、426.07、516.61、521.48 秒。五窗的预编码和跨卡重叠两个因素共同改变了调度。两个数据点各来自一个有跟踪的请求。[同步分卡请求](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-split/results.json) · [同步逐窗记录](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-split/full.json) · [重叠分卡请求](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-overlap/results.json) · [重叠逐窗记录](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-overlap/full.json)

同一 121 帧 R1 的无 trace 服务基准另做一次预热（487.51 秒），三次热态交付 485.87、488.53、485.16 秒，中位 485.87 秒；三次首写分别为 216.82、220.27、217.75 秒。预热与三次热请求各自在成品返回后通过 MP4 SHA-256。编码前逐位对齐来自同配方独立精度轮。[阶段重叠服务基准](../../../../../output_results/vsr_wan21_14b/media-offline-r1-Imaxl4/stage-benchmark/results.json)

### 实际双卡取消与小桶回退

验收程序使用测试快照在远端首窗 VAE 第一层因果卷积和主卡次窗 DiT patch 完成后记录 CUDA 事件位置、线程、设备和单调时钟。两者都已进入实际计算时，由调用端写生产取消标记。程序检查工作线程、future、因果流、临时目录、目标文件和 sidecar，并在同一服务进程、同一 engine 上恢复输出到原目标。完成的请求先核对编码前 RGB 与 MP4 的全文件 SHA，再对有差异的成品逐帧应用双边界门限。[验收程序](verify_stage_overlap_cancel.py)

在入口加上几何准入之前，576×1024 的 caption34 两窗样本确证双卡同时执行、取消后释放和同 worker 重试。取消前对照与恢复片的编码前 SHA 和 MP4 SHA 分别相同。两片相对已冻结的 caption34 却均出现第 9 个 LQ 编码组偏差，编码前第 33 帧超限（0 起算），最大通道误差 26、最差 SSIM 0.998851；交付端 34/34 帧超限，最大通道误差 27、最差 SSIM 0.986474。该结果使小桶改走主卡逐窗执行。[两次输出及取消状态](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-cancel/requests.json) · [双卡时序](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-cancel/observations.json) · [预编码和交付端精度](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-cancel/recovered-quality.json)

在实际准入的横屏 121 帧五窗上复用先前完整对照。次窗 DiT patch 已在主卡完成，首窗 VAE 卷积已在另一卡的独立线程完成；此时写取消标记，远端线程在 177.8 ms 后退出，原调用在 29.44 s 后返回取消。两卡共享的该 engine 被同一 worker 继续使用，原目标无临时目录、成品或 sidecar。重新提交的完整片恢复了全部 286 个跟踪事件、121 帧编码前 RGB 和交付 MP4 的冻结 SHA，回收断言全部通过。[实际双卡和线程时序](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-cancel-r1/observations.json) · [验收断言](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-cancel-r1/alignment.json) · [成品 SHA](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-cancel-r1/requests.json) · [286 个跟踪事件](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-cancel-r1-trace.json)

修正入口后，另一份配置为双卡重叠和五窗组的生产 worker，按 caption34 → 横屏 2K → caption34 连续处理三个请求。三个请求始终在同一个 PID 和 engine 执行。每次恢复均比对各自冻结的预编码全帧 RGB 和 MP4；合计 189 帧在两端均逐位相同。小桶两次都实际移回主卡、关闭离线分组与重叠，成品 SHA 为 `e42109bf…45a3`。中间的五窗请求重新在两卡间重叠，成品 SHA 为 `e46628b4…1fe4`。三个请求的跟踪事件分别为 103/103、286/286、103/103；阶段激活传输分别为 0、185,766,400、0 字节。这次验证覆盖一个 2K 素材和一个字幕小桶素材，其他输入应按实测范围解释。[逐请求 RGB 和 MP4](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-mixed/requests.json) · [入口与同 worker 断言](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-mixed/alignment.json) · [跟踪事件与实际路由](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/stage-mixed-traces.json) · [配置及启停命令](../wan21_14b_usage.md)

## 双卡链路和分片算子

第二组实验使用 GPU 4/6。1.327 GB hidden 的单向回放为 26.24 / 26.29 GB/s；为相反方向使用独立流后，双向同时交换的合计为 38.12 GB/s。另用两张卡各自发起两份 768 MiB 锁页 H2D，代表量级相近的层权重传输。并发时一份 hidden 的源流复制事件中位数为 65.11 / 65.04 ms。孤立单向的端到端中位数约 50.6 ms。所有传输在计时后检查接收值，H2D 竞争测试仅模拟传输大小与并发。[GPU 4/6 实测](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/link.json)

用 R1 真实首窗第一个时间步在同一份 Q/K/V、FFN 输入、权重与已存层输出上回放。序列分片时两个 rank 分别持有连续一半 token，将 Q/K/V 改分为完整序列的 20 个头，在各自卡计算，再把输出换回原来的序列位置。每条路径均在第一次和第二次执行后逐元素比较。表中单卡数为同次实验中另一个 worker 在相同全宽捕获上的三次热回放墙钟中位数，双卡为一次热回放，包含显式复制和同步。[双卡逐元素对照](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/shards.jsonl) · [单卡同输入样本](../../../../../output_results/vsr_wan21_14b/dit-roadmap-r1/ops.jsonl) · [分片实现](replay_parallel_dit.py)

| 真实算子 | 单卡热态 | 双卡首轮 / 热态 | 双卡对齐 | 决定 |
| --- | ---: | ---: | --- | --- |
| 第 0 层一个 28,800 token FFN 块，按扩展通道切 TP | 34.76 ms | 347.0 / 47.96 ms | 两个 rank 得到相同合并值；每份 147,456,000 个 BF16 元素中 37,139,524 个与全宽基准不同，MAE 0.0006363，最大 0.125 | 部分和经过 BF16 舍入，耗时增加，停止扩展。层误差无法判断最终画质门限。 |
| 第一个局部 STA 层，SP=2 | 180.04 ms | 28.06 s / 305.53 ms | 共 663,552,000 个输出 BF16 逐位一致 | 本机显式拼接与交换后的热态层耗时增加。 |
| 第一个全局稀疏层，SP=2 | 186.09 ms | 2.65 s / 325.62 ms | 4,092,520 个块索引和 663,552,000 个输出 BF16 逐位一致 | 同上。 |

## 20+20 层切分、驻留和多请求调度

两卡各持连续 20 层，A 执行 pre、B 执行 post，velocity 返回 A。边界除了 1.24 GiB 的 hidden，还显式传输已投影图文条件、时间调制、RoPE，合计每次 1.367 GiB（返回 velocity 另计）。每个原始输入先按固定哈希验证，然后分别和存储的首窗、带前缀窗 step 0 的 BF16 velocity 全张量比较。两个冻结窗口来自同一素材，首窗与带前缀窗使用原请求 seed 42 加窗号，分别以 42、43 初始化噪声。实验独立提交两份互异的输入，性能口径截至单次 DiT forward。[PP 回放实现](replay_pp_windows.py) · [输入摘要](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/dit-inputs.sha256)

| 配置与工作量 | 实测墙钟 | H2D 权重 | A/B 峰值 allocated | velocity 逐位对照 |
| --- | ---: | ---: | --- | --- |
| 20+20 逐层卸载，首窗单请求，首轮 | 53.75 s | 30.09 GiB | 14.97 / 14.39 GiB | 完全一致 |
| 同上，前缀窗单请求，热态 | 26.78 s | 30.09 GiB | 14.97 / 14.39 GiB | 完全一致 |
| 同上，每层加载后先后处理两个 B=1 输入 | 53.82 s / 两份 | 30.09 GiB | 16.33 / 15.76 GiB | 两份均完全一致 |
| 同上，B=2，同一首窗输入复制两份，该形状首轮 | 59.91 s / 两份 | 30.09 GiB | 27.77 / 27.11 GiB | 每份 6,389,990 个分量不同，MAE 0.007188，最大差 0.265625 |
| 20+20 全常驻，首窗单请求，首轮 | 48.03 s | 0 | 28.51 / 27.93 GiB | 完全一致 |
| 同上，前缀窗单请求，热态 | 26.58 s | 0 | 28.51 / 27.93 GiB | 完全一致 |
| 同上，A/B 两段并行流水，两个 B=1 输入 | 40.40 s / 两份 | 0 | 28.51 / 27.95 GiB | 两份均完全一致 |

等切分消除权重 H2D 后，前缀窗单次仅缩短 0.20 秒，单个热样本不足以确定稳定收益。在逐层轮转中，两份真实不同的输入只加载一遍权重，仍平均 26.91 秒/份。全常驻且有两份输入填流水时平均 20.20 秒/份，仍需与真实视频双副本的每 GPU·小时完成帧数分开判断。B=2 发生舍入漂移，同时达到更高峰值；本次没有 B=2 的热态吞吐或五窗最终画质验收。[逐层卸载原始数据](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/pp_offload.jsonl) · [两段常驻原始数据](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/pp_resident.jsonl)

### 取消、未取消请求与重试

另一次逐层卸载回放先验证首窗全 40 层。随后首窗 A 在 B 卡完成第一个远端 block 时取消，同时另一份带前缀的输入已在 A 卡推进前半段。相同线程和权重管理器完成前缀窗，再从头重试首窗。后两份 velocity 与各自基准逐位一致。三段合计 66.85 秒，包含 A 的取消前工作、幸存输入和完整重试。CUDA 同步并交还预取槽后，A 卡 live allocated 回到原值，B 卡比主线程预热多 9.125 MiB。相同卡上的独立对照把已预热的真实第 0 层 FFN 从主线程改到线程池，三次运行均与冻结 FFN 相同，池线程每次空闲分配都比主线程预热多 9,568,256 字节；清除两份线程级 cuBLAS 工作区共归还 19,136,512 字节。因此 PP 的差量与一次新增工作区大小相符。测试注入的是可恢复的层间取消，未模拟 GPU 掉卡。[线程工作区逐次实测](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/thread-workspace.json) ·[输入和输出 SHA、显存前后值](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/pp_cancel.jsonl)

## 两个独立生产 worker 的混合队列

在 GPU 4、6 各启动一个完整 Wan21 worker。固定正式输入文件哈希 `657e32ec…f95491`，取 62、33、62、1、33、1 帧的独立请求，每次均生成 320×576。两个 33 帧预热后，将六个请求同时加入队列，共 192 帧。这组短片由同一源素材截取，覆盖不同窗口数；工程上比较两种分派，不能代表不同镜头或 2K 正式桶的线上分布。[双副本脚本](benchmark_replicas.py) · [逐请求统计 A](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/replicas-direct/replica0/results.jsonl) · [逐请求统计 B](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/replicas-direct/replica1/results.jsonl)

| 热态队列策略 | 两卡总用时 | 排队 P95 | 每 GPU·小时帧数 | 对齐 |
| --- | ---: | ---: | ---: | --- |
| 按请求序号轮询 | 67.12 s | 57.62 s | 5,149 | 6/6 MP4 SHA-256 相同 |
| 按已分配预计窗数选 worker | 60.65 s | 50.29 s | 5,699 | 6/6 MP4 SHA-256 相同 |

两个预热成品也逐个通过，合计 14/14。两卡各自峰值 allocated 为 5.70 GiB。含子进程的请求结束 PSS 快照最大值分别为 47.26、46.28 GiB（非同时峰值）；两 worker 加载耗时 123.88、140.69 秒。计时包含同一队列内上一个成品的哈希核验间隙，截止最后一个成品返回。P95 是六个样本的 nearest-rank 值。每项策略仅测一轮且顺序固定。按窗数分配在这组工作量上节约 6.47 秒；没有单副本吞吐样本，故未计算 1→2 扩卡效率。成品精确比较可覆盖解码后的交付 RGB，本次双副本性能轮未采集编码前 RGB。[轮询结果](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/replicas-direct/round_robin.json) · [按窗数结果](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/replicas-direct/by_windows.json)

首次启动在这个小桶使用通用 STA 掩码建表，两个 `ptxas` 为各自的 8.9 MiB PTX 持续编译超过五分钟时终止了该次预热，尚未产出视频。正式队列改用已校验的 `SGLANG_WAN21_VSR_GEOMETRY_MASK=1`，保留两份独立单卡服务及相同输入输出配方。所有表中数据取自后一次完整运行。实验末尾框架先记录两个 scheduler 完成 shutdown，其本地父进程在退出宽限时间后强制清理；宿主观测两卡显存归零。[启动与收尾日志](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/dp_direct.log) · [实验启动脚本](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/run-pair.sh)

### 跨素材、seed 和方向的双副本验收

另起两个生产 worker，用预先冻结的四个留出请求按窗数分发。A 收到横屏字幕 62 帧（seed 43）、纹理场景 2 帧（seed 17）与 33 帧（seed 42），B 同时运行竖屏 150 帧（seed 31）。四个请求共三种源视频、247 帧。每项核对输入文件和基准 MP4 的 SHA-256，再比较整份编码前 RGB24 与交付 MP4。四份编码前 RGB 和四个交付成品均逐字节一致，各帧最大通道误差 0、SSIM 1。[冻结输入](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/replicas-holdout/source.sha256) · [横屏三次请求](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/replicas-holdout/replica0/results.jsonl) · [竖屏请求](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/replicas-holdout/replica1/results.jsonl)

该轮开启精度跟踪，省去预热，两个 worker 加载 139.60、136.81 秒。两者都就绪后同时投放四个请求，全交付 180.25 秒，排队 P95 113.52 秒。按 5 秒间隔汇总两个进程树 PSS 的观测峰值为 107.66 GiB。该轮与上一表在分辨率、片长、素材、开启跟踪和预热状态上均有差异。[留出队列原始结果](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/replicas-holdout/by_windows.json) · [并发主存样本](../../../../../output_results/vsr_wan21_14b/dual-tile-r1-FG1hA2/replicas-holdout/by_windows-pss.json)

## 七种策略的结果边界

| 方向 | 本轮结论 |
| --- | --- |
| 视频级 DP | 原生双 worker 将六个短请求按窗数分配后，比轮询少 6.47 秒。两个 worker 的每个成品都与其冻结时长参考相同。 |
| DiT / VAE 阶段并行 | 同步分卡跟踪整片 692.22 秒，五窗预编码配合跨窗重叠为 527.65 秒，两者每帧和成品均逐位相同。首写延后 75.77 秒。 |
| 双卡空间 tile | CPU cache 双卡热解码 146.38 秒；固定三块历史在每张卡显存时降至 50.11 秒。显存缓存两轮回放均完全对齐。同步逐窗将误差传入后续编码；整片全预编码后可全量逐位对齐，602.93 秒交付。 |
| DiT 20+20 层 PP | 同等分段下，驻留与逐层卸载在单个中窗 step 只相差 0.20 秒；热态采用两份冻结输入填充两段流水时为 40.40 秒。 |
| FFN TP | 同输入热回放显著慢于单卡，且产生部分和舍入差异。尚未在编码前/交付图像上验收。 |
| 序列 SP | 显式 token/head 交换的局部和全局两层逐位通过，当前链路与实现使单层耗时增加。 |
| 两卡微批及逐层轮转 | B=2 的 velocity 有差异；顺序执行独立 B=1 的逐层轮转可验证地少传一次权重，保持两个不同输入的 velocity。全 40 层分段取消并重试后两份结果仍然逐位一致。B=2 的独立多素材整片验收尚缺。 |

轻微差异门限要求每帧 RGB 同时满足 SSIM ≥ 0.985、最大绝对通道误差 < 5，并在编码前和最终交付端分别检查。层级回放仅报告其实际比较边界。[七种方案的验收设计](pipeline_inference_plan.md#52-七种可以分别验证的策略)
