# SAM3 单卡 GPU 性能对比

## 2026-12-02 · 图片实例候选回传与视频逐帧后处理

本轮基线为 12 月 1 日已启用解码和跟踪 FPN 优化的 SGLang。各组在同一张 L40S 上分批比较改动前后版本，使用相同素材、权重、提示和输出格式。表中为预热后的单请求本机 HTTP 中位耗时，包含结果导出。

| 任务 | 每端正式次数 | 修改前 | 修改后 | 耗时变化 |
| --- | ---: | ---: | ---: | ---: |
| 200 帧文本概念分割 | 3 | 31.86 s | 31.40 s | -1.5% |
| 200 帧单目标固定 ID 跟踪 | 3 | 17.95 s | 17.59 s | -2.0% |
| 图片单目标，框加点 | 24 | 174.6 ms | 157.8 ms | -9.6% |
| 图片双目标，多候选 | 24 | 222.8 ms | 195.8 ms | -12.1% |
| 16 帧文本概念分割 | 5 | 3.55 s | 3.62 s | +1.9% |
| 2 帧概念分割，文本加框 | 5 | 1.31 s | 1.33 s | +2.1% |

两组短片的正式计时范围重叠，本轮未观察到稳定的短片端到端收益。图片优化端的服务启动时同卡有其他任务；另用常驻模型在同一进程交替测量，单目标从 76.14 降至 64.57 ms（1.18×），双目标从 102.66 降至 76.20 ms（1.35×），各 16 组配对均更快。[端到端汇总与观测范围](../../../resources/sam3/performance/video-postprocess-49Rq73/summary.json) · [图片进程内逐次计时](../../../resources/sam3/performance/video-postprocess-49Rq73/image/core.json)

- **图片实例。** 同图多个对象复用提示解码所需的图像特征；GPU 选出最高分候选，服务只回传选中的布尔掩码和全部候选分数。测试同时核对了候选索引、候选分数和最终产物。
- **固定 ID 跟踪。** 单卡单对象且启用 perflib 时，GPU 将掩码投影到行和列，合并回传用于判空和求框，仅可见对象回传完整掩码。在 960×540 的可见对象微基准中，单帧后处理从 0.993 降至 0.318 ms；200 帧 HTTP 请求的中位耗时缩短 2.0%。[四种分辨率的后处理微基准](../../../resources/sam3/performance/video-postprocess-49Rq73/tracker-micro/summary.json)
- **概念分割。** 掩码 NMS 复用候选索引，零或一个候选时直接返回。自 IoU 计算复用掩码转换和面积；单卡 HTTP 正向传播限制场景末尾的检测预取。16 帧请求的视觉检测由 17 次降至 16 次。两个候选的 NMS 微基准从 879 降至 725 µs；优化后实际视频的视觉编码和检测解码中位耗时仍分别为 45.43 和 35.15 ms/帧。[NMS 微基准](../../../resources/sam3/performance/video-postprocess-49Rq73/concept-short/nms_micro.json) · [改动前阶段计时](../../../resources/sam3/performance/video-postprocess-49Rq73/concept-short/stages_baseline.json) · [改动后阶段计时](../../../resources/sam3/performance/video-postprocess-49Rq73/concept-short/stages.json)

所有正式计时请求的对象 ID、掩码、框和分数均与参考对齐。另通过 7 组 GPU 参考用例、12 项 CPU 测试和 4 项 GPU 后处理回归，覆盖反向传播、双目标中途纠正、空掩码、单像素框和隐藏对象。[GPU 参考对齐](../../../resources/sam3/performance/video-postprocess-49Rq73/optimized/alignment/alignment.json) · [双向跟踪对齐](../../../resources/sam3/performance/video-postprocess-49Rq73/optimized/reverse_check.json) · [CPU 测试](../../../resources/sam3/performance/video-postprocess-49Rq73/cpu-final.log) · [GPU 后处理测试](../../../resources/sam3/performance/video-postprocess-49Rq73/gpu-test.log)

## 2026-12-01 · 解码优化版与原始 SAM3 的端到端加速比

同一张 L40S 上，200 帧固定 ID 跟踪从 **31.71 s 降至 18.03 s（1.76×）**，吞吐从 6.31 提升到 11.09 FPS。同一视频的文本概念分割加速 **1.12×**。三项图片任务的中位耗时变化均在 5% 以内。

| 任务 | 输入 | 原始 SAM3 | 当前 SGLang SAM3 | 加速比 | 耗时变化 |
| --- | --- | ---: | ---: | ---: | ---: |
| 文本概念分割 | 200 帧视频 | 35.44 s | 31.77 s | 1.12× | -10.4% |
| 单目标固定 ID 跟踪 | 200 帧视频 | 31.71 s | 18.03 s | 1.76× | -43.1% |
| 文本概念分割 | 16 帧视频 | 5.68 s | 3.79 s | 1.50× | -33.3% |
| 单目标固定 ID 跟踪 | 16 帧视频 | 5.62 s | 2.64 s | 2.13× | -53.0% |
| 文本加框概念分割，阈值 0.99 | 2 帧视频 | 3.70 s | 1.49 s | 2.48× | -59.7% |
| 双目标跟踪，分别用掩码和点初始化 | 2 帧视频 | 3.76 s | 1.21 s | 3.09× | -67.7% |
| 概念分割，文本加框 | 图片 | 249 ms | 240 ms | 1.04× | -3.5% |
| 单目标实例分割，框加正负点 | 图片 | 179 ms | 182 ms | 0.98× | +1.6% |
| 双目标实例分割，多候选掩码 | 图片 | 242 ms | 230 ms | 1.05× | -4.6% |

加速比为原始端中位耗时除以当前端中位耗时。两端使用相同权重、素材和提示，各项先预跑一次，再串行计时。图片每项正式测量 10 次，2 帧和 16 帧视频各 5 次，200 帧视频各 3 次。短片段取自同一段 200 帧视频。原始端计时覆盖部署入口 `deploy.tasks.run_case`，当前端计时覆盖本机 HTTP 请求、调度和任务完成，两端均包含结果写盘。

9 组任务共 56 对正式运行，逐图、逐帧比对了 1,410 对结果。对象 ID 一致，掩码差异像素数、框坐标和分数的最大差值均为 0。[逐次耗时、加速比及对齐记录](../../../resources/sam3/performance/task-matrix-Bk5ljc/original/summary.json)

## 2026-12-01 · 单卡视频解码与跟踪延迟

在同一张 L40S 上，对同一段 200 帧 `bedroom.mp4` 使用首帧框提示。两个版本均启用仅跟踪 FPN、BF16 和 TorchCodec CPU 解码。使用相同的 8 核 CPU 绑定，每个长度先预跑一次，再顺序发送本机 HTTP 请求，计时至逐帧 NPZ 归档完成、任务成功。表中为中位数，括号为最小值和最大值。

| 返回帧数 | 修改前 | 修改后 | 耗时缩短 | 端到端 FPS |
| --- | ---: | ---: | ---: | ---: |
| 16 帧，4 次 | 6.24 s（6.00–6.70） | 2.59 s（2.56–2.75） | 58.5% | 2.56 → 6.18 |
| 200 帧，3 次 | 21.05 s（20.94–21.40） | 17.97 s（17.88–18.00） | 14.6% | 9.50 → 11.13 |

修改前和修改后在同一张卡上分两批运行。前次仅跟踪 FPN 的 200 帧记录为 19.58 s，本轮修改前为 21.05 s，表中百分比按本轮配对基线计算。[修改前逐次耗时](../../../resources/sam3/performance/decoder-ready-20261201/baseline/samples.json) · [修改后逐次耗时](../../../resources/sam3/performance/decoder-ready-20261201/optimized/samples.json)

CPU 缓存按解码进度保存帧，前台可直接取得已完成的帧，省去等待后台一批 16 帧解码结束的时间。关闭会话会停止剩余解码，垃圾回收沿用会话关闭路径。解码器独立交替测量 4 次，从构造到可读首帧的中位耗时从 565 ms 降至 39 ms。完整顺序解码仍会缓存所有帧，支持反向访问。倒序读取全部 200 帧的预处理张量，两版 SHA-256 相同。[解码实现](../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/io_utils.py) · [解码器对照](../../../resources/sam3/performance/decoder-ready-20261201/decoder.json)

修改后 7 个正式计时请求共 664 帧，均与参考输出逐帧对齐，对象 ID 一致，掩码差异像素数、框和分数最大差值均为 0。另通过 7 个 GPU 参考用例和 10 项 CPU 测试，含读取已完成帧和提前关闭的并发回归测试。[GPU 参考用例](../../../resources/sam3/performance/decoder-ready-20261201/optimized/alignment/alignment.json) · [CPU 测试](../../../resources/sam3/performance/decoder-ready-20261201/cpu.log)

另在一张 L40S 上对视觉主干 `trunk.forward` 单独测试 `torch.compile(fullgraph=True)`（默认 Inductor，使用修改前解码器）。同进程交替执行 200 帧实例跟踪，各预跑一次、正式测量三次，包含媒体读取、CPU 输出和会话关闭。eager 中位数 19.52 s，编译后 19.95 s。按帧核对的一对完整视频中，199 帧的掩码、27 帧的框存在差异，ID 和分数一致。服务默认保留 eager。[编译实验及逐次计时](../../../resources/sam3/performance/visual-compile-20261201/summary.json)

## 2026-12-01 · 固定 ID 实例跟踪的特征金字塔优化

**相对原始 SAM3，200 帧固定 ID 实例跟踪本轮实测加速 1.56×。** 在同一张 L40S 上使用同一段 `bedroom.mp4`、首帧框和权重，各端预热后正式运行三次。原始 `deploy.tasks.run_case` 的中位耗时为 **30.56 s**（30.22–30.71 s），当前 SGLang 本机 HTTP 请求为 **19.58 s**（19.52–19.82 s），端到端耗时缩短 **35.9%**，吞吐从 **6.54 提高到 10.22 FPS**。两端均包含结果导出，当前端还计入 HTTP 与调度。三对正式任务累计 600 帧，对象 ID 相同，掩码差异像素、框和分数的最大差值均为 0。[本轮原始端对照及逐帧校验汇总](../../../resources/sam3/performance/tracker-fpn-20261201/original/summary.json) · [原始端计时脚本](../../../resources/sam3/performance/tracker-fpn-20261201/original.py)

本轮基线是上一轮已经跳过检测头的 SGLang。单卡实例跟踪仍执行一次共享视觉主干，现在只生成 tracker 使用的三个尺度的特征金字塔（FPN）和位置编码，跳过检测分支的投影，以及原本生成后会丢弃的最低分辨率层。[视觉编码实现](../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/vl_combiner.py) · [FPN 投影实现](../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/necks.py)

在 L40S 上，对同一个 `bedroom.mp4` 首帧和同一份模型权重交替调用完整视觉编码与仅跟踪编码，每条路径各预热 6 次、正式测量 40 次。CUDA 事件记录的单帧视觉编码中位耗时从 **47.78 ms 降到 45.27 ms**。以调用前的 PyTorch 已分配显存为基准，本次调用的额外峰值从 **265.25 MiB 降到 183.25 MiB**。三个尺度的特征与位置编码逐元素完全一致。[单帧测量与显存记录](../../../resources/sam3/performance/tracker-fpn-20261201/visual/summary.json)

| 固定 ID 实例跟踪 | 本轮基线（双 FPN） | 仅跟踪 FPN | 耗时缩短 |
| --- | ---: | ---: | ---: |
| 16 帧，本机 HTTP，4 次中位数 | 5.79 s | 4.36 s | 24.7% |
| 200 帧，本机 HTTP，3 次中位数 | 20.83 s | 19.58 s | 6.0% |
| 200 帧，同进程交替测量，4 次中位数 | 19.76 s | 19.09 s | 3.4% |

HTTP 测量在同一张 L40S 上依次运行两个版本。200 帧任务的正式耗时范围分别为 20.43–21.58 s、19.52–19.82 s。上一轮原始端的中位数为 32.38 s，本轮复测为 30.56 s。两轮原始端耗时有波动，本轮 FPN 的增益取双 FPN 与仅跟踪 FPN 的同卡对照。16 帧的基线范围也较宽（4.63–6.04 s），短视频的 24.7% 降幅受运行时波动影响。[HTTP 汇总](../../../resources/sam3/performance/tracker-fpn-20261201/summary.json) · [双 FPN 逐次耗时](../../../resources/sam3/performance/tracker-fpn-20261201/baseline/samples.json) · [仅跟踪 FPN 逐次耗时](../../../resources/sam3/performance/tracker-fpn-20261201/optimized/samples.json)

进程内对照使用另一张 L40S，在同一进程中交替切换视觉分支、颠倒先后次序，每种模式预跑一次完整视频，随后各测四次。计时覆盖媒体读取、推理、CPU 结果和会话关闭。四组配对中仅跟踪 FPN 均更快。整段任务的 PyTorch 已分配显存峰值从 8,935.45 MiB 降至 8,888.88 MiB，减少 46.57 MiB。[进程内逐次耗时与峰值显存](../../../resources/sam3/performance/tracker-fpn-20261201/core/summary.json)

逐帧比对新旧版本的 7 对正式 HTTP 请求，累计 664 帧的对象 ID、掩码、边框和分数逐字节相同。另测两个对象从视频中间向前、向后传播，12 帧共 24 个对象观测的掩码、边框、分数均与参考一致。7 组 GPU 参考用例及 9 项 CPU 测试全部通过。[正式任务输出比对](../../../resources/sam3/performance/tracker-fpn-20261201/all_timed_alignment.json) · [双对象双向传播](../../../resources/sam3/performance/tracker-fpn-20261201/optimized/reverse_check.json) · [GPU 参考用例](../../../resources/sam3/performance/tracker-fpn-20261201/optimized/alignment/alignment.json) · [CPU 测试记录](../../../resources/sam3/performance/tracker-fpn-20261201/cpu/contract.log)

## 2026-12-01 · 跳过检测头后与原始 SAM3 的对照

**200 帧固定 ID 实例跟踪的端到端加速比为 1.63×**。同一段卧室视频从 32.38 秒降到 19.92 秒，每次节省 12.46 秒，耗时缩短 38.5%。16 帧实例跟踪缩短 21.6%。收益随任务变化，16 帧文本概念分割的中位耗时增加了 8.2%。

### 业务端到端结果

耗时列给出中位数，括号内为正式运行的最小值和最大值。加速比 = 原始耗时 ÷ 当前耗时，大于 1 表示当前更快。耗时变化以原始耗时为分母，视频 FPS = 返回帧数 ÷ 中位耗时。各项均用未舍入的时间计算。

| 任务 | 原始 SAM3 | 当前 SGLang SAM3 | 加速比 | 耗时变化 | FPS（原始 → 当前） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 图片概念分割 | 240.9 ms（234.3–258.8） | 235.7 ms（223.5–259.2） | 1.02× | 缩短 2.2% | — |
| 图片实例分割 | 178.9 ms（173.7–184.2） | 173.1 ms（169.4–185.7） | 1.03× | 缩短 3.2% | — |
| 16 帧视频概念分割 | 5.27 s（4.78–6.26） | 5.70 s（5.61–5.75） | 0.92× | 增加 8.2% | 3.04 → 2.81 |
| 16 帧视频实例跟踪 | 5.51 s（5.02–5.60） | 4.32 s（4.27–4.48） | 1.28× | 缩短 21.6% | 2.91 → 3.70 |
| 200 帧视频概念分割 | 34.53 s（34.35–35.21） | 33.38 s（32.84–36.72） | 1.03× | 缩短 3.3% | 5.79 → 5.99 |
| 200 帧视频实例跟踪 | 32.38 s（31.40–32.55） | 19.92 s（19.77–20.12） | 1.63× | 缩短 38.5% | 6.18 → 10.04 |

两种长度的实例跟踪中，当前版本最慢的一次也快于原始端最快的一次。两项图片任务和两项视频概念任务的观测范围均有重叠，表中的小幅差异只代表本轮共享机器上的样本。16 帧概念分割中，当前端传播阶段的中位耗时为 4.16 秒，五个阶段以外的时间中位数为 0.76 秒，后者包含会话清理、服务调度和客户端等待。[原始端逐次记录](../../../resources/sam3/performance/original-vs-current-20261201/original.jsonl) · [当前端逐次记录](../../../resources/sam3/performance/original-vs-current-20261201/http.jsonl) · [当前端阶段计时](../../../resources/sam3/performance/original-vs-current-20261201/sglang-stages.json)

### 200 帧实例跟踪的进程内对照

去掉 HTTP、调度和产物写盘后，原始实现的中位耗时为 **28.51 s**，当前实现为 **18.87 s**，加速比 **1.51×**，耗时缩短 **33.8%**。三次正式观测的范围分别为 27.97–28.87 s 和 18.83–18.93 s，折合 7.02 → 10.60 FPS。

这组实验在另一张 L40S 上单独配对，两端使用同一块卡和相同的 CPU 绑定。计时从读入视频、创建会话开始，覆盖首帧框提示、200 帧传播、结果转为 CPU 数组和会话关闭，计时边界同步 CUDA。每端先预热，再丢弃一次全片预跑，正式测 3 次。该口径包含 CPU 和 GPU 工作，适合衡量推理流程本身的变化。[进程内汇总](../../../resources/sam3/performance/original-vs-current-20261201/core/summary.json) · [原始端逐次耗时](../../../resources/sam3/performance/original-vs-current-20261201/core/original.json) · [当前端逐次耗时](../../../resources/sam3/performance/original-vs-current-20261201/core/sglang_core.json)

### 输出一致性

对两端各 **36 个正式任务**的 NPZ 按绝对帧号和对象 ID 逐一配对，共比较 **1,380 帧次、2,060 个逐帧对象观测**，覆盖所有正式重复。帧号和对象 ID 全部一致，最小掩码 IoU 为 **1.0**，差异像素数、最大框坐标偏差和最大分数差均为 **0**。[六组性能与精度汇总](../../../resources/sam3/performance/original-vs-current-20261201/summary.json) · [逐帧对齐脚本](../../../resources/sam3/performance/original-vs-current-20261201/compare.py)

### 对照条件

- **版本与硬件。** 原始端使用项目 SAM3 工作树 `ae8591cc61ee4582f8ba7b0ed07f78de376e2462` 及配套的 `deploy` 封装。当前端使用 SGLang 工作树 `2c5c4fc3af26a451b58f2eb43c6319bc628a8a8f` 加本次测量留档的运行时补丁。两端在同一张 NVIDIA L40S 上依次运行，使用相同的 `sam3.pt`、CUDA/BF16、8 个 PyTorch CPU 线程和 TorchCodec CPU 解码。容器为 `vsr3:20261117`，Python 3.11.10、PyTorch 2.9.1+cu128、TorchCodec 0.9.1，模型构建参数为 `compile=False`。[原始部署封装校验值](../../../resources/sam3/performance/original-vs-current-20261201/original-deploy.sha256) · [当前运行时补丁](../../../resources/sam3/performance/original-vs-current-20261201/sglang-sam3.patch)
- **输入与重复次数。** 图片为 1800 × 1200 的 `truck.jpg`，概念任务使用文本和正框，实例任务使用框、正点和负点。视频为 960 × 540、30 FPS 的 `bedroom.mp4`，概念任务使用文本 `person`，实例任务使用首帧的一个框。16 帧任务读取同一份 200 帧源文件。四种模式先预热，图片每项正式测 10 次，16 帧每项测 5 次，各丢弃一次预跑。200 帧每项测 3 次，排在同一素材的短片测试之后。
- **计时边界。** 原始端从调用 `deploy.tasks.run_case` 到返回，含解码、推理、结果校验和落盘。当前端从客户端发出本机 HTTP 请求计到任务完成，含调度、worker、会话清理和落盘，视频约每 20 ms 轮询一次。图片两端均写 NPZ 和 PNG。原始视频端写逐帧 NPZ、JSONL 和摘要，当前视频端写内含逐帧 NPZ 的 ZIP。文件使用同一共享文件系统，关闭叠加预览，不使用对象存储和回调。单请求顺序测量，冷启动、产物下载和并发吞吐均在计时范围之外。[测量脚本](../../../resources/sam3/performance/original-vs-current-20261201/benchmark.py) · [运行环境与启动命令](../../../resources/sam3/performance/original-vs-current-20261201/run.sh)

### 本轮已包含的优化

- **固定 ID 实例跟踪。** 首帧给定目标后，单卡 tracker 直接取视觉主干特征。同一帧的多个对象提示复用这些特征，逐帧传播跳过概念检测头、NMS 和检测结果预取。概念分割仍运行检测头以发现新对象。[跟踪路径](../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/sam3_video_inference.py) · [该改动的独立 HTTP 对照](../../../resources/sam3/performance/tracker-20261201-nejsnn/summary.json)
- **检测与轨迹关联。** 常规帧的检测分数留在 GPU，关联结果合并回传，减少逐帧等待。[关联实现](../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/sam3_video_base.py)
- **结果导出。** 图片和视频逐帧 NPZ 使用 1 级 DEFLATE，以更大的文件换取更少的 CPU 压缩时间。在上一轮 200 帧概念视频对照中，同一份结果 ZIP 从 0.93 MB 增至 2.27 MB。[NPZ 实现](../../../python/sglang/multimodal_gen/runtime/sam3/artifacts.py) · [导出和关联合并优化前后的 HTTP 对照](../../../resources/sam3/performance/opt-20261201-Uz3VIs/summary.json)

### 跳过检测头时记录的后续实验

当前基线已启用 BF16、模型预热和 TorchCodec 异步解码。下面三项可以分别与当前版本做同卡 A/B，实际收益待测。

| 目标 | 建议实验 | 验证指标 |
| --- | --- | --- |
| 提高概念视频 FPS | 使用现有组件级 `torch.compile` 路径对照默认 eager 路径。200 帧概念视频的传播阶段为 31.85 s，端到端为 33.38 s，适合先测视觉主干、检测器和 tracker 的编译效果。[编译入口](../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/sam3_video_inference.py) · [阶段计时](../../../resources/sam3/performance/original-vs-current-20261201/sglang-stages.json) | 首次编译时间、预热后 FPS、不同对象数触发的重编译次数、峰值显存 |
| 降低多对象图片延迟 | 在 GPU 上按质量分数选出每个对象的候选，仅传回最终布尔掩码及所需分数。随后对形状兼容的提示尝试批量解码。[候选回传](../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/sam1_task_predictor.py) | 1、4、16 个对象的请求延迟和回传字节数，核对候选选择、对象 ID 与掩码 |
| 降低长视频主存峰值 | 异步解码器当前按整段视频分配帧缓存。顺序传播使用有界预取窗口，反向或跨关键帧访问时允许重读。按 1008 × 1008 RGB、FP16 计算，1000 帧的该项缓存约占 5.68 GiB 主存。[帧缓存](../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/io_utils.py) | 峰值 RSS、首帧延迟、顺序与反向传播 FPS |

### 在项目 GPU 机器上复测

在仓库根目录运行以下命令。共享工作区的 `resources/sam3/` 保存权重、参考用例和测量脚本，依赖目录见 [Docker 环境说明](docker.md)。选择可用 GPU，并将 `SAM3_ORIGINAL_REPO` 指向含上述 `deploy` 封装的原始工作树。脚本依次运行两端并核对所有正式样本，完成后在新目录生成 `summary.json`。

```bash
source_dir=resources/sam3/performance/original-vs-current-20261201
result_dir=$(mktemp -d "$PWD/resources/sam3/performance/recheck-XXXXXX")
cp "$source_dir"/{run.sh,env.sh,benchmark.py,compare.py} "$result_dir/"
SAM3_BENCH_GPU=2 SAM3_ORIGINAL_REPO=/afs-mt/shanhai-ai/zhouhao6/sam3 bash "$result_dir/run.sh"
```

## 2026-11-30 · 初次迁移时的对照

2026-11-30，在同一张 NVIDIA L40S 上依次运行原始 SAM3 和迁移后的 SGLang SAM3。两端使用相同的 `sam3.pt`、媒体文件和提示，每次只运行一个任务。下文的耗时是完成一次任务的中位数，视频 FPS 用返回帧数除以该耗时。耗时变化按 `(SGLang / 原始 − 1) × 100%` 计算，负值表示迁移后的耗时更短。

### 端到端耗时

| 任务 | 原始 SAM3 | SGLang SAM3 | 耗时变化 | 视频 FPS（原始 → SGLang） |
| --- | ---: | ---: | ---: | ---: |
| 图片概念分割 | 219.7 ms | 208.8 ms | −4.9% | — |
| 图片实例分割 | 161.7 ms | 157.4 ms | −2.7% | — |
| 16 帧视频概念分割 | 4.67 s | 5.80 s | +24.2% | 3.42 → 2.76 |
| 16 帧视频实例跟踪 | 4.37 s | 5.98 s | +36.8% | 3.66 → 2.68 |
| 200 帧视频概念分割 | 32.29 s | 32.07 s | −0.7% | 6.19 → 6.24 |
| 200 帧视频实例跟踪 | 29.35 s | 29.26 s | −0.3% | 6.81 → 6.84 |

16 帧概念任务比原始端多用 1.13 秒，实例任务多用 1.61 秒。对每轮 SGLang 请求，从客户端总耗时中扣除服务日志记录的五个阶段，两种短任务剩余时间的中位数均约 0.62 秒。这个差额含阶段外的会话清理、服务调度和客户端等待等，未单独计量每一项。视频的逐帧导出和进度更新在传播阶段内完成。

在完整的 200 帧视频上，两端的三次观测范围重叠。概念分割原始为 32.17–33.23 秒，SGLang 为 32.01–33.54 秒。实例跟踪原始为 29.21–29.68 秒，SGLang 为 27.92–29.35 秒。此次数据不足以认定长视频有稳定加速。

### 进程内耗时

| 任务 | 原始 SAM3 | SGLang SAM3 | 耗时变化 |
| --- | ---: | ---: | ---: |
| 图片概念分割 | 135.8 ms | 135.8 ms | <0.01% |
| 图片实例分割 | 87.0 ms | 85.7 ms | −1.6% |
| 16 帧视频概念分割 | 4.65 s | 4.86 s | +4.6% |
| 16 帧视频实例跟踪 | 5.01 s | 4.85 s | −3.1% |

两种 16 帧任务的进程内耗时范围均与原始实现重叠。短视频在 HTTP 接口上观测到的 24%–37% 延迟增长，并未以相同幅度出现在进程内测量中。两组计时分别独立采样，不能直接相减来估计某一项开销。

### 输出对齐

六种端到端任务各取最后一次正式运行，按帧号和对象 ID 对齐两端 NPZ。共比较 434 帧次、650 个逐帧实例，含两种模式的完整 200 帧视频。所有帧号与对象 ID 一致，最小掩码 IoU 为 1.0，差异像素、最大框坐标偏差和最大分数差均为 0。

### 测试条件

- Docker 底图为 `vsr3:20261117`，Python 3.11.10、PyTorch 2.9.1+cu128、TorchCodec 0.9.1。GPU 推理使用 CUDA/BF16，视频由 TorchCodec 在 CPU 解码，两个运行时的 PyTorch CPU 线程数均为 8。
- 原始模型源码来自本机 SAM3 仓库，提交为 `ae8591cc61ee4582f8ba7b0ed07f78de376e2462`。基准调用该工作树的 `deploy` 封装。SGLang 使用本仓库的 `multimodal_gen.runtime.sam3`，两端在不同进程中运行。
- 图片使用 1800 × 1200 的 `truck.jpg`。概念分割使用文本 `truck` 和一个正框，实例分割使用一个框、一个正点和一个负点。视频使用 960 × 540、30 FPS 的 `bedroom.mp4`。概念分割使用文本 `person`，实例跟踪使用首帧的一个框。短片任务读取同一段 200 帧视频，返回前 16 帧。
- 四种模式均先预热。每种图片任务正式计时 10 次，每种 16 帧任务 5 次，各自另丢弃一次预跑。每种 200 帧任务在同一视频的短片任务之后正式计时 3 次。输入和产物都在同一共享文件系统上，测试未启用叠加预览、对象存储或回调。
- 端到端计时从 SGLang 客户端发送 HTTP 请求开始，包含本机 HTTP、scheduler、worker、媒体读取、推理和产物导出。视频任务每 20 ms 轮询一次，直到查询到成功。原始端计时覆盖整个 `deploy.tasks.run_case` 调用。图片两端均输出 NPZ 和 PNG。视频原始端写逐帧 NPZ 和 JSONL，SGLang 写包含逐帧 NPZ 的 ZIP。原始端还会写用例和摘要。这些文件操作和接口开销都会反映在端到端差值中。
- 进程内计时在两端都包含媒体读取、提示处理、预测转为 CPU 数组，视频还包含会话创建、传播和关闭。计时前后同步 CUDA，跳过 HTTP、scheduler 和产物写盘。这一层仍包含 CPU 处理时间。

逐次耗时、阶段计时、对齐结果和测量脚本保存在本次测试的资源目录。[汇总 JSON](../../../resources/sam3/performance/20261130T072635Z/summary.json) · [测量脚本及逐次记录](../../../resources/sam3/performance/20261130T072635Z/)
