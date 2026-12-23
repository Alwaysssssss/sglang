# FaceSwap 端到端流水线

本轮使用单机 8×L40S、PCIe PHB、MiniMax-H3 ref2av、静态 LoRA、BF16、稠密 FA2、1024×576 和 seed 42。每个样本保留 29 次模型前向和 29 次调度更新。模型、采样、音视频处理目标和输出格式保持一致。[逐项实测与文件哈希](PIPELINE_FLOW.json) · [原始多卡部署](PIPELINE.md) · [动态 VAE 基线](PIPELINE_NEXT.md) · [完整参数](cli_parameters.md) · [队列与多实例](../SERVICE.md)

## 实测结论

12 次完整请求中，每次 7 份文件均与同卡数、同算法的旧版结果逐字节相同。所有请求通过 A0 画质检查。此次最明确的收益出现在重复输入。四卡切回原头像和视频时，准备从 19.14 秒降至 1.27 秒，整片从 170.80 秒降至 148.32 秒，减少 13.2%。新输入下八卡 22 帧变慢 3.75 秒，90 和 362 帧的差距均小于 1 秒，因此新功能保持可选。

## 部署选择

在 `sglang/` 下运行。每次只启动一条命令。指定未占用的 GPU 和端口，为每个实例分配独立容器名、输出目录和 SQLite 队列。启动检查与停止命令见[部署手册](DEPLOY.md)。先在脚本名后加 `--print` 可以查看所有生效参数。

```bash
CLI=docs_always/add_new_mode/add_faceswap/cli
GPU=0,1 bash "$CLI/serve.sh" P2
GPU=0,1,2,3 bash "$CLI/serve.sh" P4
GPU=0,1,2,3,4,5,6,7 bash "$CLI/serve.sh" P8
```

P2 和 P4 分别使用 SP2、SP4 加 Ulysses 和 torch 通信，视频 VAE 默认使用全组。P8 使用 SP8 加 Ulysses 和 P2P，默认按画布和帧数选择 VAE 卡数，1024×576 下 22、90、362 帧分别为 2、4、8 卡。P8 的 P2P 要求所有卡双向互访，无法互访时可以指定 `P8 ulysses torch` 并重新测量。各组均使用 TP1 和 H3 语言层双缓冲。P 系列默认拒绝减少前向次数的请求。

- 新头像和新视频为主时，默认保留上一轮的部署选项。下表的全开组合只作同机试验，单次测量无法确定全局最优。
- 多个头像或视频交替出现时优先试 `CACHE_ENTRIES=4`。需要高吞吐时再加 `FACESWAP_PIPELINE=1`，让输入和交付与其他请求的模型推理重叠。默认运行时为 SGLang，`FACESWAP_RUNTIME=direct` 还可以重叠最终转码。两种运行时每个实例都只允许一条请求进入模型。
- 跨请求缓存默认只保留最近一项。多条缓存按类型各自淘汰，保存在进程内，包括头像相关特征和视频条件。按可信业务边界隔离实例，按内存预算设定容量。固定头像也可用 `WARM_HEAD=90`，它针对仓库内的指定示例，见启动脚本。

以下命令复现四卡服务试验。开关均可单独关闭，具体依赖见[参数表](cli_parameters.md)。

```bash
GPU=0,1,2,3 PORT=34176 SERVER_CONTAINER=fs-flow-p4 \
OUT_ROOT="$PWD/outputs/faceswap/fs-flow-p4" \
FACESWAP_PIPELINE=1 FACESWAP_RUNTIME=direct CACHE_ENTRIES=4 \
EARLY_GUIDE=1 PREFETCH_VL=1 VL_PREFETCH_LAYERS=8 \
SPLIT_VAE=1 VAE_WINDOWS=2 STREAM_MEDIA=1 bash "$CLI/serve.sh" P4
```

确认 `/health` 的 `status` 为 `ok` 后，用普通 HTTP 请求提交。以下三条任务需要新实例中未使用的任务 ID。提交工具可重复指定 `--worker`。输出含接单实例和任务 ID，后续在同一实例通过 `GET /v1/videos/<id>` 查询。

```bash
python3 benchmark/faceswap/route_jobs.py --worker http://127.0.0.1:34176 --wait 600 - <<'JSONL'
{"taskId":"flow_0","video_input_path":"case2_090f/input/input.mp4","head_image_path":"case2_090f/input/2.png","denoise_profile":"exact","preserveAudio":true,"outputFormat":"mp4","output_storage":"local","seed":42,"timeout":-1}
{"taskId":"flow_1","video_input_path":"case1_022f/input/input.mp4","head_image_path":"case1_022f/input/1.png","denoise_profile":"exact","preserveAudio":true,"outputFormat":"mp4","output_storage":"local","seed":42,"timeout":-1}
{"taskId":"flow_2","video_input_path":"case2_090f/input/input.mp4","head_image_path":"case2_090f/input/2.png","denoise_profile":"exact","preserveAudio":true,"outputFormat":"mp4","output_storage":"local","seed":42,"timeout":-1}
JSONL
```

## 单请求与连续请求

每行是一次已加载模型的请求，单位为秒。用 `total_excluding_load_s` 计时，包括输入准备、模型前后处理、保存和封装，排除模型加载、外部传输、准入等待、画质核验。HTTP 的模型与交付交接可能增加等待。准备阶段包含预取，解码包含流式保存的尾部等待。阶段时间有重叠，不能将各项直接相加。P4 使用 direct 服务，其他独立测试使用 batch，P4 的旧值为 batch 参考值。旧版 22 帧 P4 仅用于文件比较。

| 配置 | 帧数 | VAE 卡数 | 旧整片 | 本轮整片 | 本轮 DiT | 对同卡旧版 SHA-256 | 对 A0 亮度 SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| P2 新输入 | 90 | 2 | 262.30 | 263.70 | 230.01 | 7/7 | 0.991150 |
| P4 初次 A | 90 | 4 | 166.28 | 168.95 | 135.79 | 7/7 | 0.991129 |
| P4 切换到 B | 22 | 4 | — | 60.54 | 36.39 | 7/7 | 0.991339 |
| P4 回到 A | 90 | 4 | — | 146.32 | 135.09 | 7/7 | 0.991129 |
| P8 新输入 | 22 | 2 | 60.66 | 64.41 | 32.36 | 7/7 | 0.991321 |
| P8 新输入 | 90 | 4 | 119.32 | 118.36 | 88.69 | 7/7 | 0.991152 |
| P8 新输入 | 362 | 8 | 603.27 | 602.48 | 553.26 | 7/7 | 0.991209 |

四卡 A→B→A 连续请求先运行 90 帧，再换头像和视频运行 22 帧，最后回到第一对输入。三条请求从首次提交至最后一次观察到完成共 374.41 秒。两次 A 的模型与后处理耗时分别为 168.95 和 146.32 秒，相差 22.63 秒。第二次 A 命中描述、H3 条件、参考图和压缩引导视频 VAE 缓存，编码图块由 105 降至 0，解码仍为 75 个图块。初版输入视频和补边头像的文件准备只保留最近一项，第二次 A 仍有 3.40 秒准备耗时。两次 A 输出完全相同。三条请求使用本地输入和交付，没有测量远程对象存储。

扩展压缩媒体缓存后，四卡服务再跑 A→B→A。两次 A 的准备分别耗时 19.14 和 1.27 秒，整片分别为 170.80 和 148.32 秒。第二次 A 同时命中视频准备和头像准备，三次请求各有 7 个文件与同卡基准一致。本次复测和下述两个 P2 实例同时运行，三组使用互不重叠的 GPU，但共用主机资源。

另用四张卡部署两个 P2 实例，一个 direct，一个 SGLang。通过同一个路由器连续提交两条 90 帧任务，两条均为该实例首次处理的输入。direct 和 SGLang 的引擎耗时分别为 274.72 和 270.97 秒。从首次提交到两个请求都观察到完成共 275.84 秒。两份结果各有 7 个文件与独立 SP2 基准相同。该结果只验证两个实例能同时工作，未测稳态吞吐或 P95。

## 八处优化如何配合

1. **提前处理引导视频**。CPU 在主卡执行 Qwen3-VL-4B 描述时准备视频。已编码的 guide.mp4 通过校验就通知副卡运行 VAE。首卡仍负责 RGB 上传与拼接。只在静音条件已预计算、画布匹配且满足图回放条件时使用。长片只预取第一个分段。合流时再核对压缩内容、尺寸和帧数，无法复用时按正常流程处理。
2. **H3 视觉塔与描述并行**。在有显存的副卡上预先提取参考图特征。4B 使用原生成路径和种子。拿到完整提示词后仍运行原分词和位置编码，并核对像素、网格及占位 token 数量。条件不符则重新运行原视觉塔。
3. **H3 语言层预取**。优先在剩余显存大的副卡上放置语言模型前若干层，使用独立 CUDA 流。网络按原顺序逐层执行，未预取的部分继续使用双缓冲。显存预算会缩小实际层数，`VL_PREFETCH_LAYERS=0` 可以只运行视觉塔。主卡 4B 因重叠分配失败时，等待分支结束后用原种子串行重试一次。
4. **分开安排 VAE 编码和解码**。先为两个阶段预留显存，确定 DiT 的驻留预算，再按阶段保留需要的模块和 CUDA 图。去噪期间释放副卡副本。可设置 `VAE_GPUS=2 VAE_DECODE_GPUS=4`，在四卡组内用两卡编码、四卡解码。0 表示跟随编码宽度。
5. **跨相邻窗口均衡分配图块**。每次最多处理两个时间窗，按全片图块序号轮转设备。保留原空间拼接、时间重叠融合、裁剪和帧序。窗口数为 2 时会多占用一部分中间张量显存。
6. **解码和保存并行**。将不会再被后续窗口修改的帧按原方式转换为 uint8，通过独立流、锁页内存和有界队列传给同一个 PyAV 编码器。音频仍由原模型解码并封装。要求返回完整张量或布局不支持时回到整片路径。
7. **多条精确条件缓存**。按实际内容、几何、帧数、提示词、种子等相应依赖查找。不同模型实例互相隔离，缓存的是未加噪的条件，使用时复制。不会复用其他请求的去噪结果。多条缓存与单提示词的预计算表互斥。

   最终版的压缩输入视频、引导视频、头像与补边图也能跨请求复用。这些媒体字节合计最多保留 128 MiB，每类最多保存指定数量。视频还要匹配路径、文件版本、摘要、帧数、补帧方式和画布参数。长片分段文件、超预算视频以及下载后换了临时路径的输入会重新准备。模型条件另计内存。
8. **跨请求调度和多副本路由**。同一实例最多同时有一条取输入、一条占用模型、一条交付。输入名额满时返回 `code=2`。模型阶段始终串行，SQLite 在同一事务中裁决完成、取消与超时。独立副本间优先找空闲模型，再按头像地址和种子偏好选择，最终是否命中仍由服务器核验。取消无法撤回已上传的对象。

## 组件对照与复测

H3 条件编码对照使用 90 帧，包含引导 VAE，不含 4B 描述、去噪或结果保存。表中编码与预取时间分开列出，单位为秒。完整请求中预取有机会和 4B 重叠，独立对照的编码耗时不能直接当成整片节省量。前两行各一次，最后一行取两次的中位数。完整锁页配置需要额外主机锁页预算，详见[首轮测试](PIPELINE.md)。

| H3 语言层搬运 | 原编码 | 提前视觉塔 | 视觉塔加 8 层 | 该组合的预取 |
|---|---:|---:|---:|---:|
| 2 卡，双缓冲 | 12.05 | 10.70 | 10.10 | 1.56 |
| 4 卡，双缓冲 | 8.67 | 7.45 | 6.79 | 1.76 |
| 4 卡，完整锁页 | 6.97 | 4.64 | 4.51 | 0.77 |

条件张量逐位一致，Torch 的 CPU 和 CUDA 随机数状态未变。真实 90 帧测试中，双卡预取了 2 层，四卡预取了 6 层。两卡试跑的准备阶段从 14.17 秒增加到 24.36 秒，而条件编码并行墙钟从 9.03 秒降到 2.87 秒。总耗时没有受益。该轮加载和部分准备期间其他卡上也有组件测试，不能单独归因于某个开关。

双卡独立 VAE 试验使用真实视频 latent 和合成立体声音频。解码加编码在 90 帧由 3.92 降到 3.35 秒，22 帧由 0.85 增至 0.90 秒，两个样本的 MP4 哈希都相同。整片测试另外覆盖了真实模型音频。流式路径的 `save_media_s` 仅记录尾部等待，比较时看解码加保存总时间。

在四张卡上另测了两卡编码配四卡解码、四卡编码配两卡解码。两个方向都以 22 帧做两轮释放和恢复，编码、解码、恢复后输出和流式 MP4 均与对应基准逐位一致。

### 校验方法

逐个检查 `metrics.json` 中的 `profile=exact`、求值索引 0 至 28、前向次数和调度次数。分别计算描述、提示词、补边头像、输入视频、引导视频、24 fps 生成视频和最终视频的 SHA-256，与相同 SP、算法和传输方式的上次输出比较。相对独立原版 A0 另外用 `benchmark/faceswap/quality.py` 逐帧核验。跨并行宽度允许浮点差异，原版对比不满足逐像素严格一致。两卡试跑早于命中计数修正，报告中同一次请求的提前编码按未命中统计。

以下命令在 `sglang/` 执行。独立组件验证会占用指定卡。对照输入目录需包含示例原版输出。

```bash
export FACESWAP_IMAGE=faceswap-l40s:service FACESWAP_CPU_THREADS=8
data=$(realpath ../faceswap/datas/frame_lengths)
GPU=0,1,2,3 bash benchmark/faceswap/run.sh verify-vl-overlap \
  --parallel-sizes 2 4 --layers 0 8 --stage-conditioner --samples 1 \
  --input-dir "$data/case2_090f/output"
GPU=0,1,2,3 bash benchmark/faceswap/run.sh verify-vae \
  --parallel-sizes 2 --vae-decode-size 4 --split-vae --vae-windows 2 \
  --stream-media --handoffs 2 --samples 1 --input-dir "$data/case1_022f/output"

GPU=0,1,2,3,4,5,6,7 bash benchmark/faceswap/run.sh batch --check-quality \
  --case case2_090f --case case1_022f --case case2_362f \
  --dit-sp 8 --dit-sp-transport p2p --dit-sp-algorithm ulysses \
  --denoise-profile exact --exact-only --preload --pin-before-merge --adaln \
  --cache-guide --parallel-prepare --gpu-guide --overlap-encoders \
  --fused-vae-encoder --fused-vae-decoder --parallel-post --stage-conditioner \
  --vae-parallel-size auto --early-guide --prefetch-vl --split-vae \
  --vae-windows 2 --stream-media
```

运行 [服务手册中的测试命令](../SERVICE.md)，八卡长序列并行套件 67 项通过，单卡套件共 272 项，其中通过 271 项、跳过 1 项，原生接口套件 1 项通过。单卡跳过的多卡路径由八卡套件覆盖。各套件有重叠。
