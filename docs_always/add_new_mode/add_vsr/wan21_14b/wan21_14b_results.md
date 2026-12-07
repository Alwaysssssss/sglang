# Wan2.1 14B 迁移验证报告

> 2026-11-26 更新：按最新要求撤回公共通信/响应/进度模型特例，裁掉训练卸载，DiT 改用框架逐层卸载。本文原始方案和测试数字保留为历史证据，不代表当前实现已通过同样验收；现行调整和复验见 [组件复用验证](component_reuse.md)。

验证日期：2026-11-25 UTC。**迁移实现及本轮验证已完成。R1 的逐阶段、完整媒体、重复请求和 HTTP 对照精确一致；R0 按相同请求顺序与源精确相同，但源与候选均存在首次完整请求和后续重复结果不同的问题。因此 R0 重复稳定性门禁未通过，不能判定 P0 全项验收通过。** 未放宽零误差门限。

完整机器可读结论见 [acceptance.json](../../../../output_results/vsr_wan21_14b/acceptance.json)。可直接查看 [R0 离线成品](../../../../output_results/vsr_wan21_14b/native-final-r0/full.mp4)、[R1 离线成品](../../../../output_results/vsr_wan21_14b/native-final-r1/videos/wechat_20260806_140526.mp4)。

## 已交付实现

原生 `Wan21VSRPipeline` 通过 `DiffGenerator → scheduler → GPUWorker → executor/stages` 执行。Python、单文件/目录 CLI 和 `/v1/videos/restorations` 使用同一 pipeline；运行时不导入源仓库，不逐请求启动源推理脚本。源自定义 DiT、VAE、STA、LoRA、bridge Euler 数学保留在 SGLang 包中。

入口、固定配方、拒绝的通用参数和部署命令见 [使用说明](wan21_14b_usage.md)，迁移边界和预先冻结的门禁见 [实施记录](wan21_14b_implementation.md)。PP、其他 student/EMA、CFG、FP8、通用 cache/量化/并行不在此次支持范围。

## 冻结输入与环境

- 目标初始 HEAD：`611b9b42772331bc44710c282791720b77b1541e`；本次修改保留在工作区。
- 源仓库 Git 元数据不能用于版本证明，因此保存了 [源码快照](../../../../output_results/vsr_wan21_14b/snapshot) 和 [源文件清单](../../../python/sglang/multimodal_gen/runtime/wan21_vsr/source_manifest.json)。
- 指定 live student adapter SHA256：`0bd3670dbda776f2a389fa80c811930e71b9efcb9d27254976b795fd3435d96f`；recipe SHA256：`df1fd433cb65dfac76e7e066577abf7161f3e004ca5d0d974ee6a67c7af140b3`。teacher merged、辅助组件和权重分片见 [权重哈希清单](../../../../output_results/vsr_wan21_14b/weights_manifest.json)。清单也存有未使用的 EMA/训练状态文件；实际推理只加载指定 `lora`。
- 输入为唯一指定视频，SHA256：`657e32ec4f589b87a4275e491e7884699ecff038351de8f79b69b43496f95491`。完整验收保留 121 帧和音轨。
- torch `2.11.0+cu128`、diffusers `0.36.0`、transformers `4.57.3`；L40S。R0 主验收使用宿主 GPU0，R1 参考和 HTTP 使用 GPU1；R1 离线 CLI 使用 GPU0，另标为跨 GPU 对照。最初 GPU7 共卡运行单独保留。
- 后续参考/候选统一 `NUMPY_MADVISE_HUGEPAGE=0`。新 pipeline 单 GPU 使用 Gloo；其余 pipeline 保持原通信 backend。SGLang 的 cuDNN SDPA 开关在新 pipeline 作用域内与参考一致。
- STA 保留源 FlexAttention 路径，当前 L40S（sm89）按源码分派到 Triton；source block mask/FlexAttention 自带的编译保留。没有启用额外的整模型/DiT block compile、FP8 或通用缓存。cuDNN `91900`，benchmark/deterministic 均为 false，matmul precision 为 highest；实际开关见 [backend 记录](../../../../output_results/vsr_wan21_14b/native-final-r1/trace/wechat_20260806_140526/backend.json)。
- [基础依赖清单](../../../../output_results/vsr_wan21_14b/reference-pip-freeze.txt)、[开发依赖清单](../../../../output_results/vsr_wan21_14b/candidate-pip-freeze.txt)、[GPU 记录](../../../../output_results/vsr_wan21_14b/gpus-final-check.csv)。

## 数值与媒体检查

零误差门禁未放宽：采集张量 shape/dtype/finite/hash 相同，逐帧编码前 RGB MAE/MSE/max=0，最终 MP4 解码帧相同，媒体结构与音频包相同。R0、R1 各用自己的参考。

| 检查 | 当前结果 | 证据 |
| --- | --- | --- |
| R1 参考全片重复 | 通过，286 采样点和 121 帧 RGB 全部精确相同 | [重复对照](../../../../output_results/vsr_wan21_14b/reference-r1-stable/repeat-comparison.json) |
| R1 原生 CLI 全片 | 通过，286 采样点、121 帧 RGB、MP4 解码帧、220 个 AAC 包相同；此项参考/候选分别在 GPU1/GPU0 | [张量/RGB](../../../../output_results/vsr_wan21_14b/native-final-r1/trace-comparison.json)、[媒体](../../../../output_results/vsr_wan21_14b/native-final-r1/media-comparison.json) |
| 原生 R0：1/2/10/32/33/34/61/62/121 帧小尺寸诊断 | 全部与参考精确相同；生成尺寸 320×576，参考 R1 在此尺寸也走未分块分支，不替代 2K 验收 | [13 组对照汇总](../../../../output_results/vsr_wan21_14b/native-diagnostics/reference-comparisons.json) |
| 原生 R0 小尺寸 A→B→A、坏输入后 A | 原生自身重复及参考对照精确相同 | [A 重复](../../../../output_results/vsr_wan21_14b/native-diagnostics/state-repeat-comparison.json)、[失败恢复](../../../../output_results/vsr_wan21_14b/native-diagnostics/failure-recovery-comparison.json) |
| 原生 R1：相同 9 种帧数及状态隔离诊断 | 13 组张量/RGB/媒体对照全部精确相同；A→B→A、坏输入后恢复均通过。明确启动 decode 模式，小尺寸未触发多 tile | [R1 诊断汇总](../../../../output_results/vsr_wan21_14b/native-r1-diagnostics/reference-comparisons.json)、[A 重复](../../../../output_results/vsr_wan21_14b/native-r1-diagnostics/state_a_repeat-state-comparison.json)、[失败恢复](../../../../output_results/vsr_wan21_14b/native-r1-diagnostics/after_failure-state-comparison.json) |
| R0 原生完整运行 | 同环境参考对照通过：286 采样点、121 帧 RGB、MP4 解码帧及音频包完全相同 | [同环境张量/RGB](../../../../output_results/vsr_wan21_14b/alignment/native_r0-trace.json)、[媒体](../../../../output_results/vsr_wan21_14b/alignment/native_r0-media.json) |
| R0 同进程源参考全片重复 | 未通过；从第二次编码 latent 1 起变化，121 帧平均 MAE 0.37939902535333525、最大通道误差 75、最差 PSNR 46.652913533546226 dB | [参考重复对照](../../../../output_results/vsr_wan21_14b/alignment/reference_r0_repeat-trace.json) |
| R1 HTTP 本地与同字节 URL 全片 | 两次请求与源、彼此之间均精确相同：286 采样点、121 帧 RGB、最终媒体 | [最终 HTTP 数值汇总](../../../../output_results/vsr_wan21_14b/alignment/r1-recheck-summary.json) |
| R0 HTTP 本地全片 | 与源首次完整请求及原生离线请求精确相同 | [张量/RGB](../../../../output_results/vsr_wan21_14b/alignment/http_r0_local-trace.json)、[媒体](../../../../output_results/vsr_wan21_14b/alignment/http_r0_local-media.json) |
| R0 HTTP 第二次全片（相同字节 URL） | 与源第二次完整请求精确相同；与首次请求不相同，重复稳定性未通过 | [按请求顺序对照](../../../../output_results/vsr_wan21_14b/alignment/http_r0_same_sequence-trace.json)、[媒体](../../../../output_results/vsr_wan21_14b/alignment/http_r0_same_sequence-media.json) |
| R0/R1 真实 CUDA OOM 后小尺寸恢复 | 均完成下一请求；70 采样点、33 帧 RGB 及媒体均与故障前恢复样例精确相同 | [R0](../../../../output_results/vsr_wan21_14b/alignment/http_r0_after_oom-trace.json)、[R1](../../../../output_results/vsr_wan21_14b/alignment/http_r1_after_oom-trace.json) |

R0/R1 正式输出都是宽 2508×高 1440、24 FPS、121 帧、5 窗、15 次 DiT forward；生成尺寸 1440×2560，右侧 padding 52。视频时长 5.041667 秒，AAC 时长 5.085011 秒，与源封装一致。

最初 R0 参考与原生候选的 D0–D4 采集输出相同，差异集中于首窗 VAE decode/color_fix 及 **0-based 帧索引 1–10**。编码前全片平均 MAE `0.00008687153664136409`，最大通道误差 `1`，最差帧 PSNR `74.38161347283055 dB`、RGB SSIM `0.9999826217299767`。其余 111 帧编码前完全相同；有损编码后的最终视频仍按独立门禁检查，不能据微小 RGB 差异宣称文件对齐。

SSIM 在 0..255 RGB 上逐通道计算：11×11 Gaussian，sigma=1.5，population variance，裁掉 5 像素边缘后取均值，再平均三个通道。PSNR/SSIM 衡量迁移一致性，不是相对高清 GT 的超分质量。

## 资源与故障定位

| 原生完整运行（开启对齐采样） | R0 | R1 |
| --- | ---: | ---: |
| GPU peak allocated | 45,320,100,864 bytes | 38,276,110,848 bytes |
| CPU RSS 峰值 | 82,768,968 KiB | 95,791,684 KiB |
| 持续 VAE cache | 27,784,396,800 bytes | 36,500,889,600 bytes |
| block pinned buffer | 32,310,353,920 bytes | 32,310,353,920 bytes |
| decoder stream/tile 数 | 1 | 6 |
| 每窗结束保留 latent / CLIP 帧 | 2 / 2 | 2 / 2 |

以上完整运行没有 OOM；CPU RSS ≤128 GiB、block+cache pinned ≤96 GiB，缓存没有随五个窗口累加。首次写出、每窗/每步耗时及 host allocator 统计见 [R0 sidecar](../../../../output_results/vsr_wan21_14b/native-final-r0/full.json)、[R1 sidecar](../../../../output_results/vsr_wan21_14b/native-final-r1/videos/wechat_20260806_140526.json)。这些时间开启了 tap，不作为稳态性能比较。

已定位并修复/规避的环境因素：

1. 单卡 NCCL 初始化实测额外占用 `5,024,776,192` bytes GPU 内存；新模型专用 Gloo 初始化无该开销。最初原生 R1 的编码 OOM 记录保留在 `native-r1-cli`，不计成功。
2. 共享主机内存压力下，NumPy 大页分配 50 MiB 数组耗时 36.898 秒，禁用大页建议后为 0.032 秒；参考与候选都使用相同设置。
3. 独立源 VAE 在同一固定 latent 上重放，无额外显存占用时两次完全相同；额外占用 4 GiB 时，两次解码不同。前五帧浮点 MAE `5.81438265464924e-05`、最大误差 `0.0078125`，见 [重放记录](../../../../output_results/vsr_wan21_14b/vae-diagnostic/decode-repeat-difference.json)。这证明源解码对运行时资源状态敏感，不能把它当成迁移误差豁免；正式门禁仍为零。
4. 原始 R1 在 GPU7 共卡与 GPU1 环境的源自身跨环境差异单独记录在 [参考环境对照](../../../../output_results/vsr_wan21_14b/reference-r1-gpu-variation.json)，不能作为候选的同模式基准。

## 接口、回归和镜像

- 最新新模型单元测试 **31 passed**；从 Dockerfile 构建的独立镜像中同样 **31 passed**，见 [工作区测试](../../../../output_results/vsr_wan21_14b/unit-final.log)、[镜像测试](../../../../output_results/vsr_wan21_14b/image-unit.log)。
- 相关联合回归首次 `74 passed, 1 failed`；失败来自 CPU-only 下既有 GLM registry 的 CUDA 属性访问，给该既有测试提供 GPU 后单项通过。保留 [原记录](../../../../output_results/vsr_wan21_14b/regression.log) 和 [复验](../../../../output_results/vsr_wan21_14b/regression-gpu.log)，不把环境失败隐藏成首次全绿。
- 响应结构修正后的旧 VSR 参数、VideoEdit 接口和通用 server args 回归：**63 passed、39 subtests passed、1 deselected**，见 [最终入口回归](../../../../output_results/vsr_wan21_14b/regression-final.log)。单独排除的既有 Qwen resolution 用例等待远程 `model_index.json` 连接超过 239 秒后被中断；它不涉及本模型。该补充回归最初误用了单卡容器内不存在的 GPU2，记录在 `regression-final-invalid-device.log`；随后改用容器内 GPU0 和离线模式。最终回归不是其他模型的完整 GPU 生成验收。
- HTTP 使用真实 scheduler/worker；R0、R1 各 **22/22** 检查通过，覆盖本地/URL 完整请求、下载文件哈希、完整响应字段、忙碌/重复 ID、坏输入/下载失败、取消/下载超时/推理超时、失败后恢复、回调成功/失败隔离、S3 mock 上传成功/失败、真实 CUDA OOM 及下一请求恢复。详见 [R0 HTTP](../../../../output_results/vsr_wan21_14b/http-final-r0/checks/results.json)、[R1 HTTP](../../../../output_results/vsr_wan21_14b/http-r1-lifecycle-recheck/checks/results.json)。接口测试通过不代替上表的数值门禁。
- 本地 fixture 验证 URL、回调和 S3 协议，未连接真实外部云服务。OOM 实验在验收 GPU 上由辅助进程占用 16 GiB，原生请求实际返回 CUDA OOM，随后释放该占用并完成 33 帧 320×576 恢复请求；正常完整请求均未 OOM。
- 首轮 HTTP 完整响应检查发现 `restoration` / `input_sha256` 放错了响应类，导致普通视频查询过滤掉这两个字段。已移到 `VideoResponse`，增加实际 GET 响应序列化断言，并重启服务完整复验；旧运行仅作为修复前证据，不计接口通过。
- 首轮 R1 回调失败断言查错接口：普通视频响应不暴露回调状态，应查 `/progress`。保存原失败记录；正确接口确认视频 `completed`、回调 `failed`、尝试次数 `3`。最终 22 项检查已使用正确接口重新运行。
- 加载前负向检查 **5/5**：缺失 recipe、错误 teacher 路径、旧 48 通道、错误 bridge 网格及未支持的 both tiling 均明确拒绝，见 [配置检查](../../../../output_results/vsr_wan21_14b/negative-config-check.json)。未实际加载错误的大权重。
- 目录 CLI 已完成正式 R1 全片，重复执行对已有成品返回 `skipped` 且不加载模型，见 [目录跳过记录](../../../../output_results/vsr_wan21_14b/cli-directory-skip.log)；相对目录映射与同 stem 冲突由单元测试覆盖。
- 本地镜像 `sglang-vsr-wan21-14b:20261125` 已由 [Dockerfile](Dockerfile.wan21_14b) 构建；[最终构建日志](../../../../output_results/vsr_wan21_14b/image-build-final.log)、[镜像 ID](../../../../output_results/vsr_wan21_14b/image-id.txt)。镜像内 39 个改动文件与工作区哈希一致，见 [代码检查](../../../../output_results/vsr_wan21_14b/image-code-check.json)。模型和输入通过只读挂载提供，未发布到外部 registry。
- 最终工作区核对：39 个代码文件哈希与镜像清单一致、AST 解析通过、11 个源文件均未修改、`git diff --check` 通过，见 [工作区检查](../../../../output_results/vsr_wan21_14b/final-workspace-check.json)。改动保留在工作区，未提交或推送。
- 本次创建的五个测试容器均已停止，镜像、视频和验证记录保留；既有服务没有停止，见 [清理记录](../../../../output_results/vsr_wan21_14b/cleanup.json)。

## 关闭采样后的性能

每模式独立 worker，先一次完整 121 帧预热，再在同一 worker 连续执行三次完整请求；关闭对齐 tap，不含模型启动时间。请求时间包含推理、文件提交及请求清理。源参考开启采样的时间不用于计算加速比。

| 指标 | R0 | R1 |
| --- | ---: | ---: |
| worker 启动（含模型加载及文本预计算） | 134.33 s | 163.43 s |
| 完整预热 | 865.02 s | 761.91 s |
| 三次请求 | 839.84 / 842.39 / 840.41 s | 729.72 / 730.02 / 729.52 s |
| 平均 ± 样本标准差 | 840.88 ± 1.34 s | 729.75 ± 0.25 s |
| 输出帧/秒；窗口/秒 | 0.1439；0.005946 | 0.1658；0.006852 |
| 首次写出（三次范围） | 177.06–181.44 s | 149.75–150.15 s |
| 三次 GPU peak allocated | 40.72 GiB | 35.65 GiB |
| CPU RSS 峰值（三次最大） | 74.24 GiB | 85.83 GiB |
| block+cache pinned buffer | 55.97 GiB | 64.09 GiB |
| 新增编译缓存文件 | 三次均为 0 | 三次均为 0 |

R1 三次成品与参考及彼此之间均精确相同。R0 三次计时成品彼此精确相同，也与源第二次请求精确相同；均与首次参考不同，延续前述首次完整请求/后续重复稳定性限制。两模式预热成品分别与首次参考精确相同。所有 14 份原生完整运行 sidecar 均通过结构与资源门禁，涵盖离线、HTTP、本次预热及计时。见 [R0 计时](../../../../output_results/vsr_wan21_14b/native-benchmark-r0/benchmark.json)、[R1 计时](../../../../output_results/vsr_wan21_14b/native-benchmark-r1/benchmark.json)、[计时媒体对照](../../../../output_results/vsr_wan21_14b/alignment/benchmark-summary.json)、[资源汇总](../../../../output_results/vsr_wan21_14b/resource-summary.json)。

计时和离散程度只描述本机共享负载条件，不是加速承诺。`new_cache_files=0` 是私有 Inductor/Triton 缓存目录的文件观测，没有额外逐 kernel 编译计数。阶段日志和 sidecar 提供 condition、每步 DiT、decode/write、finalize 时间；condition 内的 VAE encode 与 CLIP、decode 内的校色与编码没有分别计时。主机/GPU 负载记录见 [监控记录](../../../../output_results/vsr_wan21_14b/benchmark-host-monitor.jsonl)。

其他媒体格式、更多真实长视频、真实外部存储及 PP 没有纳入本次已验证范围。

## R0 参考重复差异的隔离实验

只加载原始 VAE，使用固定 latent 和原视频前 33 帧，按“编码→整帧解码→重新编码”运行：无额外 GPU 占用时两轮编码相同；保留 2 GiB GPU tensor 时，第二轮 latent 1–8 的 SHA256 改变，且逐个等于真实 R0 参考第二次请求的对应 latent。此实验没有 SGLang、LoRA/DiT 或请求状态对象。

同一实验禁用 cuDNN v8 执行计划缓存（`TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT=-1`）后，两轮 9 个 encoder latent 全部一致。证据在 `vae-diagnostic/encode_decode_default_pad2_clean/results.json` 和 `encode_decode_no_cache_pad2_clean/results.json`。PyTorch 2.11 的 [cuDNN convolution 实现](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cudnn/Conv_v8.cpp) 保存并更新执行计划缓存；[官方环境变量说明](https://docs.pytorch.org/docs/main/cuda_environment_variables.html) 规定负值禁用该缓存。该对照解码明显变慢，尚未作为正式配方变更，不以此诊断实验代替完整视频验收。
