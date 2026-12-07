# Wan2.1 14B student 迁移实施记录

> 2026-11-26 更新：按最新要求撤回公共通信/响应/进度模型特例，裁掉训练卸载，DiT 改用框架逐层卸载。本文原始方案和测试数字保留为历史证据，不代表当前实现已通过同样验收；现行调整和复验见 [组件复用验证](component_reuse.md)。

依据：[需求文档](requirements.md) 和 [环境文档](env.md)。本次迁移文档集中保存在本目录；模型实现与旧 Wan2.2 5B VSR 分开。

## 范围与实现

- 固定 student300 adapter、teacher merged 底座和 Wan2.1 辅助组件，不交付 PP、CFG 或其他 student。
- 新增 `Wan21VSRPipeline` / config / sampling params；Python facade 和 CLI 经 `DiffGenerator → scheduler → GPUWorker`，HTTP 使用同一 pipeline。
- pipeline 按准备、窗口条件、3 步 bridge Euler、流式 decode/write、封装五种 stage 编排。请求运行态仅在 worker 创建，持有独立 VAE cache、history、reader/writer；最终只返回文件路径。
- 原自定义 DiT/VAE/STA/LoRA/条件数学移入 `runtime/wan21_vsr`。原文件 SHA256 在 `source_manifest.json`，完整参考快照在 `output_results/vsr_wan21_14b/snapshot`。文件路径、媒体取消检查及框架适配是独立改动。
- 单任务实例；未支持的采样、参考图、并行、通用卸载、缓存、二次超分明确拒绝。源卸载控制器单独管理模型。
- 不改既有输出，成功 close/remux 后原子提交；取消/异常回收临时文件、流状态和接单锁。

## 数值门禁（在候选结果产生前冻结）

同模式、同尺寸、同模型、同 seed、同核心依赖和同 GPU 使用零误差门禁：所有已采集张量的 shape/dtype/finite/hash 相等；编码前 RGB 每帧 MAE/MSE/max error 均为 0（PSNR=∞）；最终 MP4 解码逐帧相等，媒体结构和音轨属性相等。不比较编码容器文件的整体哈希，因为 mux 元数据可能不同。

若不相等，先定位第一处分叉，补充浮点 dump；不在看到候选结果后放宽门限。R0 和 R1 分开比较；OOM 记录失败阶段，不能写成通过。小尺寸诊断不替代完整 121 帧的 2K 验收。

资源检查在完整候选运行前补充冻结（2026-11-25 16:08 UTC）：单进程 CPU RSS 峰值 ≤128 GiB，block+VAE pinned buffer ≤96 GiB；窗口结束后 LQ latent 和 CLIP frame 各保留 ≤2，编码器一个持续流，R0 decoder 一个流、R1 decoder 六个 tile 流，cache 大小不能随窗口累计。GPU 必须实际完成且不 OOM，不以总显存估计代替成功。该边界基于源 R0/R1 约 25.9/34.0 GiB VAE cache、约 30.1 GB block pinned buffer 和 R0 约 74 GiB RSS；性能门限不预设加速比。

## 运行环境

独立容器 `vsr-wan21-14b-dev`，来自 `vsr3:20261117`，镜像 ID `sha256:047b6a97705d5240dd10f040df4b1a1c5b45a7efed218bfb000419ce5db1e61c`。使用宿主 GPU7，容器内为 cuda:0；与已有服务共卡，不停止该服务。

挂载：源仓库 `/workspace/vsr-source` 只读；目标 `/workspace/sglang` 可写；辅助组件 `/models/wan21`、teacher `/models/teacher`、student `/models/student` 只读；结果 `/output` 对应目标仓库的 `output_results/vsr_wan21_14b`。

端口仅映射宿主 `127.0.0.1:5411 → 30000`。torch 2.11.0+cu128、diffusers 0.36.0、transformers 4.57.3 保持源版本；框架额外依赖安装日志和最终 freeze 单独保存。不要用仓库通用 diffusion extra 改写这三个版本。

SGLang CUDA 平台默认关闭 cuDNN SDPA。本 pipeline 在加载和执行作用域恢复源默认启用状态，退出后恢复原值；否则可能在文本/CLIP/DiT attention 产生后端差异。

单卡通信使用 Gloo：实测默认 NCCL 初始化占用额外 5,024,776,192 bytes GPU 内存，销毁通信组后释放；Gloo 初始化前后 GPU 内存不变。GPUWorker 仅对 `Wan21VSRPipelineConfig` 且 `num_gpus=1` 选择 Gloo，其他 pipeline 保持原默认 backend。该模型不调用设备 collective，仍通过原生 scheduler/worker 执行。最初 NCCL 运行产物单独保留，不与修复后的验收混合。

共享主机的主存大量被占用/pinned 时，NumPy 大页分配发生严重延迟。相同 `(40,496,864,3)` uint8 数组实测默认分配 36.898 s，`NUMPY_MADVISE_HUGEPAGE=0` 为 0.032 s；这是 CPU 分配策略，不改变像素或浮点计算。后续参考和候选均显式设置此变量，环境示例和 Dockerfile 同步记录；旧运行保留，不能把含此类停顿的时间当稳态性能。

## 验证安排

1. 源 R1 全 121 帧和原模型，采集中间指纹与 RGB，源 R0 单独运行并保存成功或 OOM。
2. 结构、数学、请求校验、目录冲突、取消与 pipeline 清理单元测试；旧 VSR/VideoEdit/Wan 相关回归。
3. 原生小尺寸诊断、边界长度、A→B→A、失败后再请求；源与候选相同模式逐阶段比较。
4. 原生 R0/R1 完整请求；HTTP 本地输入、相同字节 URL、状态/进度/下载/忙碌/取消/超时/失败恢复。
5. 在结果报告列出每项通过、失败、未测，单独记录外部存储/回调与本地 mock。

当前状态和实测数据以后续结果报告为准；本文不代表验收已经通过。
