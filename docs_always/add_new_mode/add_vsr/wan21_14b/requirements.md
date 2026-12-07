# Wan2.1-I2V-14B 自回归视频超分迁移需求

> 2026-11-26 更新：按最新要求撤回公共通信/响应/进度模型特例，裁掉训练卸载，DiT 改用框架逐层卸载。本文原始方案和测试数字保留为历史证据，不代表当前实现已通过同样验收；现行调整和复验见 [组件复用验证](component_reuse.md)。

日期：2026-11-25。状态：首阶段 Python/CLI、HTTP、指定 student 对齐及 R0/R1 独立验收范围已确认，PP 后置；**不代表迁移已实现或验收通过**。镜像、容器、路径、视频哈希及可执行的源命令见 [环境文档](env.md)。

本次交付仅为需求文档。范围确认记录见 §15 的 D01/D02；目标类名、接口扩展方式和里程碑拆分仍为实施建议。不将历史项目的用户确认、测试结果或性能数字视为本项目的已确认结论。后续方案、测试脚本说明和报告统一写入本目录。

## 1. 目标、依据和基线

### 1.1 目标

把 `/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3` 的 Wan2.1-I2V-14B 超分推理接入 `/home/zhouhao6/vsr/sglang`，让 CLI、Python API 和 HTTP 服务最终执行同一条 SGLang pipeline。先保证当前算法和输出行为可复现，再替换模型底层实现、叠加加速。

**本次模型和输入已由用户指定依据，不再作为开放选型**：纯 DMD student `ckpts/dmd_v4_euler_step300/lora`，加载指定 teacher merged 底座和基础 Wan 组件，对 `test-data-v1` 做完整视频2K超分。teacher 在此是加载依赖，不是另一个必须独立推理的主验收模型；不切换 GAN、EMA 或专门4K checkpoint。

**已确认首阶段完成指定 student 的 Python/CLI、HTTP 服务与结果对齐，PP 后置。** 主链路包含目录输入、连续因果 VAE、历史 latent、3步 bridge Euler、STA 配方、2K桶、媒体输出及所需卸载/解码配置。HTTP 与 Python/CLI 使用同一条原生 pipeline，算法对齐和服务生命周期均需验收。teacher 独立模式、其他采样变体、FP8 等仍为后续候选；不将所有源参数自动列为首阶段必做。训练、蒸馏和训练数据退化不在迁移范围。

### 1.2 来源优先级

模型/输入/启动配置按“本次用户要求 → 源 `docs_always/docker.md`”固定；数学和默认参数以该命令实际调用的代码及匹配的 checkpoint recipe 为准。其余 `docs_always` 用于解释流程，旧项目用于参考框架和验证方法。遇到差异要记录并核对，不能拿其他文档的推荐模型覆盖用户指定组合。

| 来源 | 作用 |
| --- | --- |
| 源 `docs_always/docker.md` | 本次模型、输入、参考容器、常规2K（R0）与分块解码（R1）命令，以及已知 OOM / 未验证状态 |
| 源 `docs_always/wan21_sr_ar_inference_flow.md`、`model.md`、`dit_in_out.md`、`preprocess_postprocesss.md`、`question.md` | 完整调用链、模型边界、张量/采样和媒体处理解释 |
| 源仓库 `scripts_wan21/infer_sr_ar.py` | 主算法基线：参数解析、模型加载、`Engine.run`、输出和批处理 |
| `scripts_wan21/infer_sr_ar_copy.py`、`launch_pp4_dp2*.sh` | 后续 PP 扩展参考；不在本次 docker.md 命令的调用链内 |
| `wan21/sr_cond.py` | 条件拼接、窗口计划、bridge 数学、文本与 CLIP 预处理 |
| `wan21/stream_vae.py`、`autoencoder_kl_wan.py` | 连续因果 VAE、归一化、独立缓存、可选空间 tiling |
| `wan21/transformer_wan.py`、`sparse_attn.py`、`flash_ops.py` | 每 latent 帧 timestep、稀疏注意力、实际 kernel 路径 |
| `wan21/lora.py`、`block_offload.py`、`pipeline_parallel.py`、`speedup.py` | 权重合并、卸载、多卡、FP8 与编译 |
| `wan21/video_io_ffmpeg.py` | 顺序读取、颜色元数据、编码、音轨和封装 |
| SGLang `docs_always/add_new_mode/add_videoedit_diffusers/`、`add_vsr/` | pipeline、stage、服务、逐阶段对齐与性能验证经验 |
| SGLang `docs_always/multimodal_gen/` 及对应源码 | 注册、配置、请求、scheduler、worker、executor、模型执行路径 |

`scripts_offline/`、`archive/` 和旧 VSR 的 `run_inference_stream.py` 不作为本次算法基线。源仓库 `docs/streaming_inference.md` 指向旧离线实现，只能参考流式设计思路。

### 1.3 已核实的版本和配方

SGLang 调研时 HEAD 为 `611b9b42772331bc44710c282791720b77b1541e`，写文档前工作区无修改。源仓库的 Git 状态检查出现 `bad object HEAD`，不能用该仓库 HEAD 证明文件内容；M0 须保存实际源码快照及哈希。本次核对的关键文件 SHA256 为：

| 文件（相对源仓库） | SHA256 |
| --- | --- |
| `scripts_wan21/infer_sr_ar.py` | `664333ba1756dea611de1eb1434e9818268ae2d44183d167676b7811ae1f99d5` |
| `scripts_wan21/infer_sr_ar_copy.py` | `fc74939464040b9650a0fa0f0713c1e82631d8969f0784044edb020478653318` |
| `wan21/sr_cond.py` | `68b6648cbf665e600f027781c0cbb6adec3bd22d17c65f222d8a8afc414d9f3e` |
| `wan21/stream_vae.py` | `327b9b5ac5e4e7277bced0fed21366908771626432116fc0dccad0804c99f5d9` |
| `wan21/transformer_wan.py` | `a695634cd7cbe131d5e52981ffb7aeba92b38e92c77b37a959920c0036865af2` |

主入口和 `_copy` 的本次数值推理循环相同；差异是 `_copy` 增加 `--pp_home_gpu` 并调整 PP engine 所在设备及线程数量。唯一算法入口固定为主入口；如后续纳入独立 home GPU，再单独对齐 `_copy` 部署语义，不把它并入当前验收。

已读取的 checkpoint 元数据如下；**仅核对了配置文件，未加载大权重验证**：

| 角色 | 源仓库相对路径 | 有效配方 |
| --- | --- | --- |
| Teacher 合并导出 / student base | `outputs_wan21/teachers/sr_ar_mix_r128_sta_s06_degE__step_2600__lora/` | 36 输入 / 16 输出通道、40 层、40 heads、head_dim 128、patch `[1,2,2]` |
| Student adapter | `ckpts/dmd_v4_euler_step300/lora` | live LoRA，r128；`b=[1,0.5,0.25,0]`，3 步 Euler；噪声级别为 `[0.6,0.3,0.15,0]` |
| 基础组件 | `/afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers` | VAE、UMT5、CLIP、tokenizer、processor；本次不加载其中原始 DiT |

两份已读取的 `train_args.json` 都使用 `clip_len=33`、`prefix_in_x=true`、`prefix_timestep_zero=true`、512 文本 token、STA、`sparse_global_every=5`、`sparse_dense_every=0`。student 配方明确记录 `distill_sampler=euler`。不得根据“DMD”名称自行切换到 renoise，也不得自动选择 `lora_ema`。

### 1.4 指定输入和配置冻结

当前 `test-data-v1` 仅有 `wechat_20260806_140526.mp4`：宽864×高496、121帧、24/1 FPS、H.264/yuv420p，带1条 AAC 音轨。输入 SHA256 为 `657e32ec4f589b87a4275e491e7884699ecff038351de8f79b69b43496f95491`。视频时长5.041667秒，容器/音频时长5.085011秒；其属性来自 ffprobe，完整像素解码与输出尚未验证。

| 配置 | 共同主链路 | 特有设置 | 当前状态 |
| --- | --- | --- | --- |
| R0 常规2K | 指定 student、完整原视频、默认2K桶、3步 Euler、STA、bf16、seed42、无参考图、CFG=1、DiT block offload | `vae_stream_tiling=none`，cache auto 在 L40S 上为 cpu | 源文档记录 VAE decode OOM；没有本次成功基线 |
| R1 2K分块解码 | 同 R0，LQ 编码与 DiT 均不切空间块 | 显式 cache cpu、`vae_stream_tiling=decode`、tile960、overlap128 | 源文档明确尚未验证成功；需另建基线 |

**已确认 R0 常规解码与 R1 分块解码分别建立参考、分别验收**，不能混作同一数值参考。保留现有 R0 OOM 和 R1 未验证状态；两条模式可独立推进，一条成功不代表另一条通过。不得通过降低尺寸、只跑33帧、删掉音轨或更换模型宣称正式配置通过。部署命令和输出位置见 [env.md §5](env.md#5-使用现有参考容器)。

两种配置都不手动覆盖 prompt、σ₀、前缀、注意力、网格和采样器。源配方自动命中 student 上级 `train_args.json`；迁移时允许显式传同一内容的 recipe 并核对哈希。训练字段 `sr_scale=4`、`val_steps=20`、FP8/compile 不等于推理的输出倍率、步数或优化开关。

## 2. 现有实现差异和复用边界

| 项目 | 当前 Wan2.1 14B 超分 | SGLang 旧 `WanVSRPipeline` | SGLang VideoEdit / 原生 Wan |
| --- | --- | --- | --- |
| 基础模型 | Wan2.1 I2V 14B，36→16 通道 | Wan2.2 TI2V 5B，48→48 通道 | 有 Wan2.1 / I2V 和 36→16 VideoEdit 结构 |
| 文本 / 图像条件 | 固定 SR prompt 经 UMT5；每窗口 LQ 帧经 CLIP | 零文本 tensor，无文本编码器 | 有文本、CLIP loader 和阶段经验 |
| DiT 时间条件 | `[B,F_lat]`，前缀可为 0；逐帧广播到空间 token | 固定 timestep，一次 forward | 原生 Wan 有标量 / 逐 token 路径；不能直接视为支持逐帧广播 |
| 采样 | LQ bridge 初始化；Euler / renoise；每步重新固定前缀 | 无采样循环 | 标准 Wan scheduler 和 VideoEdit flow schedule 均非本项目 bridge 契约 |
| 长视频 | 连续因果 VAE，输出 latent 直接 carry | 像素空间时间/空间 tile，再融合 | VideoEdit 的窗口和重叠处理不能直接替代 latent carry |
| 色彩处理 | 每帧 LQ 低频 mean/std；可限制 gain | global/chunk AdaIN 等旧逻辑 | 可借鉴媒体 I/O，需逐项对齐 |
| 权重 | base + 自定义 LoRA（含全训张量）或 merged transformer | transformer EMA + 单独微调 VAE decoder | 可借鉴 loader，但不能把所有 adapter 当标准 PEFT 热加载 |
| 并行 | 视频 DP；DiT blocks PP；可独立 home GPU | 独立空间 tile 的完整模型副本 | SGLang SP/TP、VideoEdit 空间并行需另行适配与验收 |

可直接借鉴的框架能力是注册、`Req → Scheduler → GPUWorker → Pipeline`、executor profiling、已有文件返回、任务状态/下载/回调/存储。可复用的验证思路是结构硬检查、逐阶段 dump、编码前 RGB 对齐、最终 MP4 检查、冷启动与稳态分离。

下列能力不可按名称直接复用：旧 VSR 的 `stream_restore`、空间 tile 调度、固定条件缓存；VideoEdit 的 mask/bbox/paste-back、双向窗口规划、scheduler；原生 Wan 的纯噪声初始化、逐 token timestep 展开、默认视频帧数调整。

源码还显示 VideoEdit 使用 HF `UMT5EncoderModel` / `CLIPVisionModel` 维持参考输出，说明“已有同名原生 encoder”不足以证明等价。本项目也应逐层核对后再替换。

## 3. 当前端到端推理契约

### 3.1 数据流

```mermaid
flowchart TD
    A[解析权重和训练配方] --> B[加载模型并缓存固定文本嵌入]
    B --> C[探测输入 FPS 尺寸 帧数及媒体元数据]
    C --> D[选择输出尺寸与生成尺寸 规划 latent 窗口]
    D --> E[FFmpeg 顺序读取 resize 和右下 padding]
    E --> F[连续因果 VAE 编码 保留 encoder cache]
    F --> G[当前 LQ latent 加历史 HQ prefix 构造 mask 和 y]
    G --> H[当前窗口 LQ 帧 CLIP 条件]
    H --> I[LQ bridge 初始化 按 seed 加窗口编号采样]
    I --> J[每步固定前缀 构造逐帧 timestep DiT 和 bridge 更新]
    J --> K[保存末尾历史 latent]
    K --> L[仅解码新增 latent 保留 decoder cache]
    L --> M[裁回输出尺寸 逐帧校色 round 转 uint8 增量编码]
    M --> N{还有窗口}
    N -->|是| E
    N -->|否| O[关闭编码器 合并音频及元数据 原子提交文件]
```

### 3.2 张量、窗口和采样

使用 `H_g/W_g` 表示补齐后的生成尺寸，`H_o/W_o` 表示最终裁回的输出尺寸，二者必须分开保存。

| 边界 | 契约 |
| --- | --- |
| 解码帧 | CPU `uint8 [T,H,W,3]`，进入模型前转换为 `[-1,1]` 的 `[B,3,T,H_g,W_g]` |
| LQ latent | `[B,16,F_lat,H_g/8,W_g/8]`；取 posterior `mode()`，以配置内 mean/std 归一化 |
| DiT 输入 | `cat([x_t(16), mask(4), y(16)], dim=1)`，共 36 通道 |
| mask / y | prefix 位置四个 mask 通道全为 1，其他为 0；y 前缀为 HQ 历史，其他位置为 LQ latent |
| DiT 输出 | 16 通道 velocity；patch `[1,2,2]`，token 数 `F_lat*(H_g/16)*(W_g/16)` |
| 时间条件 | `[B,F_lat]`；开启两个 prefix 开关时历史位置为 0，其他位置为 `1000*s0*b` |
| 精度 | 默认模型 bf16；CLIP fp32；随机 noise、bridge 更新使用 fp32；模型输入及历史按源码转换 dtype |

对非空视频 `T`：`L=1+ceil((T-1)/4)`。stream latent 0 对应像素帧 `[0,1)`；latent j≥1 对应 `[4j-3,4j+1)`。

默认 `clip_len=33` 得到 9 latent 窗口。第一窗口起点 0，前缀为 0，提供 reference 时为 1。后续窗口默认 carry 2 latent，步幅 7 latent；carry 3 时步幅 6。以 carry 2 为例，起点为 0、7、14……，依次仅提交新增 latent。

**实际推理始终把最后窗口补满 9 latent**：使用原视频末尾镜像索引，短片反复 ping-pong，单帧重复；只解码真实新增 latent，并裁掉末组多出的像素帧。`sr_cond.py` 顶部“尾窗缩短、不反射”的文字已与入口实现不一致，本次以 `Engine.run` 为准。carry 的 2/3 latent 在连续流中通常对应 8/12 帧，不能套用首窗口独立编码时的 5/9 帧换算。

采样必须保留以下公式及运算顺序：

```text
noise_k = randn_fp32(generator(seed + window_index))
x_start = (1 - s0) * lq + s0 * noise_k
t_i = 1000 * s0 * b_i
Euler:   x_next = x + v.float() * (s0 * (b_next - b))
Renoise: x0 = x - (s0 * b) * v.float()
         x_next = b_next * ((1 - s0) * lq + s0 * fresh_noise) + (1 - b_next) * x0
         b_next == 0 时直接返回 x0，不再抽样
```

每一步 forward 前按配置将 `x` 前缀重新写成 `y` 的干净历史，最后一步后再次恢复前缀。窗口内 RoPE 时间位置从 0 开始，不累加整段视频的全局帧索引。历史直接从本窗口输出 latent 尾部取出，不执行 decode→encode，也不对相邻窗口做旧 VSR 的时间 feather 融合。

本次只使用上面的 Euler 分支；renoise、外部 reference、carry=3 等用于解释源代码的能力边界，只有纳入扩展范围后才成为对应验收项。

### 3.3 指定121帧视频的结构预期

下表通过源 `pick_bucket/plan_windows/window_new_latents/window_write_frames` 纯函数核算，**不是已完成的模型测试**。尺寸均为 H×W，所有区间从0开始、左闭右开。

- 输入 `496×864` → 有效输出 `1440×2508` → 右侧补52像素成为 `1440×2560` 生成桶；默认不是 ×4。
- 真实 latent 数31；每窗固定9 latent，latent空间 `180×320`；DiT输入 `[1,36,9,180,320]`、输出 `[1,16,9,180,320]`，每窗129600 tokens。
- 每窗3次条件 forward，全片15次（不计额外 warmup）。后续窗 timestep 的前2项为0，其余依次600、300、150；seed为42–46。

| 窗口 k | 模型 latent 区间 | prefix数 | 新解码 latent | 写出像素帧 | CLIP 源帧索引 |
| --- | --- | --- | --- | --- | --- |
| 0 | [0,9) | 0 | [0,9) | [0,33) | 0 |
| 1 | [7,16) | 2 | [9,16) | [33,61) | 25 |
| 2 | [14,23) | 2 | [16,23) | [61,89) | 53 |
| 3 | [21,30) | 2 | [23,30) | [89,117) | 81 |
| 4 | [28,37) | 2 | [30,31) | [117,121) | 109 |

尾窗31–36共6个补齐 latent 参与条件和 DiT 计算，但不写出；最后只解码1个新增 latent、写4帧。CLIP 取窗口起点的 LQ 帧，不是每窗第一张新增输出帧。源视频正常完整解码时，最终必须为121帧、24 FPS、宽2508×高1440，检查接缝帧对32/33、60/61、88/89、116/117。

## 4. 范围与交付分层

P0 范围及 R0/R1 分别验收已由用户确认，PP 明确后置。以下 P1/P2 保留后续扩展方向，具体排期另定；首阶段完成要求同时覆盖 Python/CLI、HTTP 和指定 student 对齐，不能仅以离线入口跑通宣称完成。

| 优先级 | 范围 | 完成条件 |
| --- | --- | --- |
| P0：指定 student 原生接入与服务（已确认首阶段） | 固定模型/recipe、单文件与指定目录输入、5窗连续 VAE 与 carry、3步 Euler、STA、2K桶、音频/编码、block/cache offload；Python/CLI及HTTP生命周期；R0/R1分别建参考与验收 | 同模式逐阶段和完整121帧对齐、状态隔离、流式资源及HTTP端到端验收；保留源自定义 DiT/VAE，先不替换数学实现 |
| P1：使用能力扩展（PP明确后置，其余待选） | 多视频DP吞吐、PP/独立home、teacher独立推理、reference/carry=3、其他采样/CFG/注意力模式、更多媒体格式 | 每项独立确定细节、素材与门限；不能用未测分支宣称全量兼容 |
| P2：优化（后续） | FP8/compile、VAE both、原生 DiT/VAE、SP/TP、融合kernel、VAE空间并行和流水重叠 | 每项单独证明数值、质量、性能与资源；R1的decode tiling已纳入首阶段，不推迟到优化阶段 |
| 范围外 | 训练/蒸馏、训练数据管线、GT 画质重训、新增 4K DiT 空间切块算法、实时网络视频流、多租户 LoRA 热切换、任务持久化系统 | 另立需求；源仓库离线原型不代表已有可迁移能力 |

默认完整画面 DiT 的 4K 性能/容量不作承诺。当前 2K 桶是主要验收配置；更大尺寸能否运行取决于设备、卸载和显存实测。

## 5. 权重、配方与环境要求

### 5.1 权重加载（W01–W05）

- **W01**：保留 `model_path` 的基础组件根目录含义，提供 VAE、tokenizer、UMT5、CLIP 和 image processor；不要把它重解释为旧 VSR 的 Stage-3 checkpoint。
- **W02**：P0固定 `lora_dir + base_transformer`，加载 teacher merged 下的 `transformer/` 并合入 student。跨机器绝对路径失效时给出明确错误，不能回落到原始 Wan base。若扩展单独 merged/teacher 模式，再保留 `transformer_path` 与 `lora_dir` 二选一及 `transformer_subfolder` 语义。
- **W03**：LoRA 按源实现进行 fp32 `W + scale*(B@A)` 后转回权重 dtype；全训模块 tensor 覆盖 base 对应参数/缓冲区，校验键和 shape。Teacher adapter 含 patch embedding、condition embedder 等全训模块，student base 已合并 teacher，禁止重复合并 teacher。
- **W04**：检查 36 输入、16 输出及实际 checkpoint 架构，拒绝旧 52 通道布局、旧 Wan2.2 48 通道权重和缺失组件。完整记录 base/adapter/merged/recipe 的来源、是否 live/EMA、哈希及合并比例。
- **W05**：模型在 worker 生命周期内复用。迁移后的运行不依赖源仓库绝对路径、`sys.path` 注入或逐请求 shell 启动原脚本；所需自定义模型与 helper 应进入 SGLang 包，保留来源/许可证信息，训练依赖按需拆出。

### 5.2 配方解析（R01–R04）

- **R01**：保留 `find_train_args/resolve_recipe` 的有效行为：显式 `train_args` 优先；否则从 adapter/export 周边查找；必要时沿 teacher export 的 `DONE` 溯源。student 可从 `lora_config.json` 补充 `distill_step_bs`，旧 adapter 未记录 sampler 时使用源实现的 Euler 回退。
- **R02**：一般 recipe 字段遵循显式值覆盖训练值、缺省用训练值、再用源码 fallback。不能把 fallback 的 `bridge_sigma0=0.8`、dense 当当前模型配方。日志列出值及来源，显式覆盖训练值时保留差异提示。
- **R03**：P0的 `step_grid=auto` 必须识别 student 自定义 b 网格，追加终点0并确定3步，不采纳 `val_steps=20`。custom 网格须从1严格递减到0。teacher/shift/logit_normal属于扩展；支持时必须区分 teacher export 与 DMD recipe，不能误用网格。
- **R04**：迁移验收必须提供完整 recipe，缺配方仅能作为明确标记的兼容/诊断模式，不能进入正式基线。服务启动时冻结模型/训练配方；请求仅覆盖明确开放的采样参数，不能静默切换模型族或忽略非法覆盖。

### 5.3 环境（E01）

源 `requirements.txt` 声明 torch `2.11.0+cu128`、diffusers `0.36.0`、transformers `4.57.3`、torchao `0.17.0+cu128`；SGLang `python/pyproject.toml` 声明 torch `2.9.1`、diffusers `0.37.0`、transformers `5.3.0`、torchao `0.9.0`。这些是文件声明，**不是本次实测运行环境**。

M0 必须记录并验证独立运行环境的 Python、PyTorch/CUDA、diffusers、transformers、torchao、Triton、FFmpeg/ffprobe、实际 attention kernel 与 GPU 型号。先在候选环境运行未修改的参考推理，区分环境变化和迁移变化；不要直接复用旧 VSR 的 torch2.10 环境结论，也不要把整个训练依赖清单机械安装为服务依赖。自定义 torch ops、FlexAttention、FP8 和 HF loader API 的兼容性逐项检查。

## 6. 输入、尺寸和参数要求

### 6.1 输入与几何（I01–I04）

- **I01**：P0的Python/CLI支持单个本地视频及docker.md的目录输入，目录内逐文件进入同一原生pipeline；HTTP按单视频接单，支持本地路径或下载后转为本地资源的URL，多GPU吞吐后置。正常视频不得自行截短；`max_frames`仅作显式诊断。帧数探测与实际解码帧数不一致时保留源实现的短尾处理，并记录真实输出数。
- **I02**：默认是 15 个 2K 横/竖分辨率桶，按宽高比的对数距离选桶，距离相同按面积取值；等比 fit、偶数边取整、右侧/底部 padding、最终裁回。不是固定 ×4，也不是把画面拉伸成桶尺寸。
- **I03**：支持 `target_size=HxW`、`scale`、`res_bucket=2k/none`、自定义 `buckets`。显式尺寸与桶模式的冲突必须拒绝；不使用桶且未指定尺寸时按源入口回落 scale=1。源代码同时给 target_size/scale 时实际优先 target_size，兼容 CLI 须保留或给明确冲突提示，不能两入口选不同尺寸。
- **I04**：非桶尺寸按 16 补齐，启用 FP8 时按 64 补齐；桶校验沿源代码的 16 倍数和每帧 token 数为 16 倍数规则，不额外改桶。bicubic、`align_corners=False`、缩小时 antialias、clamp、reflect 不可用时回退 replicate 均须对齐。像素格式要求的偶数轴在推理前检查，避免耗时推理后编码失败。

当前默认桶基表（H×W）为 `1920×1920、1664×2112、1632×2176、1536×2304、1504×2432、1440×2560、1344×2688、1248×2944`；按源顺序加入转置并去重，共 15 个。它们是生成尺寸，最终输出可能因保持宽高比裁去 padding 而更小。

### 6.2 参数覆盖表

参数名以源 CLI 为语义依据。SGLang 可提供连字符别名，但解析后只保留一套规范字段。通用 `height/width/num_frames/prompt` 默认值不得覆盖尚未解析的 VSR 配方或输入属性。**读取配方并复现其生效值，不等于必须开放每个字段的任意请求级覆盖。** 未支持的显式非默认选项须报错。

| 类别 | 参数 | P0范围与扩展边界 |
| --- | --- | --- |
| 模型位置 | `model_path, lora_dir, base_transformer, train_args` | 启动级固定指定 student；`transformer_path/subfolder` 独立推理模式后续再选 |
| 几何 | `target_size, scale, res_bucket, buckets, pad_mode` | 正式默认2K桶、replicate；显式 H×W/scale 用于诊断；自定义桶/reflect 另验 |
| 输入范围 | `max_frames, fps` | 正式完整121帧和源24 FPS；max_frames用于边界诊断；FPS覆盖后续另验 |
| 参考首帧 | `reference` | P0固定无reference；扩展后第一窗口1 latent prefix，目录不得共用一张参考图 |
| 窗口 / 前缀 | `clip_len, n_prefix_latents, prefix_in_x, prefix_timestep_zero` | 33 / 2 / true / true；按recipe读取；carry=3及其他窗口配置后续另验 |
| Bridge | `bridge_sigma0, step_grid, step_bs, num_inference_steps, sampler` | s0=0.6、custom三步Euler；拒绝把通用steps默认值覆盖进来；renoise/shift/logit_normal为扩展 |
| 随机性 | `seed` | 默认42，每视频窗口k使用seed+k；任务顺序不改变随机序列 |
| 文本 / CFG | `prompt, max_sequence_length, guidance_scale, cfg_uncond` | recipe原文/512/CFG=1；固定文本预计算；CFG和替换prompt后续另验 |
| 注意力 | `sparse_attn` 及完整 `sparse_*` 配方 | 当前STA+global层分配原样保留，详见env.md §4.3；其他模式不作为P0交付 |
| 校色 | `color_fix, color_fix_max_gain` | 正式mean_std、1.5；mean/none可作定位诊断，须标记非基线 |
| 编码 / 音频 | `crf, video_bitrate, x264_preset, no_audio` | 正式CRF12、slow、源音频保留；码率覆盖/静音为额外配置，不替换正式输出 |
| 精度与显存 | `dtype, dit_offload, offload_slots, vae_cache_offload, infer_chunk_tokens` | bf16；block；slots=2；cache按R0/R1；token分块28800；一个卸载控制层 |
| VAE 分块 | `vae_stream_tiling, vae_tile, vae_tile_overlap` | R0 none / R1 decode、960、128；两种模式分别验收；`both`和reference用`vae_tiling`属扩展 |
| 编译量化 | `fp8_linears, compile_blocks, warmup_buckets, compile_cache_dir` | 正式关闭FP8和block compile；注意STA内部仍可能JIT；后续P2单独验收 |
| 输入与设备 | `input, output, exts, overwrite, gpus, device` | 单文件/指定目录、保留相对路径、输出MP4、已有成功结果跳过；源gpus all为视频级DP，不是单片并行 |
| 多卡扩展 | `max_parallel_loads, parallel, pp_split, pp_videos_per_gpu, pp_home_gpu` | 多视频DP、PP及独立home待P1选择；后者来自_copy，非本次源命令 |
| 诊断兼容 | `synthetic_lq_scale, clip_frame, prefix_mode, gt_video` | 基线为无合成退化、first、carry、无GT；其余仅在另立诊断项后启用 |

`max_sequence_length` 虽然源 CLI 可传，但自定义 cross-attention 以末尾 512 token 区分文本和图像。首版生产/验收固定 512，其他长度明确拒绝或列为需额外适配的模式，不能声称任意长度已支持。

## 7. 模型条件与采样要求（C01–C06）

- **C01 文本**：沿源 `encode_prompt` 的空白规范化、tokenizer 参数、attention mask、有效长度截取和零 padding。默认 prompt 经真实 UMT5 编码，不能换成旧 VSR 的全零条件或空字符串条件。固定文本在模型生命周期缓存；文本变化时不得误用旧缓存。
- **C02 CLIP**：沿源 uint8 round、PIL、image processor 和 `hidden_states[-2]` 路径；CLIP 模型 fp32，输出转 DiT dtype。默认取当前窗口起点 latent 所对应的第一张 LQ 像素帧，使用裁去 padding 的输出尺寸画面；reference 不替代该 CLIP 来源。
- **C03 前缀**：P0首窗prefix=0，后续直接使用上一窗口输出末尾2 latent。mask、y、x prefix固定和timestep=0严格按 §3；LQ编码流不能混入HQ像素。reference和carry=3纳入扩展时再分别对齐。
- **C04 时间与空间**：逐帧 timestep 必须在 block 调制和最终输出调制中按空间广播，不能把 `[B,F_lat]` 当 `[B,S]`；不能为每个空间 token 物化巨大的调制表。RoPE、QK norm、image/text context 拆分需 dump 验证；本项目既有图像 token 又有 512 文本 token。
- **C05 采样**：P0完整迁移custom三步Euler、seed+k及抽样次序。FP32更新和每步前缀恢复是算法契约。不能将s0解释成标准diffusion strength截断，也不能沿用旧VSR单步或普通Wan scheduler。其他sampler/grid按扩展模式单独验证。
- **C06 CFG**：P0固定scale=1，每步只做条件forward。后续启用时分别丢弃text/clip/both，空条件是空prompt的T5或中灰图的CLIP，LQ/y/mask/prefix保留；按源 `v_u + scale*(v_c-v_u)` 精度与返回转换，不用负向文本或全零图像token替代。

## 8. 连续流、资源与状态要求（S01–S06）

- **S01**：输入通过 FFmpeg 顺序读取和有限 lookback；当前配置 lookback 为 `4*n_lat+4`。保留 `pad_tail=8` 的短解码兼容语义，但人工补的尾帧不能写成真实输出。空视频、损坏文件、严重帧数不符必须清楚失败。
- **S02**：encoder 首次接收首帧，之后按 4 帧组；decoder 首 latent 输出 1 帧，后续每 latent 输出 4 帧。LQ encoder 和输出 decoder 拥有独立因果 cache，跨窗口保留，跨视频重置。普通 reference encode 不能清空流缓存。
- **S03**：每个真实 stream latent 只编码/解码所需的一次，尾部镜像补齐除外；不得在每个窗口重置 VAE 或重复写 prefix。严格保持 `window_new_latents` 和 `window_write_frames` 的连续覆盖。
- **S04**：释放已过期的 LQ latent、CLIP 源帧、tone 统计和窗口输出；不能在请求或 `OutputBatch` 中累计整片帧、latent、trajectory。帧/latent/cache 内存应随固定窗口和生成尺寸有界。源 `plan` 是 O(窗口数) 的小元数据，不把它误报为视频 tensor 的 O(T) 缓存，也不宣称全进程严格 O(1)。
- **S05**：VAE cache offload 与 block offload 保持拷贝同步和生命周期正确，记录 pinned host memory；多个请求不能共用正在修改的 VAE cache、稀疏 grid state、generator 或 writer。首版同一模型实例串行接单；失败、取消后下一请求从干净状态开始。
- **S06**：固定尺寸、窗口和并发数，以短/中/长视频测 GPU allocated/reserved、CPU RSS、pinned memory、cache 字节和首次写出时刻。P0 就验证没有整片媒体缓冲退化，不能沿用旧项目“内存验收后置”的历史范围；具体资源上限在 M0 后冻结。

## 9. 后处理与媒体交付（O01–O05）

- **O01 校色**：默认逐帧/逐通道，在裁回的输出画面上 area 缩至约 1/8 计算 mean/std，参考为相应 LQ 帧；mean_std 的 `eps=0.01`，gain 限制在 `[1/max_gain,max_gain]`，mean 模式 gain=1，none 不校正。保留源 std 计算口径、裁剪和执行顺序。
- **O02 帧转换**：VAE 解码结果先按源逻辑 clamp，裁掉空间/时间 padding，再校色，最后 `((x+1)*127.5).round().clamp(0,255)` 转 uint8 HWC；不得换成截断或额外颜色修正。
- **O03 视频编码**：保留源代码的 `accurate_rnd+full_chroma_int+full_chroma_inp`、颜色 matrix/range/primaries/transfer 和缺省 tag 推导、SAR、禁用读时自动旋转并在封装时恢复旋转信息。H.264→libx264、HEVC→libx265，其他按源策略回退；像素格式按源兼容策略选择，码率不能直接沿用低分辨率源码率。
- **O04 音频与封装**：默认保留全部源音轨和元数据，兼容音轨优先copy，必要时转AAC。仅输出少于源标记帧数时按源规则裁音频；本片完整121帧不额外截断略长的AAC音轨，不强求容器时长等于视频时长。显式关闭音频或输出FPS与源不匹配时遵循源行为，不隐式插帧/音频变速。失败不得降级成“静音成功”；最终视频流不二次有损编码。
- **O05 文件提交**：增量写 `.partial`，成功 close/remux 后同目录原子替换最终文件；失败/取消清理临时文件且不覆盖已有成功结果。必须使用 writer 实际写出数报告结果，不能只相信探测帧数或日志中的计数器。

保留 10-bit 输出像素格式不代表模型链路支持原生 10-bit：当前顺序输入和模型交接仍是 RGB uint8。本次要求与此参考实现对齐，不额外承诺 HDR 色彩管理、原生高位深处理、任意 VFR 时间戳逐帧保真或字幕轨保留；这些输入的支持边界须在媒体验收中说明。

## 10. SGLang 集成要求（G01–G07）

### 10.1 目标结构

建议新增 `Wan21VSRPipeline`、`Wan21VSRPipelineConfig`、`Wan21VSRSamplingParams`，避免改变现有 `WanVSRPipeline` 的 Wan2.2 权重契约。以下为拟落点，不表示文件已存在：

| 落点（相对 `python/sglang/multimodal_gen/`） | 职责 |
| --- | --- |
| `configs/pipeline_configs/wan21_vsr.py` | 基础组件/训练配方、模型族和启动选项 |
| `configs/sample/wan21_vsr.py` | 请求参数、有效参数、运行态字段和校验 |
| `runtime/pipelines/wan21_vsr_pipeline.py` | 生命周期、请求初始化、窗口循环、最终文件结果 |
| `runtime/pipelines_core/stages/model_specific_stages/wan21_vsr.py` | 窗口条件、bridge 去噪、流式解码阶段 |
| `runtime/wan21_vsr/` | 配方/权重、条件数学、流式 VAE、I/O、校色、offload、并行和 CLI |
| 模型专用模块 | 第一阶段保留源自定义 DiT/VAE；原生替换另做 adapter/config |
| 原视频任务服务 + 专用请求模型 | 路由、admission、状态、进度、下载、取消、存储和回调 |

上表服务模块属于P0，并行模块后置。P0落实config、registry、pipeline、stage、加载、流式I/O与HTTP任务入口。这里的“原生接入”指执行链进入SGLang，第一阶段可保留源自定义diffusers派生DiT/VAE；不代表已经替换为SGLang原生模型kernel。

**G01**：必须能通过注册 `EntryClass`、显式 pipeline class、`DiffGenerator`、scheduler/worker 进入原生 pipeline。兼容模型可以使用源 diffusers 派生类，但不能将“外部脚本跑完”当作原生接入完成。

**G02**：建议复用业务任务类型 `ModelTaskType.VSR`，同时修正其“无文本/无 sampler”只适用于旧模型的注释/假设；新旧pipeline的具体能力分开声明。视频输入必填，首阶段不开放reference，不能误触I2V必填image、T2V默认帧数或默认prompt的逻辑。

**G03**：窗口循环由 pipeline 编排，职责至少分为请求准备、窗口条件、bridge 去噪、增量 decode/write、最终封装；参考 VideoEdit 的自定义 stage/executor 方式。跨窗口状态集中在明确的请求运行态对象中，stage 共享字段有类型和重置边界；普通数学与媒体 helper 不依赖 `Req`。文件句柄、GPU cache 仅在 worker 内创建，不跨调度 IPC 序列化。

**G04**：通过 `OutputBatch.output_file_paths` 返回已经完成的文件及 metrics，复用现有不二次保存的分支。不能返回整片 tensor 让 `DiffGenerator` 再次超分、插帧或编码。

**G05**：对不适配的通用参数和优化明确拒绝，禁止静默忽略，包括未经验证的 SP/TP、generic LoRA 热替换、TeaCache/CacheDiT、二次超分。启动级 dtype/attention/FP8 不能被请求级字段改变。

**G06**：必须核对并最小化修改现有硬编码接入点：

| 已发现位置 | 当前限制 / 需要解决的问题 |
| --- | --- |
| `registry.py`、config 导出 | 新类需注册；明确选择不得回退成普通 Wan 或 diffusers generic pipeline |
| `PipelineConfig.from_kwargs` | 当前目录免 `model_index.json` 分支特判 `WanVSRPipeline`，新类不能只注册却在配置阶段识别错模型 |
| `ServerArgs._adjust_offload` | 旧 VSR 特判默认不卸载，新源实现 `<64 GiB` auto 策略不同；避免两套 offload 同时控制模型 |
| `entrypoints/openai/vsr_api.py` | 请求 schema、类型判断和采样构造绑定旧配置，且步数固定为 1；不能直接拿新模型接旧字段 |
| 请求构造、warmup、worker 后处理 | 检查输入视频/帧数/尺寸是否被通用逻辑重写；warmup 不依赖虚假的业务视频，不重复编码输出 |
| `runtime/launch_server.py` 与并行配置 | 旧 tile workers 和原生多 rank 的进程拓扑，不等价于本项目单进程多 GPU PP |

**G07**：保留旧 Wan2.2 VSR、VideoEdit、Wan T2V/I2V 路径的行为与默认参数；注册、缺省字段和媒体 helper 若做共享修改，必须回归这些入口。

## 11. CLI、Python 与服务需求（A01–A06）

### 11.1 离线入口

**A01**：提供稳定 Python 调用和兼容 CLI，两者解析为同一配置及请求。P0支持单文件和本次目录模式；成功返回最终路径，失败非零退出，目录输出逐项结果及失败列表。单卡顺序处理即可覆盖当前一个视频的任务；多卡调度另验。启动级预加载、首次编译与各视频耗时分开。

拟定 CLI 示例（**尚未实现，字段含义以本需求为准**）：

```bash
python -m sglang.multimodal_gen.runtime.wan21_vsr.cli restore \
  --model-path /models/wan21 \
  --lora-dir /models/student/lora \
  --base-transformer /models/teacher \
  --train-args /models/student/train_args.json \
  --input /workspace/vsr-source/test-data-v1 \
  --output /output/sglang-r0 \
  --dit-offload block
```

路径对应env.md的待建开发容器；该示例明确选择R0，R1需增加同义的decode/960/128/cache cpu参数。模块和参数尚未实现，本阶段不应执行该命令或宣称可用。

### 11.2 HTTP 服务（已确认首阶段）

A02–A06纳入P0。HTTP必须调用与Python/CLI相同的原生pipeline，并验证指定视频的真实模型请求；接口mock通过不能替代121帧视频结果对齐。具体schema、状态名和启动命令在实施方案中落实。

**A02**：建议沿用 `POST /v1/videos/restorations`，按服务加载的pipeline选择新旧独立请求schema；同一URL的旧VSR行为保持兼容。新schema包含task ID、本地路径/URL二选一、§6已支持的请求参数、timeout、callback和对象存储选项。URL先下载为本地资源再进入pipeline；HTTP一次处理一个视频，目录批量由Python/CLI提交。首阶段不开放reference、teacher或其他sampler/CFG覆盖，不能因服务接入而扩展模型范围。

首版一个实例加载本次固定student，不把模型切换混入请求。新实例请求字段按 §6 的业务白名单定义；权重、精度、编译、设备、prompt/文本长度/CFG recipe 为启动配置。路径别名、旧 `target_resolution` 与新 `target_size` 的兼容映射必须明确；旧tile/color_ref参数在新模型上不能假装生效。

建议R0/R1作为明确的服务启动配置，顺序启动两种配置分别验收，避免共享可变的VAE tile/cache状态。任务记录需包含实际解码模式及tile参数；任何OOM都不得静默切换模式后返回成功。HTTP结果分别与同模式源参考和Python/CLI结果比较。

**A03**：复用视频任务查询、进度、内容下载、取消、健康检查和既有存储/回调组件。admission 默认单任务，成功 code=0、参数/执行失败语义与服务规范一致、忙碌 code=2；重复 ID、无效输入、下载失败和存储失败有明确终态。新模型 ID 与旧 `vsr` 能区分。建议提交响应继续沿用 `{code,message,id}`，详细结果保存在任务记录。

**A04**：进度反映窗口数和采样步数，同时说明预处理、decode、编码/上传阶段；运行中单调且小于 100，完成封装和所需上传后才到 100。取消/超时至少在窗口开始、每次 DiT forward 前后、decode/write 和最终封装边界检查；FFmpeg 子进程等待也须可中断。回调失败单独记录，不能把成功视频推理改报为算法失败。

**A05**：取消请求不等于 GPU 计算立即停止。直到模型执行退出、子进程/临时文件清理完毕才释放接单槽；验证取消/失败后继续服务，无死锁、缓存污染或重复终态。任务终态命名、timeout 起算点与 scope 在服务实施时冻结并写入 API 文档，不能混用旧 VSR 和 VideoEdit 两套描述。

**A06**：结果记录源/目标/生成尺寸、真实帧数、源/输出 FPS、模型版本、有效配方摘要、文件路径或 URL、耗时和失败原因。业务响应不返回内部 GPU tensors；日志/回调不泄露存储凭据。外部对象存储及回调的集成验收与本地 mock 验收分开报告。

## 12. 批量、并行与优化要求（P01–P07）

范围映射：P0包含P01目录语义、P05所需卸载及P07中的R1解码能力；P01多GPU后续选择，P02–P04的PP/独立home明确后置，P06和P07的both/其他加速属于P2。以下描述扩展实现时的契约，不代表现在都要实现。

- **P01 目录/DP**：递归筛选源支持的视频扩展名，保留相对目录、结果改为MP4；识别同名不同扩展的输出冲突，避免覆盖。仅跳过已成功提交的文件，`overwrite`才重做，记录逐项结果。若扩展DP，按源文件大小贪心分片、限制并发加载；单视频seed与结果不依赖GPU/队列次序。当前唯一视频不能证明多卡吞吐，也不能因gpus all配置两张卡就声称单片显存合并。
- **P02 PP**：支持 40 blocks 的指定拆分或默认拆分，包含 forward_pre、blocks、forward_post 和结果返回 home GPU。按全局 block 编号配置稀疏层；每卡锁、通信 stream、event、tensor 生命周期及 sparse grid state 不能串视频。PP 不等于时间窗口并行：同一个视频的窗口仍有严格历史依赖。
- **P03 独立 home GPU**：迁移 `_copy` 中 `pp_home_gpu` 的有效语义，它必须是可见 GPU 且在 DiT `gpus` 列表之外；仅 PP 模式合法。覆盖“每组 4 卡：1 卡 VAE/CLIP/sampler + 3 卡 DiT，两组独立处理视频”的现有启动方式；同 home GPU 上的视频线程数由 `pp_videos_per_gpu` 限制。
- **P04 拓扑映射**：第一版 PP 可沿源运行内核保留一个 SGLang worker 管理多个 GPU 的方式，物理 GPU 列表与框架 rank/world size 显式分离。不得同时开框架多 rank 并重复初始化整套 PP；GPU 编号均相对 `CUDA_VISIBLE_DEVICES`。PP 模式不再叠加 block offload；P2 的 SP/TP 与 PP 组合另行设计。
- **P05 显存策略**：保留 `dit_offload=auto/none/block`、`vae_cache_offload=auto/none/cpu`、slots 和 FFN/cross-attention token 分块。源 auto 只按总显存 `<64 GiB` 判断，不保证剩余显存足够。源 README 对 H100 2K 也建议显式 block offload；48 GiB 的未分块 VAE decode 仍可能 OOM，必须以实测部署配置交付。
- **P06 FP8/compile**：复现源 torchao 线性层选择、权重合并后转换次序、逐 block compile、warmup buckets、磁盘 cache 和图数量预算。固定桶后仍须记录编译次数；FP8、编译和 backend 改变分别验收，不能宣称天然 bitwise 等价。
- **P07 VAE tiling / 其他加速**：`vae_stream_tiling=decode` 改变输出解码，`both` 还改变 DiT 的输入条件；每 tile 有独立且跨时间持续的 cache，空间重叠加权融合按源码。它是显式近似选项，不能在 OOM 后静默启用。原有 STA/稀疏全局层属于训练配方，不能为了“基线关闭优化”改成 dense；kernel 加速与注意力布局必须分开记录。TeaCache/CacheDiT 不属于默认迁移能力。

R1在本片的 `1440×2560` 生成画面上按源 `_spans` 形成2×3个960像素tile；latent行起点 `[0,60]`、列 `[0,100,200]`。overlap128是网格规划参数，实际均匀排布的重叠可更大。tile起点、融合权重、6份decoder时间cache和first_chunk状态都须逐项对齐；小于tile的冒烟画面不能覆盖此路径。

## 13. 验收与可观测性

### 13.1 对照顺序和硬门禁（V01）

依次比较：源环境参考实现自身重复运行 → 候选环境运行相同参考代码 → SGLang 兼容 pipeline → 服务/并行/优化路径。每项固定输入、权重、配方、seed、精度和媒体参数；不能同时改算法、kernel、分辨率和编码器后只给一个最终 SSIM。

结构项零容差：shape/dtype/合法设备与并行放置、无 NaN/Inf、窗口起点和数量、prefix 长度、mask、b/s/t 网格、随机种子规则、新增 latent 范围、输出帧序、帧数、尺寸。单卡和多卡不比较相同物理设备 ID，而验证各自声明的设备契约。普通输入完整帧数必须一致；短解码兼容 case 按事先冻结的实际参考帧数，不允许事后截齐掩盖丢帧。

### 13.2 逐阶段采样点（V02）

| 编号 | 需要对照的内容 |
| --- | --- |
| D0 | 媒体 probe、真实解码帧、bucket/out/gen 尺寸、padding、镜像索引、窗口计划 |
| D1 | resize/pad 后像素、连续 VAE encoder 输出、归一化 LQ latent |
| D2 | prompt token/mask/embedding、CLIP 输入和倒数第二层输出 |
| D3 | reference/history、mask、y、noise、bridge 初始 x、逐帧 timestep |
| D4 | 每步 DiT 输入/velocity、更新后 x、前缀重置；首窗口/第二窗口/尾窗口均覆盖 |
| D5 | carry 历史及新增 latent、持续 decoder 输出、cache 计数/shape/状态隔离 |
| D6 | 裁剪、LQ tone 统计、校色后浮点帧、编码前 uint8 |
| D7 | 最终视频逐帧像素、FPS/尺寸/帧数、颜色/SAR/rotation、音轨、音画时长 |

先以小生成尺寸做可定位的 dump，再跑完整 2K。dump 只保留指定窗口/step/tensor，必须有容量控制；性能测试关闭 dump。纯几何、mask、索引和配方解析要求精确一致；浮点中间量报告 MAE/RMSE、max error、相对误差分布和失败位置。

### 13.3 数值门限（V03）

编码前 uint8 RGB 是算法主判据，MP4 是交付物判据，两层都检查。RGB 使用 0..255 范围的 MAE/MSE/PSNR，SSIM 说明灰度或 RGB 计算方式；逐帧报告最坏值和失败索引，不能只给全片均值。

本项目尚未测定门限。旧 VSR 历史文档同时出现过 `0.97/25/2.5` 和后续 `0.985/36/6` 等不同口径，VideoEdit 也有自己的阈值；**均不自动成为本项目验收阈值**。

M0/M1 必须形成并冻结一张门限表，包含每个模式/尺寸的参考自身波动、跨环境差异、允许迁移误差和理由。优先追求同环境同数学精确一致；环境差异是实测对照值，不是不可突破的“数学下限”。FP8、VAE 空间 tiling、不同 attention backend 各自独立预算；若预算超过可接受画质，调整环境/实现或明确列为未支持，不能事后放宽阈值。验收通过要求零结构错误、零超出已冻结门限的失败帧。

### 13.4 测试矩阵（V04）

正式输入仅为 §1.4 指定原视频。下表为P0验收矩阵，覆盖Python/CLI、HTTP和R0/R1各自的参考与结果；保留现有OOM与未验证状态，分别推进，不以另一模式成功替代。除明确标为派生的诊断项外，不换模型、不换视频、不缩短或降低2K尺寸。

| 组 | 配置 / 输入 | 覆盖目的 |
| --- | --- | --- |
| T1 冒烟诊断 | 指定student、同一原视频，max_frames=33、target_size=320x576 | 加载/recipe/3步Euler，D0–D7小尺寸定位；不代替正式验收 |
| T2 时间边界诊断 | 同一输入通过max_frames取1、2、10、32、34、61、62帧，carry=2 | 首帧、ping-pong、非4n+1、33+28边界与第3窗；可以小尺寸执行 |
| T3 正式R0 | 原视频121帧、默认2K、不切空间块VAE | §3.3全部结构预期、首/第二/尾窗逐阶段对齐；如OOM则明确失败阶段 |
| T4 正式R1 | 同一121帧、2K、decode960/128、cache cpu | 实际多tile解码与独立时间cache、空间缝和窗口缝；对照源R1，不拿源R0作同模式参考 |
| T5 媒体交付 | T3/T4的最终MP4，默认mean_std/CRF12/slow/保留音频 | 121帧、24 FPS、2508×1440、AAC音轨、色彩缺省、RGB与MP4两层；音画时长对照源remux结果 |
| T6 状态隔离 | 同一文件A→诊断截帧B→A；坏输入/中途失败后再A | 随机性、VAE/稀疏/cache重置、writer回收、无残留污染 |
| T7 目录与原生入口 | 指定目录和单文件分别用Python/CLI；已有输出、overwrite、路径冲突 | 同一recipe与pipeline、返回文件不重复编码、错误退出与结果列表；两卡源DP对单片不改变语义 |
| T8 流式资源诊断 | 同尺寸下33/61/121帧，必要时由原视频确定性循环成更长诊断片 | 输入/输出tensor不随整片累计、首次写出、CPU/GPU/cache趋势；派生长片不做真实画质评价 |
| T9 负向配置 | 缺失/错误base、recipe缺失、非法步网格、旧48通道模型、未支持优化参数 | 提前明确失败，不回落成另一模型/参数；不实际加载大错权重来验证可静态识别的错误 |
| T10 HTTP真实推理 | 指定121帧原视频，本地路径/指向相同字节内容的测试URL；R0和R1分别运行 | HTTP→scheduler/worker→同一pipeline；逐模式对照源参考与Python/CLI结果，检查帧数/尺寸/音轨、文件下载、不二次编码及模式记录 |
| T11 HTTP任务生命周期 | 提交/查询/进度/下载/健康检查、忙碌/重复ID、无效输入/下载失败、取消/超时、OOM后再请求、回调与存储 | 单任务admission、明确终态、取消/失败后释放资源、下一请求无状态污染；真实模型路径与可控故障/mock证据分开记录 |

T3/T4没有GT高清真值，本轮PSNR/SSIM表示“迁移输出相对源输出”的一致性，不表示模型真实超分质量。指定视频已有5窗，无需借用旧VSR的200帧素材来覆盖多窗口。更长真实视频、多音轨/HDR/VFR等素材尚未指定，不能据这一条5秒视频宣称全部长视频或媒体格式已验证。

后续扩展纳入范围时再增加以下矩阵，不把这些候选项悄然合并进P0：

| 扩展组 | 条件与对应覆盖 |
| --- | --- |
| X1 模型/采样 | teacher独立推理、reference、carry=3、renoise、shift/logit_normal、CFG；各自recipe与随机序列 |
| X2 输入/媒体 | 横竖方、自定义桶、其他校色、HEVC/高位深/色彩标签/旋转/SAR、小数FPS、多音轨/AAC回退；冻结新增素材 |
| X3 多卡并行 | 多视频DP、PP和独立home拓扑；HTTP验收已进入P0的T10/T11 |
| X4 优化 | FP8、compile、其他backend、VAE both、原生模型/SP/TP；逐项质量/资源/速度预算 |

参考 `selftest_sr_ar.py`、`selftest_dmd.py` 的相关推理数学测试；不将整套训练测试作为迁移交付。新增测试优先覆盖窗口归属、cache 连续性、权重/配方解析、bridge、请求状态隔离和媒体结果。最终还需旧 VSR、VideoEdit、标准 Wan 入口回归。

需求与验收的最小追踪关系：

| 需求 | 主要证据 |
| --- | --- |
| W01–W05、R01–R04、E01 | 权重/配方manifest、T1/T9、同模式跨环境对照；扩展加载走X1 |
| I01–I04 | D0–D1、T2/T3/T4/T7/T10；额外几何/媒体走X2 |
| C01–C06 | D2–D5、T1–T4；CFG等扩展走X1 |
| S01–S06 | D0/D1/D5、T2/T6/T8及CPU/GPU/cache曲线 |
| O01–O05 | D6–D7、T5/T6/T10/T11；额外媒体走X2 |
| G01–G07、A01–A06 | 注册/参数/worker路径、T6/T7/T10/T11、HTTP真实推理与生命周期、新旧模型必要回归 |
| P02–P04 | 后续PP/独立home执行X3 |
| P01/P05/P07 | T3/T4/T7/T8；更多DP和优化分别走X3/X4 |
| P06、V01–V05 | P06走X4；验收记录覆盖已选矩阵、冻结门限、逐阶段/逐帧和性能证据 |

### 13.5 性能和报告（V05）

每次记录源码快照、输入和权重标识、完整命令、环境、GPU 拓扑、有效 recipe、实际 kernel、编译/FP8/offload 状态。计时区分模型加载、文本预计算、warmup/编译、解码读取、VAE encode、CLIP、每窗口每步 DiT、cache 搬运、VAE decode、校色/写出、音频封装、下载/上传和完整请求时间。

报告首个窗口/首次写出延迟、总时长、帧/秒、窗口/秒、GPU/CPU/pinned峰值和编译次数。P0测指定单片延迟；只有扩展且素材充足时才报告DP/PP吞吐，不能拿当前一条视频的两卡配置作吞吐证明。PP源计时有enqueue时间，不能当同步GPU耗时。正式稳态计时至少重复3次并报告离散程度，确认无新增编译；质量测试与性能测试分开。

不预先承诺加速倍数或“某显卡必能跑 2K”。M0 提供同输入、同输出尺寸、同配方的可复现性能基线，后续优化必须同时报告质量变化和资源代价。

## 14. 分阶段产物与完成判据

| 里程碑 | 产物 | 门禁 |
| --- | --- | --- |
| M0 参考复现 | 指定源码/模型/输入manifest、镜像/环境、源R0/R1各自完整命令和成功/失败记录 | 两模式分别建参考、独立推进；OOM/未验证模式保持原状态，不用另一模式或低尺寸替代 |
| M1 对照工具 | §3.3结构预期、D0–D7 dump、张量/RGB/MP4/媒体比较器、门限表 | 源自身重复和跨环境差异可解释；同模式冻结门限 |
| M2 原生最小链路 | 新config/registry/pipeline/stage、student加载、Python/CLI | 小尺寸单窗3步条件/采样/模型边界对齐；不是最终验收 |
| M3 指定完整链路 | 目录输入、121帧5窗、R0/R1、尾部/校色/音频/文件提交、状态与资源记录 | T1–T9逐模式验收，全片对齐、无整片tensor累计；尚需M3S服务验收 |
| M3S 首阶段HTTP服务 | 新模型schema/入口、固定student及明确解码配置、任务生命周期、下载/回调/存储对接、服务环境说明 | T10/T11通过，HTTP与源及Python/CLI同模式对齐；M3与M3S共同构成P0完成条件 |
| M4 使用能力扩展 | 后置的PP/独立home，以及另选的更多输入、DP或teacher等 | 所选X1–X3独立通过，未选项不宣称支持 |
| M5 优化 | FP8/compile、VAE both、原生DiT/VAE/SP/TP等逐项方案 | X4独立质量/性能/资源验收；R1 decode不拖到本阶段才实现 |

首阶段交付包含：实施方案、可安装环境及依赖说明、固定模型打包/路径映射、Python/CLI示例、HTTP启动/API/生命周期说明、T1–T11验证脚本、R0/R1独立状态与对齐报告、资源建议及已知限制。每种模式分别记录参考、离线及HTTP的成功/OOM/未验证状态；仍有模式未通过时，不宣称全部首阶段验收完成。报告存放本目录或链接可定位产物，不能只在聊天里声明通过。

## 15. 风险、未决项与本次边界

### 15.1 已确定与待讨论事项

用户已确认D01/D02，首阶段范围与两模式分别验收不再作为开放问题。D03依赖实测，D04及HTTP具体schema/部署命令在实施方案中落实；不会将范围确认写作测试通过。

| ID / 状态 | 事项 | 结论或建议及影响 |
| --- | --- | --- |
| F01 已确定（用户指定依据） | 模型 | docker.md的纯DMD student300 + 指定teacher merged底座 + 基础Wan辅助组件；teacher/GAN/4K不替换主模型 |
| F02 已确定（用户指定依据） | 输入 | docker.md的test-data-v1；当前唯一121帧视频及哈希已核实；保留完整帧数、默认2K和音频 |
| F03 已核实（源码） | 数学 | 3步Euler、s0=.6、9 latent/窗、carry2、STA、连续VAE、默认校色；不是普通Wan生成或旧VSR单步 |
| D01 已确认（2026-11-25） | 首阶段范围 | Python/CLI、HTTP及指定student对齐；PP后置。HTTP列入P0、T10/T11和M3S，teacher独立/其他采样/FP8等仍为后续候选 |
| D02 已确认（2026-11-25） | R0/R1验收策略 | 常规与分块解码分别建立参考、分别验收；保留现有R0解码OOM和R1未验证状态。独立报告，不静默切换，不用单一模式成功替代另一模式 |
| D03 待实测后讨论 | 数值、显存和速度指标 | M0/M1取得重复性、跨环境误差、成功配置峰值后提出具体门限；不沿用旧项目阈值或预定加速倍数 |
| D04 实施前落实 | 设备与发布环境 | 参考仍是vsr3/L40S6、7，但与服务共卡；选可用设备和独立开发容器，不停用现有服务；可发布依赖组合尚待验证 |

后续先按已确认范围细化实施方案及HTTP接口/部署；取得基线实测后再讨论D03，PP拓扑留到后续阶段。当前只更新文档，不执行模型实验或启动服务。

### 15.2 实现风险

| 风险 / 尚需冻结的内容 | 处理要求 |
| --- | --- |
| 源注释、README、主入口与 `_copy` 不完全同步 | docker.md固定资源，主入口固定算法；其他分支作为扩展；M0保存完整快照 |
| student adapter 的 base 是训练机器绝对路径 | 显式 base 覆盖 + 配方 manifest；不能回落 raw Wan |
| 自定义每帧 timestep 和稀疏注意力 | P0 保留源数学；原生模型替换前逐层验证，不只检查通道数 |
| torch/HF/torchao 版本冲突 | 独立环境复现和跨环境对照，禁止把历史版本组合当已验证事实 |
| 2K 14B 与连续 VAE 内存峰值 | 冻结目标 GPU/host RAM 及 offload 组合；VAE tiling 必须显式开启并另验质量 |
| 首版服务字段和新旧 endpoint 分流 | HTTP已纳入首阶段，按 §11 落实schema、timeout、状态和别名，并回归旧API |
| 数值门限、资源上限、速度目标 | 当前未实测；M0/M1 填表后方可作验收结论，禁止以“待定”跳过门禁 |
| 多卡DP/PP/SP混淆 | 本次命令是视频DP，唯一输入实为单卡推理；PP/独立home/SP/TP均另阶段验证 |
| 解码模式和失败回退 | R0/R1各自建参考；分块解码只减解码峰值，不保证成功或与R0完全一致；不得静默改模式 |
| HDR/VFR/高位深素材与外部存储 | 明确源支持边界与额外集成测试，不扩大为未经验证的承诺 |

本次完成文档/源码/配置核对、视频probe/hash及纯函数几何/窗口核算，没有运行GPU推理、修改权重、搭建环境、启动服务或进行质量/性能测试。文中需求ID和矩阵是讨论与后续验收依据；所有模型运行结论需后续报告提供。

## 16. 参考索引

- [环境、容器和源命令](env.md)、[源docker.md](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/docker.md)：固定模型/输入及R0/R1配置。
- [源完整推理流程](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/wan21_sr_ar_inference_flow.md)、[模型职责](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/model.md)、[DiT输入输出](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/dit_in_out.md)、[前后处理](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/preprocess_postprocesss.md)、[问题解答](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/question.md)：算法解释与源码定位。

- [新增 DiT 指南](../03_add_dit.md)、[模型注册与配置](../../multimodal_gen/02_registry_and_config.md)、[运行时执行](../../multimodal_gen/03_runtime_execution.md)、[Pipeline/Stage](../../multimodal_gen/04_pipeline_and_stage.md)、[Wan2.1 全流程](../../multimodal_gen/10_wan2_1_end_to_end.md)。
- [VideoEdit 迁移方案](../add_videoedit_diffusers/README.md)、[CLI](../add_videoedit_diffusers/cli.md)、[服务请求](../add_videoedit_diffusers/request.md)、[并行优化需求](../add_videoedit_diffusers/parallel_optimization_requirements_20261004.md)。
- [旧 VSR 需求](../add_vsr/requirements.md)、[实施计划](../add_vsr/plan.md)、[Server API](../add_vsr/server_api.md)、[音频](../add_vsr/audio.md)、[旧空间 tile 并行](../add_vsr/parallel_optimization.md)。
- [现有 VSR pipeline](../../../python/sglang/multimodal_gen/runtime/pipelines/wan_vsr_pipeline.py)、[现有 VideoEdit pipeline](../../../python/sglang/multimodal_gen/runtime/pipelines/wan_videoedit_pipeline.py)、[现有 VSR API](../../../python/sglang/multimodal_gen/runtime/entrypoints/openai/vsr_api.py)。
