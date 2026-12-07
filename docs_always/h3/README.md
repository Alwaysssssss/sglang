# MiniMax H3 音视频推理全流程

MiniMax H3 在一次扩散过程中共同生成画面和立体声。要理解一条完整的 2K 请求，需要跟踪三个产物：Context-IR 给出可供生成使用的提示词，H3-Base 生成带声音的 768p 草稿，H3-Regenerate-2K 再结合草稿与原始上下文生成高分辨率结果。如果目标是本地生成 768p，可以直接从准备好的提示词和素材进入 Base，在第一次输出 MP4 时结束。[MiniMax 发布说明][release] · [官方完整流程][overview]

**版本与证据范围。** 本文以 `MiniMaxAI/MiniMax-H3` 音视频权重为对象。模型配置和官方请求脚本固定在 MiniMax 提交 `199b7d0`，Base 逐步执行行为固定在上游 SGLang 提交 `9a72af9`。当前工作区分支 `vsr_wan2_1_14b` 的 `6219b5582` 中未检索到 H3 视频流水线，因此下文的源码链接和启动示例均指向支持 H3 的上游版本。托管阶段按公开接口说明，张量算例按源码推导。本次未调用付费 API，也未运行 GPU 生成。另行发布的静态图像模型 H3-Image 有自己的权重与采样流程。[MiniMax 权重配置][flindex] · [上游流水线][pipeline] · [H3-Image 发布说明][image-release]

**阅读导航。** [逐层模型结构详图](model/architecture/README.md) · [各模型与架构图](model/README.md) · [端到端与服务接口](#end-to-end) · [权重与执行顺序](#base) · [目标形状与算例](#shapes) · [多模态编码](#encoding) · [序列打包](#packing) · [模型与采样](#sampling) · [解码与交付](#decode) · [复现与定位](#repro) · [独立开放的 2K 实现](#open-2k)

[各模型的推理算子、参数与张量](model/operators.md)

<a id="end-to-end"></a>

## 一、从用户请求到 2K 成片

```mermaid
flowchart TD
    U["用户指令、首尾帧或参考图 / 视频 / 音频"] --> IR["MiniMax 托管 Context-IR"]
    IR --> P["扩写提示词，保留素材编号及角色"]
    U --> M["原始素材"]
    P --> B["H3-Base · 本地 SGLang 或云端"]
    M --> B
    B --> V["768p 草稿 MP4，24 fps，32 kHz 立体声"]
    V --> R["MiniMax 托管 Regenerate-2K"]
    P --> R
    M --> R
    R --> O["2K 成片"]
```

### 1. Context-IR 如何改变后续输入

用户可直接说“让参考图中的人以音频里的节奏敲鼓，第三秒切近景”。托管的 Context-IR 解析主体指代、素材之间的对应关系、镜头时间和声音要求，将这些信息写成一段 Base 可消费的结构化文本。官方案例中的 `integrated_multimodal_description` 描述镜头与动作，`overall_soundscape` 描述环境声，`non_diegetic_music` 描述配乐。不同任务可以出现不同段落。返回的 `task.content.prompt` 是字符串；原图、原视频与原音频还要由调用方按角色传给下一阶段。Base 里的 Qwen 则在本地把这段文字与视觉素材编码成张量，两者的产物不同。[Context-IR 接口][ir-api] · [三类任务的实际 IR 输出][overview] · [文本编码阶段][text-stage]

### 2. 三条常见调用路径

| 目的 | 提交与轮询 | 阶段之间传什么 |
|---|---|---|
| 全云端生成 | `POST /v2/video_generation`，指定 `model=MiniMax-H3`、`content`、时长、比例、`resolution`。拿到 `task_id` 后轮询 `GET /v2/query/video_generation/{task_id}` | 选 2K 时由平台编排。任务成功后从 `task.content.url` 下载 |
| 本地 Base | `POST /v1/videos` 返回 `id`，轮询 `GET /v1/videos/{id}` 至 `completed`，再取 `GET /v1/videos/{id}/content` | 输入是 `task/prompt/conditions/target`，输出是本地生成的带声 MP4 |
| 官方分段复现 2K | 云端 `POST /v2/h3_context_ir` → 本地 Base → 云端 `POST /v2/video_regeneration`。两次云端任务各自用其 `task_id` 轮询同一查询接口 | 先取 `task.content.prompt`，交给本地 Base；再把扩写词、对应原始素材和 Base MP4 一起交给再生成服务 |

注意两套状态名和 ID 的作用域。云端成功状态为 `succeeded`，排队或运行中需继续轮询；本地以 `completed` 标识可下载。官方示例 shell 里显示的一次状态查询仅是一次取样，任务仍在运行时应等待，再检查终态。云端凭据只用于 MiniMax 服务。[创建][create-api] · [查询][query-api] · [再生成][regen-api] · [本地请求脚本][fl-script]

### 3. 同一个素材在两个接口里的写法

| 用途 | MiniMax 云端 `content[]` | 本地 SGLang `conditions[]` |
|---|---|---|
| 文本 | `{"type":"text","text":"…"}` | 顶层 `prompt` |
| 首帧／尾帧 | `image_url`，角色 `first_frame`／`last_frame` | `{"type":"image","uri":"…","role":"keyframe","frame_index":0}` 或 `-1` |
| 独立参考素材 | `image_url`／`video_url`／`audio_url` 及相应参考角色 | `image`／`video`／`audio`，角色 `reference`；编号按各模态出现顺序从 1 起 |
| Base 草稿 | 再生成请求中的 `video_url`，角色 `base_video` | 本地 Base 的输出文件 |

云端 Context-IR 的首尾帧模式与通用参考模式按其接口规则选择。上游 SGLang 还支持在一个 `ref2va` 请求中混合有序首尾帧和至少一份通用参考，使用时应按实际入口组装请求。仅有本地路径的素材可交给能读取该路径的 SGLang 服务；云端再生成示例把草稿编码为 MP4 Data URL，也支持传可访问的视频 URL。符合平台条件的云端 768p 任务还可以通过 `source_task_id` 指定源，适用条件见再生成接口。[云端素材契约][ir-api] · [本地任务契约][profiles] · [I2VA 再生成请求][regen-script] · [云端源任务条件][regen-api]

### 4. H3-Regenerate-2K 用了什么信息

768p 草稿已经确定了人物的运动、镜头构图和场景变化；原始上下文保留了低分辨率草稿可能丢失的身份特征、纹理或小字。MiniMax 将两者作为上下文交回 H3 再生成。分段结果有利于定位问题：若草稿已经认错角色，可先检查 IR、素材顺序和 Base；若草稿运动正确而成片丢失商标，应对照再生成请求中是否带回原始参考图。官方公开了机制、请求与样例成片。托管模型的内部采样步数、噪声轨迹及音轨具体处理方式没有随这些资料披露。[官方模型架构][overview] · [I2VA 的实际提交字段][regen-script] · [Ref2VA 的实际再生成请求][ref-regen-script]

<a id="base"></a>

## 二、H3-Base 的任务路由、权重和阶段

| 本地任务 | 分区 | 条件如何约束生成 | 音频从哪里来 |
|---|---|---|---|
| `t2va` | `FL2VA/` | 纯文本，`conditions=[]`。描述场景、动作、台词、环境音 | 从目标音频噪声联合生成 |
| `fl2va` | `FL2VA/` | 一张首帧、一张尾帧或首尾各一张。有效索引组合为 `[0]`、`[-1]`、`[0,-1]`，每张图锚在目标时间轴的相应端点 | 在关键帧和文本条件下联合生成 |
| `ref2va` | `Ref2VA/` | 参考图提供外观，视频可提供运动和原声，音频可提供音色或节奏。视频转视频也使用此任务 | 参考音频成为条件；目标立体声有自己的噪声和输出行 |

官方发布规格为目标 4–15 秒、24 fps、32 kHz 立体声，Base 的推荐名义短边为 768。全参考模式最多 9 张图、3 段视频、3 段音频，混合文件合计最多 12 个。视频和音频单段各为 2–15 秒，两类分别合计最多 15 秒。这是产品素材规格；服务端实际接纳字段和校验行为可在对应版本的任务表中查到。[官方输入规格][release] · [SGLang 任务表][profiles] · [本地请求校验][validation]

### 1. 服务启动时装入的组件

| 子目录／模块 | 一次请求中的职责 | 关键接口或配置 |
|---|---|---|
| `processor/`、`tokenizer/` | 准备视觉网格、文本 ID、占位符和 H3 专用 token（如 `<d>`） | `Qwen3VLProcessor`、随权重发布的 tokenizer |
| `text_encoder/` | 提取文本、图像、视频语义。Qwen3-VL-32B 的发布配置有 64 个语言层，H3 取第 50 层状态，上游实现按这层截断 | 逐位置产生 5120 维特征 |
| `video_vae/` | 将视觉条件压缩为空间／时间 latent；采样结束把目标视频 latent 还原为帧 | 因果视觉 VAE，24 通道，逐通道归一化统计 |
| `audio_vae/` | 参考波形到 latent，以及目标 latent 到波形；两声道独立处理，共享权重 | 每声道 32 维、40 Hz，解码目标 32 kHz |
| `transformer/` | 单流 H3-Omni-Transformer，在一个前向中给出视频、音频预测 | 两个分区拥有各自的 DiT；权重已经过 CFG 蒸馏 |
| 分区 `model_index.json` | 声明上述组件、合法任务及视频／音频的 sigma shift | 此原始格式的 `scheduler` 是 `null`，SGLang 专用 stage 构建时间表 |

启动时给根模型 ID 和 `--model-variant`，流水线映射到正确的分区。上游还支持 `fl2va+ref2va`：共享 Qwen、两套 VAE、processor 和 tokenizer 各装一份，另装一个 `transformer_2` 供 Ref2VA 请求使用。同一条请求只走选定的 DiT。仓库中另有 Diffusers 格式的组件布局，定位配置时应先看所用框架和分区的索引。[分区索引][flindex] · [Ref2VA 索引][refindex] · [Qwen 模型配置][qwen-config] · [上游取层配置][enc-config] · [分区加载][pipeline]

### 2. 一次本地请求的真实顺序

| 顺序 | 主要源码对象 | 交给下游的内容 |
|---|---|---|
| ① 接入与入队准备 | 视频 API、`MiniMaxH3VideoModelAdapter`、`prequeue` | 规范化请求，解析素材、探测媒体事实，确定目标画布与时间轴，冻结 `MiniMaxH3ResolvedPlan` |
| ② 请求与分区检查 | `InputValidationStage`、`MiniMaxH3PartitionAdmissionStage` | 确认请求可由当前权重处理 |
| ③ 语义编码 | `MiniMaxH3TextEncodingStage` | 正条件 Qwen hidden states、有效长度、各位置类型 |
| ④ 视觉／音频条件编码 | `MiniMaxH3VisualEncodingStage` → `MiniMaxH3AudioEncodingStage` | 关键帧、参考素材的 latent 行及形状。纯文本请求没有外部媒体行 |
| ⑤ 目标噪声 | `MiniMaxH3LatentPreparationStage` | 待生成视频行与音频行、原始 latent 形状 |
| ⑥ 时间表 | `MiniMaxH3TimestepPreparationStage` | 分别供视频和音频使用的两组 sigma |
| ⑦ 联合去噪 | `MiniMaxH3DenoisingStage` → `minimax_h3_denoise_loop` | 组装 packed sequence，每步更新目标，最后还原两类目标 latent |
| ⑧ 解码与交付 | `MiniMaxH3DecodingStage`、视频 API | VAE 输出帧和波形，写 MP4，核验媒体流并发布任务结果 |

阶段顺序由 `MiniMaxH3Pipeline.create_pipeline_stages` 显式注册。入队前探测使服务可以在 GPU 开始采样之前解决诸如“尾帧究竟是第几帧”“素材是否有音轨”的问题。`Req.extra` 中的 H3 专用状态和 `batch.latents/audio_latents` 连接各阶段，后者的形状会随阶段改变。[视频 API][video-api] · [入队准备][prequeue] · [阶段注册][pipeline] · [中间状态键][constants]

<a id="shapes"></a>

## 三、先算对画布、帧数和序列长度

**空间。** 设请求指定短边为 E，宽高比为 r。先按 r 把短边设为 E。如果面积超过 `768 × 1344` 的软上限，两轴同时乘以 `sqrt(面积上限 / 当前面积)`，然后分别舍入到最近的 32 像素倍数。这个顺序解释了为何名义 768p、16:9 解为 **1344 × 768**，也解释了极宽比例下短边可能小于 768。显式比例走目标画布解析；`auto` 时纯文本与全参考默认取 16:9，首尾帧任务优先采用首帧的显示比例，仅传尾帧则采用尾帧。参考图本身可以有另一套几何形状。[画布算法][plan] · [自动比例策略][profiles] · [素材探测][prequeue]

**时间。** 设目标秒数为 d。SGLang 先求 `q = round(24d)`，再向上对齐到 `F = q + ((5 − q) mod 17) = 17n + 5` 帧。视频 latent 时间长度为 `Tv = 5n + 2`，每声道音频 latent 长度为 `Ta = round(40 × F / 24)`。模型的视觉 VAE 名义时间压缩率为 4，实际片段采用 17 帧窗口和边界处理，完整输出应按这套整数契约推算。音频使用**对齐后的**视频时长。未指定目标时长的特定参考音频请求，可以在入队时从符合条件的单一音频源探测时长并做同样的对齐。[时间公式][time] · [时长解析][plan] · [音频时长回填][prequeue] · [VAE 配置][v-config]

| 请求时长 | 名义帧数 | 实际视频帧 F | 画面时长 F/24 | Tv | 每声道 Ta |
|---:|---:|---:|---:|---:|---:|
| 4 秒 | 96 | 107 | 4.4583 秒 | 32 | 178 |
| 5 秒 | 120 | 124 | 5.1667 秒 | 37 | 207 |
| 10 秒 | 240 | 243 | 10.1250 秒 | 72 | 405 |
| 15 秒 | 360 | 362 | 15.0833 秒 | 107 | 603 |

**贯穿算例：一条 5 秒、16:9、768p、单样本 T2VA 请求。** 下表用 `[B,C,T,H,W]` 表示视频张量，用 `L` 表示 tokenizer 实际交给 Qwen 的位置数。宽高在画布列按“宽 × 高”书写，张量内则按“高、宽”排列。[噪声初始化][latent] · [patchify 与音频还原][tokens] · [序列布局][pack]

| 所处阶段 | 形状或行数 | 计算 |
|---|---|---|
| 目标画布 | 1344 × 768，124 帧 | 5 秒目标经空间和时间对齐 |
| 原始视频 latent | `[1,24,37,48,84]` | 视觉 VAE 的空间压缩率为 16 |
| 每个 latent 时间位置 | 24 × 42 = 1008 行 | 进一步按 `[1,2,2]` patchify，像素到 DiT 网格的有效空间步幅为 32 |
| 目标视频输入 DiT | `[37296,96]` | 37 × 1008 行，每行有 24 × 2 × 2 个值 |
| 目标音频输入 DiT | `[414,32]` | 左右各 207 行，各 32 个值 |
| 条件语义 | `[L,5120]` | 纯文本时 L 随提示词变化；带图视频时还包括视觉占位位置 |
| 实际有效序列 | `L + 37710` 行 | 语义 + 414 行目标声音 + 37296 行目标视频 |
| 分配的 packed 长度 | `64 × ceil((L + 37710)/64)` | 若假设 L=128，有效 37838 行，对齐后 37888 行 |

相同画布的 FL2VA 每加一张关键帧，会多出 **1008 行视觉 VAE 条件**，并另行改变 Qwen 的 L。Ref2VA 的参考图／视频按各自的网格增加行数。估算显存和全注意力开销时，目标像素、时长、参考素材、文本长度都要纳入。[打包实现][pack] · [关键帧呈现][presentation]

<a id="encoding"></a>

## 四、同一份素材如何变成语义条件和重建条件

| 输入 | H3-Encoder（Qwen）看到什么 | 视觉 VAE 看到什么 | 音频 VAE 看到什么 |
|---|---|---|---|
| 文本 | prompt 的 token | — | — |
| 首尾帧／参考图 | 像素所对应的视觉 token，以及类似 `<Picture 1>` 的标号 | 同一份准备好的图像，编码为可供 DiT 使用的空间 latent | — |
| 参考视频 | 抽帧后的视觉信息，附时间标签和素材编号 | 变换后的连续 RGB 帧，保留更细的时空信息 | 有原声时，按素材路由提取音轨 |
| 独立参考音频 | 音频素材的编号、文字中对它的指代 | — | 实际波形，转成两声道参考 latent |

因此参考图有两条信息路径：Qwen 提供“画面是什么、指令指向谁”，VAE 提供位置和纹理条件；音频内容则经音频 VAE 进入联合序列。只把 `<Audio 1>` 写进 prompt、漏传对应文件，会丢掉声音条件。[官方架构][release] · [多模态提示构造][presentation] · [参考素材编码][ref-encode]

### 1. Qwen 语义路径

1. T2VA 对原始 prompt 做分词，不额外套通用聊天模板。FL2VA 按素材顺序插入图片标号、视觉起止标记和相应数量的视觉占位，再接 prompt。每张图的占位数由 processor 的 `image_grid_thw` 和空间 merge 大小算出。
2. Ref2VA 按原始素材顺序建立呈现，分别为同一模态的素材编号。视频从准备好的 24 fps 帧序列按步长 12 抽为 2 fps；Qwen 的时间 patch 为 2，末尾必要时重复最后一个时间戳，用一对帧的平均时间构造时间标签。独立音频在这条路上只有标签。
3. `encode_ids` 处理文本和视觉输入，对于视觉网格准备 Qwen 的多模态位置 ID。保留第 50 层逐位置特征，标准 Base 得到 `[L,5120]` 的 BF16 正条件和标签。随后 DiT 可将这份请求内静态的条件投影并精炼一次，供多步去噪复用。

“文本长度”在代码里常表示整段 Qwen 呈现的长度，带参考图时包含视觉位置；它与视觉 VAE 另外生成的 patch 行数分别计算。排查位置错位应同时检查这两组长度。[构造 token][presentation] · [文本 stage][text-stage] · [Qwen 前向][encoder] · [视频抽帧][ref-encode] · [条件精炼][dit]

### 2. 视觉条件路径

- **首尾帧。** 先解决目标画布，然后 Qwen 和视觉 VAE 复用准备好的图。此版 Base 的 `keyframe_fit="stretch"` 将第一份关键帧缩放到目标画布，后续关键帧按覆盖画布再裁剪处理。源图的 `frame_index=-1` 在计划中同时保留“尾帧”语义并映射到实际像素帧 `F-1`。在 124 帧的例子中是 123。
- **参考图片。** 保留显示比例，经缩放和最近 32 倍数对齐，独立于目标画布。此版 `reference_resize_mode=max` 默认只缩小短边超过 2048 的图；`diffusers` 把短边缩放到 2048，包括小图放大；`match` 以目标面积为上限缩小。更换该参数会同时改变参考条件、序列长度和计算量。
- **参考视频。** 从素材起点按目标帧率解码、得到变换后的 RGB 帧。Qwen 从这份结果抽帧，视频 VAE 用连续帧编码。视频 VAE 按窗口和边界处理压缩时间，参考视频保留自身的 latent 长度和空间网格。
- **统一生成视觉行。** Base 的关键帧及视觉参考编码从对角高斯后验采样，作用域内固定 seed 42；按权重的每通道统计量做 `(z − mean) / std`，用 `[1,2,2]` patchify 成每行 96 维的条件。这里的固定 seed 与用户指定的生成 seed 分工不同。

[画布与关键帧准备][canvas] · [关键帧后验采样][keyframe] · [参考图片／视频编码][ref-encode] · [视觉 stage][visual-stage] · [Base 流水线配置][pipe-config]

### 3. 音频条件路径

音频 stage 只处理路由到它的素材。对普通参考视频，先根据探测结果判断是否有音轨；有声时可将同一素材同时用于运动和声音。独立音频规整为立体声，视频原声路径先提取双声道 PCM，再按需要重采样到 32 kHz。两声道共享编码器，按编码器、可选 `pre_block`、`mean_proj` 取后验均值，得到每声道的 32 维 latent。随后用音频 VAE 自己的均值与标准差归一化，按**先左声道所有时间，再右声道所有时间**展成 `[2 × Ta_ref,32]`。参考声音行与目标声音行有独立的位置和更新标志。[音频 stage][audio-stage] · [波形读入、重采样和编码][ref-encode] · [音频权重配置][a-config]

### 4. 目标初始化与条件强度

视频生成器用请求 seed 在 CPU 上以 FP32 抽取原始 `[1,24,Tv,H/16,W/16]` 高斯噪声，再做 patchify。音频使用**重新以同一个 seed 初始化的独立生成器**，直接抽 `[2Ta,32]`。因此，“在一根随机数流中抽完视频再抽音频”和“先生成相同形状的 packed 噪声再 reshape”均会改变基准结果。多输出请求的标量 seed 按 `seed + output_index` 展开。[初始化实现][latent] · [多输出约定][cookbook]

条件噪声在进入去噪循环前物化一次。对干净参考行 c、噪声 ε 和条件时间 τ，使用 `τc + (1−τ)ε`。标准路径默认视觉 τ 为 0.999，参考音频 τ 为 1.0；1.0 表示保留干净条件。行值和传给 DiT 的条件时间都要一致。参考行在后续步骤充当固定锚点；“固定”指其输入 latent 保持不变，联合注意力块仍会计算与这些位置有关的隐藏状态。[条件噪声实现][cond-noise] · [默认值与步间状态][loop] · [调用位置][denoise-stage]

<a id="packing"></a>

## 五、怎样把多种模态放进一条序列

H3 的单流指各类 token 共享 Transformer 主干。输入端仍保留各模态的原始宽度和索引。代码分别持有视频行、音频行、语义嵌入，再通过位置索引将它们投影、写入统一的 5376 维工作空间。下图给出一次前向的**逻辑行顺序**。[序列构造][pack] · [DiT 嵌入与前向][dit]

```text
T2VA   [Qwen 语义] [目标音频 L,R] [目标视频] [padding]
FL2VA  [Qwen 语义] [首帧和/或尾帧条件] [目标音频 L,R] [目标视频] [padding]
Ref2VA [Qwen 语义] [可选关键帧] [按请求顺序排列的参考素材块 …]
       [目标音频 L,R] [目标视频] [padding]

一个有声音的参考视频块  = [该参考的音频行] [该参考的视频行]
一个独立音频参考块      = [该参考的左声道行] [该参考的右声道行]
```

| 结构 | 用途 |
|---|---|
| `text_pos / img_pos / audio_pos` | 从各自的紧凑数组映射到整条序列；`img_pos` 涵盖视觉条件和目标视频 |
| `update_mask / audio_update_mask` | 区分固定锚点与本步要积分更新的目标；对每个模态，条件位于其行数组前部，目标为连续后缀 |
| `token_tags` | 标出视觉、文本、音频与 padding；带视觉输入的 Qwen 呈现还会提供细分标签 |
| `img_position_ids` | 名字带 img，但描述全序列每一行的 `(t,h,w)` |
| `cu_seqlens` | 例如 `[0,used,padded]`，把有效区与补齐区分开；常规布局按 64 行对齐 |

**三维位置的含义。** 文本位置沿第一轴顺序递增；目标视频每个 latent 时间面有一张高宽网格，视觉空间坐标按形状归一化。时间网格每五个 latent 位置使用像素帧跨度 `(1,4,4,4,4)`，再乘 `5/3 = 40/24` 对齐到声音的时间尺度。左、右声道在相同时刻使用相同时间值，并用不同空间坐标区分。关键帧共享目标的空间网格，锚在首或尾的时间位置。Ref2VA 会为独立参考分配自己的时间区间，有声视频的画面和原声共享时间起点，游标按两者中较长的跨度前移。这些坐标说明模型如何区分“借用参考视频的动作”与“把这张图作为输出末帧”。[坐标构造与各形态的打包][pack]

<a id="sampling"></a>

## 六、一次 DiT 前向与整条采样轨迹

### 1. 一次前向的数据流

标准 H3-Omni-Transformer 是约 33B 参数的稠密单流模型，官方估计约 13B 参数属于 AdaLN 相关分支。注意力与 FFN 跨模态共享；输入／输出投影和时间调制保留模态差异。两个任务分区的公开 DiT 配置均给出 50 个主块、2 个 token refiner 块、隐藏宽度 5376、56 个注意力头、每头 128 维、FFN 中间宽度 14336。注意力内部宽度 `56 × 128 = 7168`，主残差流仍为 5376 维。[官方架构][release] · [FL2VA DiT 配置][dit-config] · [Ref2VA DiT 配置][ref-dit-config] · [模型实现][dit]

1. 将 96 维视觉行、32 维声音行分别投影，语义经 `condition_proj` 和两层 token refiner。按各模态的行索引写入 packed hidden states。静态语义可预先精炼。
2. 为行分配当前时间。目标视频取当前视频时间，目标声音取当前音频时间，图像／视频参考和音频参考用各自的固定条件时间。普通文本及补齐位置沿用当前视频时间。实现会把步内重复的时间值去重，再建立行到调制参数的映射。
3. 每个主块根据时间和模态计算 AdaLN 的 scale、shift、gate，执行归一化和调制、Q/K/V 投影、Q/K 归一化与三维 RoPE、联合自注意力、门控残差，然后执行调制后的 FFN 和残差更新。三轴各 16 个频率，旋转每头 128 维中的 96 维。标准全注意力下同一步的目标画面和声音可以相互提供上下文。
4. 最终层归一化、调制并通过模态输出头预测目标视频和声音的速度。取出要更新的行并回到 FP32 状态。经多层混合后的语义／参考隐藏状态用于本次预测，采样器维护的是目标 latent。

这些步骤分别对应 `MiniMaxH3DiTModel._embed`、`MiniMaxH3DenoiseBranch._expand_step_timesteps`、`MiniMaxH3DiTBlock.forward`、`MiniMaxH3FinalLayer.forward`。[模型前向][dit] · [步内时间与行索引][loop]

### 2. 为什么有两套 sigma，却只做一次联合前向

标准视频权重已经完成 CFG 蒸馏。本地 Base 默认 `guidance_scale=1`，每步只有一个正向条件分支，没有独立负提示词前向。默认 `num_inference_steps=50`。本文固定的上游版本中，N 步使用包含末端 0 的 N+1 个网格点，在正常无跳步的参考路径上做 N 次联合预测。较早的 SGLang 版本有按网格点数计数的语义，跨实现复现应同时记录 sigma 序列和实际前向次数。[采样参数][sample] · [步数版本说明][cookbook] · [时间表][time]

设 `u_i = 1 − i/N`，一步的两种噪声强度来自同一个基础刻度，分别应用 `σ_s(u) = s·u / (1+(s−1)·u)`。视频默认 s=12，音频默认 s=3。请求显式 shift 优先，其次查分区配置，再回退到任务默认。DiT 接收时间为 `t=1−σ`。举例，基础刻度到 0.5 时，视频 σ 为 12/13 ≈ 0.9231，音频 σ 为 3/4 = 0.75；两者占同一前向的不同位置，使用各自的调制和步长。[分区默认值][flindex] · [时间表构建与优先级][schedule] · [时间函数][time]

下面是标准 Base 的等价数学伪代码。视频和音频各执行一次相同形式的状态更新，参考行始终可被注意力读取。

```text
对 i 从 0 到 N-1：
    取两种模态各自的 σ[i]、σ[i+1] 以及 t[i] = 1 - σ[i]
    v_video, v_audio = DiT(正条件、固定参考、目标视频、目标声音、位置、各行时间)
    对每个模态 m：
        x     = 该模态的目标行
        x0    = x + σ_m[i] * v_m
        r     = σ_m[i+1] / σ_m[i]
        x新   = r * x + (1-r) * x0
        将 x新 写回该模态的目标行
```

代数上这一步等价于 `x新 = x + (σ[i]−σ[i+1])v`，末步 σ 的下一点为 0，输出即该步估计的 x0。位级对齐要沿用源码的 FP32 运算顺序。固定条件的输入、RoPE、行索引与可复用的调制信息可在多步间保留；标准完整基准中的目标预测随步更新。另行训练的 Turbo、FastH3、Pika、PDD 等有各自的步数、网格或更新规则，不能仅依据它们的步数推断官方 Base 的轨迹。[实际更新函数与循环][loop] · [分支选择][denoise-stage] · [版本和衍生模型说明][cookbook]

<a id="decode"></a>

## 七、从最终 latent 到音画对齐的 MP4

1. **拆回两种 latent。** 去掉固定参考行和 padding，视频把每行 96 个值反向拆成 `[24,1,2,2]` patch，恢复 `[1,24,Tv,H/16,W/16]`。音频把 `[2Ta,32]` 按声道分组、转置为 `[2,32,Ta]`。两边各自用随权重发布的统计量反归一化 `z_raw = z_norm × std + mean`。[拆包工具][tokens] · [去噪输出][denoise-stage] · [解码 stage][decode-stage]
2. **视频。** 视觉 VAE 将 latent 解码为时空帧。发布配置使用 17 帧 clip、token drop 3，并提供空间 tiling 配置；实现可在多卡上分担 tile。后处理恢复像素表示、统一为 `[B,C,F,H,W]`，按已解析画布裁掉底部／右侧可能出现的 tile 填充。Base 配置默认视觉 VAE 权重常驻精度为 FP32，解码允许 FP16 autocast。[视觉配置][v-config] · [流水线精度][pipe-config] · [帧后处理][decode-stage]
3. **声音。** 音频 VAE 对左右声道共享解码器，返回 `[2,1,采样数]`，输出层交换轴为 `[1,2,采样数]`，把第一个维度交给通用代码作为样本批次。音频端以单个 hop 表示 800 个波形采样（32000/40）。以 5 秒请求为例，207 个 hop 对应 165600 个采样，而 124 帧画面的理论长度是约 165333 个采样。Base 默认保留解码波形，部分衍生配置会裁到视频时长。[音频配置][a-config] · [音频 decode 与 trim][decode-stage] · [Base 默认值][pipe-config]
4. **封装与校验。** 输出层把视频和音轨写入同一 MP4。该上游适配器核对一条视频流、一条音频流、实际宽高、实际帧数、24 fps、32000 Hz、双声道和正时长，音画时长偏差容限为 0.25 秒。只有已完成并可下载的本地 job 才能通过 content 端点取文件。设备和配置允许时音频解码可与其他卡的视频 tile 解码重叠，最后仍需汇合才能交付文件。[媒体校验][adapter] · [音视频解码调度][decode-stage] · [HTTP 交付][video-api]

<a id="repro"></a>

## 八、如何复现一条路径并定位偏差

### 1. 在支持 H3 的上游 SGLang 提交中调用 Base

下面沿用上游的 4×H200 常驻配置，选用 FL2VA 权重。请求固定 5 秒、16:9、50 步和 seed，对应第三节的算例。`quality=exact` 便于与同版本参考路径比较。若要发送 `ref2va`，按部署配方切换到参考分区或双分区服务。不同硬件的权重分布、显存需求和支持后端见上游部署表。[部署配方][cookbook] · [模型权重][flindex]

```bash
sglang serve \
  --model-path MiniMaxAI/MiniMax-H3 --model-variant fl2va \
  --num-gpus 4 --ulysses-degree 4 --encoder-parallel auto \
  --performance-mode speed --port 30010
```

服务就绪后，在另一终端执行下例。下载前检查任务终态，最后核对 MP4 的实际轨道。

```bash
set -eu
endpoint=http://127.0.0.1:30010
job_id=$(curl -fsS "$endpoint/v1/videos" -H 'Content-Type: application/json' -d '{
  "task": "t2va",
  "prompt": "固定中景。鼓手抬手，敲两下小鼓，每次落槌都有清晰的鼓声，背景安静。",
  "conditions": [],
  "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5},
  "num_inference_steps": 50, "flow_shift": 12, "audio_flow_shift": 3,
  "quality": "exact", "seed": 1101
}' | jq -er '.id')

while true; do
  job=$(curl -fsS "$endpoint/v1/videos/$job_id")
  case "$(printf '%s' "$job" | jq -er '.status')" in
    completed) break ;;
    queued|in_progress|running) sleep 5 ;;
    *) printf '%s\n' "$job" >&2; exit 1 ;;
  esac
done
curl -fsSL "$endpoint/v1/videos/$job_id/content" -o h3-base.mp4
ffprobe -v error -show_entries \
  stream=codec_type,width,height,avg_frame_rate,nb_frames,channels,sample_rate,duration \
  -of json h3-base.mp4
```

本例的预期结构为 1344 × 768、124 帧、24 fps 和一轨 32 kHz 立体声。固定 seed 有助于追踪偏差；若要逐数值对齐，还要固定权重版本、提示词、素材、预处理方式、精度、后端和采样网格。FL2VA 可以用首帧与尾帧组合验证时间位置，Ref2VA 可以用“有原声的视频 + 一段独立音频”验证两份音频条件能否按顺序进入同一序列。官方有这两类请求的完整媒体示例。[首尾帧示例][fl-script] · [混合参考示例][ref-script] · [HTTP 产物校验][adapter]

### 2. 性能数据应按哪个阶段理解

- **Qwen 和参考编码**主要在请求开头执行一次。参考视频同时影响 Qwen 抽帧、视觉 VAE 编码和可能的原声音频编码。相同提示与条件的多输出请求可复用部分编码结果，每个输出仍需自己的噪声、去噪和解码。
- **DiT** 是多步重复部分。全注意力的配对数近似随有效 token 数平方增长；扩长视频或增加高分辨率参考，会放大每一步的开销。Ulysses 按序列并行并在注意力中交换分片，TP 切分层内权重和矩阵运算，二者解决的显存与通信问题不同。单卡、四卡、跨机结果应注明拓扑。
- **AdaLN 缓存**利用“相同模型、时间和模态对应相同调制输出”的性质，可以预计算或按计划重建并复用。它与跨步骤复用模型残差的 Cache-DiT 作用不同。前者可保留精确调制，后者会改变近似路径。标准参考可选 `quality=exact`；默认 `lossless` 含融合优化。涉及稀疏注意力、量化、Turbo 权重或近似缓存时，还应记录具体版本与设置。
- **解码与交付**包含视频 VAE 的窗口／tile、音频 VAE、MP4 封装和媒体校验。把“每个 DiT step 的时间”“Base 单次请求耗时”“含云端轮询的完整 2K 时间”分别记录，才能判断瓶颈。

[上游并行、缓存、质量级别与测量配置][cookbook] · [DiT 实现][dit] · [解码调度][decode-stage]

### 3. 对照源码的排查顺序

| 现象 | 第一处应比对的中间量 | 下一处源码 |
|---|---|---|
| 调用即报分区或参数错误 | `task`、`--model-variant`、角色、关键帧顺序、`target`。该 Base API 会拒绝显式负提示或外加 CFG 参数 | [任务表][profiles]、[适配器][adapter]、[接纳测试][test-admit] |
| 画布、末帧或时长不符 | 返回宽高与帧数、真实素材显示比例、`auto` 的来源、`-1 → F−1`、是否按 17n+5 对齐 | [计划][plan]、[入队探测][prequeue] |
| 角色、动作或声音引用错位 | IR 对哪个素材编号作了什么要求、`conditions` 的原始顺序、素材角色、视频是否有原声、Qwen 呈现与 VAE 拿到的素材是否一致 | [提示构造][presentation]、[参考编码][ref-encode] |
| 同 seed，第一步已经不同 | 模型／分区、Qwen 层和 tokenizer、视觉后验 seed、两份初始噪声、条件增强参数、第一步 packed 索引与 RoPE | [关键帧编码][keyframe]、[噪声][latent]、[打包测试][test-pack] |
| 第一步相同，后续逐渐分叉 | 两种 shift、网格端点、实际 NFE、速度符号、条件 mask、算子精度、是否开启近似缓存 | [步进实现][loop]、[去噪测试][test-loop] |
| latent 对齐，MP4 视觉或声音不同 | 两套 VAE 的 mean/std、视频解码精度与画布裁剪、音频 channel-major 顺序、采样率、封装前后时长 | [解码][decode-stage]、[音频解码顺序测试][test-audio]、[媒体校验测试][test-output] |
| 本地 768p 正确，云端 2K 内容变了 | 记录相同草稿的实际文件、扩写后的完整 prompt、原始参考的角色和 URL、再生成任务 ID | [官方再生成接口][regen-api]、[请求示例][regen-script] |

<a id="open-2k"></a>

## 附录：SwiftVR 资料中的 Open-H3-Regenerate-2K

相邻 SwiftVR 工作区有一份题为 *Open-H3-Regenerate-2K: High-Resolution Video Refinement with Few-Step Diffusion* 的 HTML。其作者为 NVIDIA/NVlabs 项目团队。这是一条独立开放实现，适合研究如何在本地把草稿细化到 2K。下面的 LoRA、起始噪声和步数均属于该项目。MiniMax 托管 Regenerate-2K 的公开边界见第一节。[NVlabs 研究博客][nv] · [开放源码][nv-code] · [MiniMax 官方再生成接口][regen-api]

| 阶段 | NVlabs 初版 | NVlabs 后续 IC（in-context）版 |
|---|---|---|
| 草稿与条件 | 使用已有低分辨率潜变量，或先用 H3 VAE 编码草稿视频。3D 卷积放大器提高 latent 空间分辨率，保留时间轴和通道 | 另将干净草稿 latent 作为 Ref2VA 的参考前缀；Qwen 接收原始提示与草稿画面 |
| 去噪起点 | 放大后的 latent 与高斯噪声混合。默认三步配方约为 σ=0.909 → 0.857 → 0.667 → 0 | up3 默认从放大 latent、σ=0.835 起步。up4 用四步，hf8 从纯噪声走八步 |
| 约束如何持续 | 基于 FL2VA 的精炼器用草稿初始化，经 LoRA 适配的 DiT 在高分辨率 latent 上作少步更新 | 基于 Ref2VA 的 IC LoRA 使每一步都能读取保留的草稿参考；目标行随采样更新 |
| 输出 | 末端经视觉 VAE 解码。作者公开比较了标准与加速 VAE 方案 | 按方案选择解码器，沿用草稿的音轨 |

作者对**初版**报告了单 B200、5 秒、2K 的热运行结果：latent 放大、三步精炼、VAE 解码合计从 87.26 秒降到 22.45 秒。该计时排除了草稿生成、模型加载、文本编码和 MP4 写出，不能用来估算上文整条云端业务请求。若阅读重点是视频超分，可从该项目的 latent 放大和 IC 参考前缀读起；若要追踪 MiniMax H3 如何从零生成带声音的草稿，入口仍是本文第二至七节。[作者方法与分项实验][nv] · [开放推理实现][nv-code]

[overview]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/README.md#full-2k-workflow
[flindex]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/model_index.json
[refindex]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/Ref2VA/model_index.json
[qwen-config]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/text_encoder/config.json
[dit-config]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/transformer/config.json
[ref-dit-config]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/Ref2VA/transformer/config.json
[v-config]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/video_vae/config.json
[a-config]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/audio_vae/config.json
[fl-script]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/scripts/readme/reproducible-768p-fl2va-request.sh
[ref-script]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/scripts/readme/reproducible-768p-ref2va-request.sh
[regen-script]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/scripts/readme/full-2k-i2va-h3-regenerate-2k.sh
[ref-regen-script]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/scripts/readme/full-2k-ref2va-reference-2k-result-by-directly-calling-open-platform-api.sh
[pipeline]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py
[video-api]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/entrypoints/openai/video_api.py
[enc-config]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/configs/models/encoders/minimax_h3_qwen3vl.py
[pipe-config]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/configs/pipeline_configs/minimax_h3.py
[encoder]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/encoders/minimax_h3_qwen3vl.py
[dit]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py
[sample]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/configs/sample/minimax_h3.py
[test-admit]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/test/unit/test_minimax_h3_admission.py
[test-pack]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/test/unit/test_minimax_h3_packed_sequence.py
[test-loop]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/test/unit/test_minimax_h3_denoise_loop.py
[test-audio]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/test/unit/test_minimax_h3_audio_decode_order.py
[test-output]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/test/unit/test_minimax_h3_output_validation.py
[cookbook]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx
[profiles]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/task_profiles.py
[validation]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/request_validation.py
[text-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/text_encoding.py
[prequeue]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/prequeue.py
[constants]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/constants.py
[plan]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/resolved_plan.py
[time]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/time_request.py
[latent]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/latent_preparation.py
[tokens]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_tokens.py
[pack]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py
[presentation]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/presentation.py
[ref-encode]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/reference_encoding.py
[canvas]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/canvas.py
[keyframe]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/keyframe_encoding.py
[visual-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/visual_encoding.py
[audio-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/audio_encoding.py
[cond-noise]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/condition_noise.py
[loop]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py
[denoise-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/denoising.py
[schedule]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/timestep_preparation.py
[decode-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/decoding.py
[adapter]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/video_adapter.py
[release]: https://www.minimax.io/news/minimax-h3-open-source
[image-release]: https://www.minimax.io/blog/minimax-h3-image
[nv]: https://nvlabs.github.io/Sana/Open-H3-Regenerate-2K/
[nv-code]: https://github.com/NVlabs/Sana/tree/sol-engine/models/Open-H3-Regenerate-2K
[ir-api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-h3-context-ir
[create-api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-create
[query-api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-query
[regen-api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-regeneration
