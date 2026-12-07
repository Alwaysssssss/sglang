# MiniMax H3 与 H3-Base：一段视频是怎样生成的

`MiniMax-H3` 是用户可以调用的音视频模型名；其中可在本地加载的生成阶段叫 H3-Base。它接收提示词和可选素材，一次采样同时产生视频 latent 和立体声音频 latent。在线完整 2K 路径还会先理解输入、再精炼草稿。这两个托管阶段各自的输入输出可在 [Context-IR](context-ir.md) 与 [Regenerate-2K](regenerate-2k.md) 中查阅。[官方架构][release] · [原始权重索引][flindex]

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![视频请求与双模态成片](architecture/01-video-base.svg)](architecture/01-video-base.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| 视频请求与双模态成片 | [SVG](architecture/01-video-base.svg) | [Excalidraw](architecture/01-video-base.excalidraw) |
| 首尾帧与有序多模态参考 | [SVG](architecture/02-video-conditions.svg) | [Excalidraw](architecture/02-video-conditions.excalidraw) |
| Qwen3-VL 视觉塔与语言块 | [SVG](architecture/03-qwen-encoder.svg) | [Excalidraw](architecture/03-qwen-encoder.excalidraw) |
| 联合序列、坐标与更新掩码 | [SVG](architecture/04-packing.svg) | [Excalidraw](architecture/04-packing.excalidraw) |
| 文本精炼、时间嵌入与 AdaLN | [SVG](architecture/05-conditioning.svg) | [Excalidraw](architecture/05-conditioning.excalidraw) |
| 单个 DiT 主块、联合注意力与双输出头 | [SVG](architecture/06-omni-block.svg) | [Excalidraw](architecture/06-omni-block.excalidraw) |
| 音视频的双时间表与采样循环 | [SVG](architecture/07-flow-sampling.svg) | [Excalidraw](architecture/07-flow-sampling.excalidraw) |
| VisualVAE 六级因果编码器 | [SVG](architecture/08-visual-encoder.svg) | [Excalidraw](architecture/08-visual-encoder.excalidraw) |
| VisualVAE 三维 ViT 解码器 | [SVG](architecture/09-visual-decoder.svg) | [Excalidraw](architecture/09-visual-decoder.excalidraw) |
| AudioVAE 的 DAC、连续瓶颈与 BigVGAN | [SVG](architecture/10-audio-codec.svg) | [Excalidraw](architecture/10-audio-codec.excalidraw) |

## 架构图

![MiniMax H3 与 H3-Base：一段视频是怎样生成的的架构图](figures/h3-base.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    U["提示词、可选关键帧或通用参考"] --> I["可选：Context-IR 产出扩写词"]
    U --> C["原始素材及角色"]
    I --> E["H3-Encoder：文本与视觉语义"]
    U -->|"本地直入的提示词"| E
    C --> E
    C --> V["视觉 VAE：视觉条件行"]
    C --> A["音频 VAE：有声参考行"]
    N["目标视频噪声、目标音频噪声"] --> D["按任务选择 FL2VA 或 Ref2VA DiT"]
    E --> D
    V --> D
    A --> D
    D --> DV["视频 latent → 视觉 VAE 解码"]
    D --> DA["声音 latent → 音频 VAE 解码"]
    DV --> M["768p 草稿 MP4"]
    DA --> M
    M --> R["可选：与原上下文一同再生成 2K"]
    C --> R
    I --> R
```

</details>

调用本地服务时可以直接提供准备好的 prompt。图中的视觉和声音编码支路按素材启用；纯文本请求同样需要两种输出解码器。[阶段注册][pipeline]

## 权重边界与调用次数

| 对象 | 发布形式 | 一条普通请求如何使用 |
|---|---|---|
| H3-Encoder、processor、tokenizer | 两个视频分区共享 | 准备一份正条件，覆盖文本及视觉素材 |
| 视觉 VAE、音频 VAE | 两个分区共享，各有自己的参数和逐通道统计量 | 对相应参考做条件编码，对最终目标做解码 |
| FL2VA / Ref2VA Omni-Transformer | 两套独立任务权重 | 根据任务选其一，沿双模态时间表重复调用 |
| 时间表、打包器和 MP4 写出 | 运行时代码 | 确定行布局、步长、哪些行更新，以及封装格式 |

上游 `model_subfolder_for_variant` 将服务参数映射到 `FL2VA/` 或 `Ref2VA/`。选双分区时，运行时另装 `transformer_2` 并复用其余组件。这允许一个服务处理三种任务，单个请求仍只运行一套 DiT。[加载实现][pipeline] · [两个分区的索引][refindex]

## 输入、输出与一条完整前向路径

1. 请求提供 `task`、`prompt`、`conditions`、`target` 和生成 seed。时间与画布在入队前解析，带关键帧时可由首／尾图的显示比例确定画布。[计划][plan] · [预处理][prequeue]
2. Qwen 输出语义行，各种 VAE 提供固定条件行。目标视频在原始 latent 形状里抽噪声后切成 patch，目标声音由另一个使用同 seed 的生成器抽样。[语义编码][text-stage] · [初始噪声][latent]
3. 默认标准路径使用 50 步、单正条件，视频与音频的默认 shift 分别为 12 和 3。模型每次同时预测两类速度，采样器分别更新各自目标行。[分区配置][flindex] · [去噪循环][loop]
4. 视频和声音分别还原空间／声道排列，再解码复用同一输出时间轴。以 5 秒、16:9、768p 为例，这版 SGLang 的实际画布是 1344×768、124 帧，最终交付的视频包含 24 fps 画面与 32 kHz 双声道声音。[形状公式][time] · [输出校验][adapter]

线上模型的 480P 请求由平台文档指定的合作方承载；本地分区文档以官方公开的 768p 基准为准。要追一条请求的完整张量变化，可参照[推理总览](../README.md#shapes)。[服务规格][create-api]


<a id="operators"></a>

## 推理算子与张量


以单请求、1344×768、124 帧、24 fps 为例。以下是连接各网络的推理算子。网络内部的权重、卷积与注意力分别见 [语义编码器](h3-encoder.md#operators)、[Omni-Transformer](omni-transformer.md#operators)、[视觉 VAE](visual-vae.md#operators) 和 [音频 VAE](audio-vae.md#operators)。

### 从请求网格到双模态目标

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| 时长与分辨率对齐 | 将请求换算成 VAE、DiT 可整除的网格 | 5 秒、16:9、名义短边 768 | 124 帧；视频潜时间 37、单声道潜时间 207 | 画布两轴按 32 对齐；F=17n+5，Tv=5n+2；A=round(F×40/24) | 同时决定噪声大小、打包长度与解码目标。 |
| randn 与 patchify | 采样高斯目标，以 reshape、轴置换和展平形成行 | seed、视频 latent 形状、声音行形状 | 视频 [37296,96]、声音 [414,32] | 视觉原形 [1,24,37,48,84]；patch 1×2×2；标准音视频路径分别用同 seed 初始化目标噪声流 | 给两个模态提供可复现的生成起点。 |
| 拼接、padding 与位置构造 | 按语义、参考、目标分配行并产生分段和坐标 | L 个文本位置、各参考块、目标音视频 | packed 位置 [S,3]、分段、模态与目标索引 | 目标中声音在前、视频在后；补到 64 的倍数；例中 L=128 且无参考时 S=37888 | 将不同宽度的原始数据映射到有对应关系的共同位置。 |
| shifted sigma 与时间转换 | 取 u=1−i/N，分别算 σ=su/(1+(s−1)u)，再求 t=1−σ | 步号 i、步数 N | 两套 N+1 个 sigma 点和本步时间 | 标准 Base 视频 s=12、音频 s=3；默认 N=50 | 同次 DiT 调用让画面与声音沿各自轨迹演化。 |
| 去噪更新与切片写回 | 分别求 x₀=x+σv，再以 r=σ_next/σ 求 r×x+(1−r)×x₀ | 两种目标状态、对应速度及相邻 sigma | 同形的下一步视频行与声音行 | FP32 更新；标准正条件每步一次联合前向，终点取 x₀；只替换目标行 | 循环中保留参考条件，逐步把两个目标从噪声推向有效 latent。 |
| 逆重排与解码 | 按索引取目标，恢复视觉时空轴与左右声音轴，分别反标准化并解码 | 最终 [37296,96]、[414,32] | 视觉 latent [1,24,37,48,84]、声音 latent [2,32,207]，随后得到 RGB 和立体声 | 视觉、音频各自的通道统计；24 fps、32000 Hz | 将同一条联合轨迹变成可以同步封装的两路输出。 |

[潜变量准备][latent] · [时间与网格][time] · [去噪实现][loop]

[返回 H3 模型索引](README.md)

[adapter]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/video_adapter.py
[create-api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-create
[flindex]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/model_index.json
[latent]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/latent_preparation.py
[loop]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py
[pipeline]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py
[plan]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/resolved_plan.py
[prequeue]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/prequeue.py
[refindex]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/Ref2VA/model_index.json
[release]: https://www.minimax.io/news/minimax-h3-open-source
[text-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/text_encoding.py
[time]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/time_request.py
