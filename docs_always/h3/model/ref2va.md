# H3-Base Ref2VA：按素材顺序生成参考驱动的音视频

`Ref2VA/` 是独立的官方 DiT 权重。参考素材可以约束人物、外观、动作和声音。模型把素材放入联合序列，在每个采样时间点读取同一组参考，只演进另设的目标行。它与 FL2VA 共享 Qwen 和 VAE；服务用任务路由选择不同的 Transformer 权重。[分区索引][refindex] · [双分区装载][pipeline]

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![首尾帧与有序多模态参考](architecture/02-video-conditions.svg)](architecture/02-video-conditions.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| 首尾帧与有序多模态参考 | [SVG](architecture/02-video-conditions.svg) | [Excalidraw](architecture/02-video-conditions.excalidraw) |
| 联合序列、坐标与更新掩码 | [SVG](architecture/04-packing.svg) | [Excalidraw](architecture/04-packing.excalidraw) |
| Qwen3-VL 视觉塔与语言块 | [SVG](architecture/03-qwen-encoder.svg) | [Excalidraw](architecture/03-qwen-encoder.excalidraw) |
| VisualVAE 六级因果编码器 | [SVG](architecture/08-visual-encoder.svg) | [Excalidraw](architecture/08-visual-encoder.excalidraw) |
| AudioVAE 的 DAC、连续瓶颈与 BigVGAN | [SVG](architecture/10-audio-codec.svg) | [Excalidraw](architecture/10-audio-codec.excalidraw) |
| 单个 DiT 主块、联合注意力与双输出头 | [SVG](architecture/06-omni-block.svg) | [Excalidraw](architecture/06-omni-block.excalidraw) |
| 音视频的双时间表与采样循环 | [SVG](architecture/07-flow-sampling.svg) | [Excalidraw](architecture/07-flow-sampling.excalidraw) |

## 架构图

![H3-Base Ref2VA：按素材顺序生成参考驱动的音视频的架构图](figures/ref2va.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    M["按请求顺序排列的图、视频、音频"] --> Q["Qwen 呈现：素材标签、图像、视频抽帧、prompt"]
    M --> V["视觉 VAE：图片和连续视频"]
    M --> A["音频 VAE：独立音频和参考视频原声"]
    Q --> P["按素材角色、顺序与时空坐标打包"]
    V --> P
    A --> P
    N["目标视频和目标声音噪声"] --> P
    P --> D["Ref2VA DiT 联合注意力"]
    D --> U["仅更新视频和声音的目标后缀"]
    U --> W["两个 VAE 解码成新画面和新声音"]
```

</details>

## 素材如何变成条件块

| 素材 | 语义路径 | 加入 DiT 的固定条件 |
|---|---|---|
| 一张参考图 | 图像 token 与该模态从 1 起的编号 | 本图网格上宽 96 的视觉 patch 行 |
| 一段带声视频 | 同一预处理视频以 2 fps 抽给 Qwen，按时间 patch 添加标签 | 该视频的声音行在前，连续画面行在后，两者共享时间起点 |
| 一段静音视频 | 视频抽帧和标签 | 视觉条件保留，音轨探测结果为空时使用零长度的参考声音块 |
| 一段独立音频 | 在呈现中出现素材编号，文字可指向它 | 32 kHz 波形经音频 VAE 取后验均值，两声道按 channel-major 顺序形成宽 32 的行 |

模型卡规格为最多 9 图、3 视频、3 音频，混合文件总计最多 12 个。视频和音频单段 2–15 秒，两类各自的时长总和最多 15 秒。固定上游实现还允许在具有通用参考的请求内加入有序首尾关键帧；使用 MiniMax 云端时按对应 API 的角色互斥规则组包。[官方规格][release] · [本地角色表][profiles] · [参考编码][ref-encode] · [音轨探测分支][audio-stage]

## 一条双参考请求

假设 prompt 指定“按第一段视频中的动作起舞，配合第一段音频的鼓点”。Qwen 收到视频抽帧和音频标签；视觉 VAE 读取视频的连续帧；音频 VAE 分别读取视频原声（若有）与鼓点文件。packed 顺序是语义区、视频参考块、独立音频参考块、目标音频、目标视频、对齐填充。若调换素材顺序，参考各自的时间原点和块位置也要随之重建。音频的目标行有自己的初始噪声，生成结果受所有参考约束。[官方混合参考示例][ref-script] · [呈现][presentation] · [块布局][pack]

对给定目标，额外一张参考图的视觉行数是 `(H_ref/32)×(W_ref/32)`，使用**实际对齐后的参考图尺寸**。若为视频，还须乘参考的 latent 时间长度，并另计声音行。原生上游的 `max`、`diffusers`、`match` 三种参考图缩放策略会直接改变这些数量。出现主体错位时，分别检查每个条件的源文件、编号、网格、带声判断、`update_mask` 和 `audio_update_mask`。对齐正确时，参考行在输入缓冲区固定，目标后缀按各自 sigma 更新。[参考缩放][ref-encode] · [固定与更新行][loop]


<a id="operators"></a>

## 推理算子与张量


K 是有序素材数，A 是某段单声道音频的潜时间长度。每份素材按角色决定走哪些支路。实际权重和卷积参数见 [AudioVAE](audio-vae.md#operators)、[VisualVAE](visual-vae.md#operators) 和 [Omni-Transformer](omni-transformer.md#operators)。

### 参考处理、时间坐标与行掩码

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| 视频变换与抽帧 | 先变换到统一视频帧率，再从同一序列抽取语义帧 | 参考视频、提示、视频时间轴 | 连续帧供 VAE；稀疏帧与时间标签供 Qwen | 24 fps 输入每 12 帧取一帧，即 2 fps；Qwen 时间 patch=2 | 同时保留动作的连续结构和提示可引用的视觉内容。 |
| 视觉编码与 patchify | 按窗编码连续参考、标准化并按 2×2 空间块重排 | 参考 RGB 或单图 | [Tv_ref×h/2×w/2,96] | VAE 24 通道、时间 patch=1；每个参考使用自己的网格 | 让参考外观和运动成为稠密注意力可读取的行。 |
| 音频重采样、均值投影与展平 | 取视频原声或独立音频，经 DAC 编码并以声道优先排列 | 立体声波形 | [2A,32]；没有原声的视频贡献 0 个音频行 | 32000 Hz、hop 800、每秒每声道 40 行；音频默认条件时间 1 | 声音参考通过连续值传入，语义文本中只需对应素材标签。 |
| cat 与时空索引 | 逐素材组装块，带原声的视频先放声音行，再放视觉行 | K 份参考及各自时间、空间网格 | 按请求顺序排列的参考前缀和目标位置 | 同一视频的声音与画面使用对应时间起点；左右声道使用可区别的坐标 | 保留音画对应和跨素材指代关系。 |
| 条件混合与 target 切片 | 按各模态 τ 准备条件，分离每步速度中的目标行 | 视觉、声音固定参考与联合 DiT 输出 | 不变的参考前缀、更新后的目标后缀 | 标准视觉 τ=0.999、声音 τ=1；x_anchor=τx+(1−τ)ε | 使生成目标能借用参考而不改写参考。 |

[参考音视频处理][ref-encode] · [语义呈现][presentation] · [联合布局][pack]

[返回 H3 模型索引](README.md)

[audio-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/audio_encoding.py
[loop]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py
[pack]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py
[pipeline]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py
[presentation]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/presentation.py
[profiles]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/task_profiles.py
[ref-encode]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/reference_encoding.py
[ref-script]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/scripts/readme/reproducible-768p-ref2va-request.sh
[refindex]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/Ref2VA/model_index.json
[release]: https://www.minimax.io/news/minimax-h3-open-source
