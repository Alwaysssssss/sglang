# H3-Base FL2VA：文本生成与首尾帧控制

`FL2VA/` 是可独立载入的官方视频权重分区。纯文本任务 `t2va` 与有关键帧的 `fl2va` 共享这套 DiT。是否传关键帧改变输入行与时空位置，模型始终联合生成画面和声音。[FL2VA 模型索引][flindex] · [任务规则][profiles]

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![首尾帧与有序多模态参考](architecture/02-video-conditions.svg)](architecture/02-video-conditions.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| 首尾帧与有序多模态参考 | [SVG](architecture/02-video-conditions.svg) | [Excalidraw](architecture/02-video-conditions.excalidraw) |
| 视频请求与双模态成片 | [SVG](architecture/01-video-base.svg) | [Excalidraw](architecture/01-video-base.excalidraw) |
| Qwen3-VL 视觉塔与语言块 | [SVG](architecture/03-qwen-encoder.svg) | [Excalidraw](architecture/03-qwen-encoder.excalidraw) |
| VisualVAE 六级因果编码器 | [SVG](architecture/08-visual-encoder.svg) | [Excalidraw](architecture/08-visual-encoder.excalidraw) |
| 联合序列、坐标与更新掩码 | [SVG](architecture/04-packing.svg) | [Excalidraw](architecture/04-packing.excalidraw) |
| 单个 DiT 主块、联合注意力与双输出头 | [SVG](architecture/06-omni-block.svg) | [Excalidraw](architecture/06-omni-block.excalidraw) |
| 音视频的双时间表与采样循环 | [SVG](architecture/07-flow-sampling.svg) | [Excalidraw](architecture/07-flow-sampling.excalidraw) |

## 架构图

![H3-Base FL2VA：文本生成与首尾帧控制的架构图](figures/fl2va.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    T["prompt"] --> Q["Qwen 第 50 层语义状态"]
    K["可选：首帧、尾帧或两者"] --> C["解析目标画布与关键帧索引"]
    C --> Q
    C --> V["视觉 VAE → 每张图一组条件行"]
    Q --> P["打包：语义 → 关键帧 → 目标声音 → 目标视频"]
    V --> P
    N["视频与双声道的独立初始噪声"] --> P
    P --> D["FL2VA DiT：读取条件，更新目标行"]
    D --> DV["视觉 VAE → 视频帧"]
    D --> DA["音频 VAE → 立体声"]
    DV --> M["带声 MP4"]
    DA --> M
```

</details>

## 请求如何落实到时间和空间

| 请求 | 条件 | 在目标轴上的位置 |
|---|---|---|
| `t2va` | 空数组 | 从提示词和目标噪声开始 |
| `fl2va` 首帧 | 一张 `role=keyframe, frame_index=0` | 对齐第一帧 |
| `fl2va` 尾帧 | 一张 `role=keyframe, frame_index=-1` | 按对齐后的帧数 F 解析成 F−1 |
| `fl2va` 双帧 | 按 `[0,-1]` 传两张关键帧 | 各自使用目标时间轴对应端点，并共享目标空间网格 |

当比例为 `auto`，有首图时用其显示几何，没有首图时用尾图。默认 Base 将第一份关键帧缩放到目标画布，后一份按覆盖画布再裁剪。两条编码路径复用同一准备后的图像，从而让 Qwen 描述的主体和 VAE 提供的位置对应起来。[画布][canvas] · [入队解析][prequeue] · [语义编码][text-stage]

## 前向中的锚点

1. 图像经 Qwen 产生带语义的视觉位置，同时经视觉 VAE 抽样、按通道归一化，制成宽度 96 的 patch 行。纯文本跳过图像条件路径。[关键帧编码][keyframe]
2. 对每张输入图，条件时间坐标被锚在对应目标端点。固定视觉条件默认以 0.999 的干净权重混合极少噪声，之后各步保持相同输入。目标声音与视频保留各自的时间表。[布局][pack] · [条件增强][cond-noise] · [默认条件时间][loop]
3. 两个 VAE 解码 DiT 的最终目标 latent。首尾控制通过模型可读取的条件行实现；编写对齐测试时应分别检查条件索引和生成端点的实际像素。[去噪][denoise-stage] · [解码][decode-stage]

**算例。** 5 秒、16:9 的名义 768p 请求在固定版本得 124 帧、1344×768，尾图索引为 123。空间网格为 24×42，一张关键帧增加 1008 行视觉条件；两张增加 2016 行。语义部分的图像占位也会增加 Qwen 序列长度。目标视频仍是 37×1008 行，目标声音仍是 2×207 行。排查显存差异时应同时计入两条条件路径。[时间公式][time] · [目标噪声][latent] · [实际请求脚本][fl-script]


<a id="operators"></a>

## 推理算子与张量


FL2VA 在纯文本请求中直接运行共享主干。首帧、尾帧或双端点请求增加下列条件算子。网络内部参数见 [Qwen](h3-encoder.md#operators)、[视觉 VAE](visual-vae.md#operators) 和 [DiT](omni-transformer.md#operators)。

### 首尾帧如何参与每次前向

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| 端点索引解析与画布变换 | 将首尾标记换成实际目标时刻，在确定的画布上准备 RGB | 带 frame_index 的图片、目标 F/H/W | 与目标画布对齐的关键帧及其索引 | 首帧 0、尾帧 −1 映射为 F−1，示例为 0、123；无权重 | 把参考外观固定在指定时间端点。 |
| 双路编码与空间 patchify | Qwen 编码视觉语义，VAE 由后验取样并将标准化 latent 重排为行 | 同一端点画面、文字及网格 | 语义 [L,5120] 与每帧 [h×w/4,96] | VAE 局部 seed=42，24 通道、1×2×2 patch；同画布每张为 1008 行 | 一条支路解释图文含义，另一条保留端点像素布局。 |
| 固定锚点混合 | z_anchor=τz_clean+(1−τ)ε | 干净关键帧行与同形噪声 | 固定视觉参考 [Nref,96] | 标准配方 τ=0.999；本步参考时间也取 τ，参考值在循环前准备 | 使参考具有训练配方所需噪声水平，并供每一步回看。 |
| 索引拼接与选择性更新 | 为锚点分配端点时空位置，再把预测速度切为目标行 | 固定条件、目标视频和声音行、坐标 | 可更新视频与音频后缀，锚点保持原值 | 首尾两张时各有独立索引；更新按目标 mask/区间选取 | 去噪过程中保留开端和结尾的视觉约束。 |

[关键帧编码][keyframe] · [条件噪声][cond-noise] · [序列布局][pack]

[返回 H3 模型索引](README.md)

[canvas]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/canvas.py
[cond-noise]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/condition_noise.py
[decode-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/decoding.py
[denoise-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/denoising.py
[fl-script]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/scripts/readme/reproducible-768p-fl2va-request.sh
[flindex]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/model_index.json
[keyframe]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/keyframe_encoding.py
[latent]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/latent_preparation.py
[loop]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py
[pack]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py
[prequeue]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/prequeue.py
[profiles]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/task_profiles.py
[text-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/text_encoding.py
[time]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/time_request.py
