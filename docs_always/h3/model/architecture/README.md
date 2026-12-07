# MiniMax H3 模型结构详图

从一次 5 秒视频请求开始，可以依次追踪语义特征、图像与音频参考、联合序列、50 个 DiT 块、双模态采样和两个解码器。图 01 给出全程，图 06 展开其中一次 Transformer 块的计算。图 11 起转到独立发布的图像模型、开放精炼器和托管服务。

各图均提供可放大的 SVG 和可用 Excalidraw 打开的源文件。按栏标题选择模块，再沿箭头自上而下阅读。蓝色节点标记输入或输出，橙色节点标记汇合或更新，红色连线标记旁路或残差，蓝色虚线标记条件关系。每栏可以是相邻模块的局部放大，具体重复次数写在栏标题或节点中。[参考图的画法](../../../alg-arch/Wan21_t2v1-3B-always.excalidraw) · [H3 推理全流程](../../README.md) · [24 份模型分册](../README.md)

图中的算子可对照[推理算子索引](../operators.md)查看公式、输入输出形状和权重。

[![图 06 的三个并列视图：主块残差、Q/K/V、FFN 与输出头](06-omni-block.svg)](06-omni-block.svg)

## 音视频 Base 与联合去噪

| 详图 | 从图中可追踪的计算或数据 | 可编辑源文件 | 模型文档与依据 |
|---|---|---|---|
| [01 · 视频请求与双模态成片](01-video-base.svg) | 目标画布与时间轴；单次请求的模型调用；解码与交付边界 | [Excalidraw](01-video-base.excalidraw) | [分册](../h3-base.md) · [流水线](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py) · [时间与形状](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/time_request.py) |
| [02 · 首尾帧与有序多模态参考](02-video-conditions.svg) | FL2VA · 首尾帧；Ref2VA · 视频有两条视觉路径；Ref2VA · 有序素材与更新掩码 | [Excalidraw](02-video-conditions.excalidraw) | [分册](../ref2va.md) · [参考编码](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/reference_encoding.py) |
| [03 · Qwen3-VL 视觉塔与语言块](03-qwen-encoder.svg) | 视觉输入与空间合并；语言块 · 重复到第 50 层；输入拼接与 H3 提取点 | [Excalidraw](03-qwen-encoder.excalidraw) | [分册](../h3-encoder.md) · [编码器](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/encoders/minimax_h3_qwen3vl.py) · [发布配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/text_encoder/config.json) |
| [04 · 联合序列、坐标与更新掩码](04-packing.svg) | 原始数组 → 紧凑行；物理布局与长度；每一行的三轴位置 | [Excalidraw](04-packing.excalidraw) | [分册](../h3-base.md) · [行打包](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_tokens.py) · [联合序列](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py) |
| [05 · 文本精炼、时间嵌入与 AdaLN](05-conditioning.svg) | 语义投影与 refiner ×2；时间嵌入 · FP32；逐块索引调制参数 | [Excalidraw](05-conditioning.excalidraw) | [分册](../omni-transformer.md) · [DiT 实现](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py) · [主干配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/transformer/config.json) |
| [06 · 单个 DiT 主块、联合注意力与双输出头](06-omni-block.svg) | 主块数据流与两条残差；联合注意力的 Q / K / V；FFN 与最后的两个速度头 | [Excalidraw](06-omni-block.excalidraw) | [分册](../omni-transformer.md) · [DiT 实现](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py) · [主干配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/transformer/config.json) |
| [07 · 音视频的双时间表与采样循环](07-flow-sampling.svg) | 两种 sigma 与条件时间；一次联合预测，两次状态更新 | [Excalidraw](07-flow-sampling.excalidraw) | [分册](../h3-base.md) · [采样循环](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py) · [时间与形状](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/time_request.py) |

## 视觉和声音的编解码

| 详图 | 从图中可追踪的计算或数据 | 可编辑源文件 | 模型文档与依据 |
|---|---|---|---|
| [08 · VisualVAE 六级因果编码器](08-visual-encoder.svg) | EncoderFCN3D 的六级金字塔；一个 ResnetBlock3D；从后验到 DiT 空间锚点 | [Excalidraw](08-visual-encoder.excalidraw) | [分册](../visual-vae.md) · [底层配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/video_vae/source/config.json) · [网络组装](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae/klvae.py) |
| [09 · VisualVAE 三维 ViT 解码器](09-visual-decoder.svg) | 目标后缀 → 窗内序列；ViT3D TransformerBlock ×36；像素 patch 与拼合 | [Excalidraw](09-visual-decoder.excalidraw) | [分册](../visual-vae.md) · [ViT 实现](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae/vae_vit.py) · [VAE 配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/video_vae/config.json) |
| [10 · AudioVAE 的 DAC、连续瓶颈与 BigVGAN](10-audio-codec.svg) | DAC 编码器 · 每个 hop 800 样本；每个降采样级与连续瓶颈；BigVGAN 解码器 · 七级上采样 | [Excalidraw](10-audio-codec.excalidraw) | [分册](../audio-vae.md) · [编解码实现](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_audio_vae/audio_vae.py) · [发布元数据](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/audio_vae/metadata.json) |

## 图像生成、编辑与提示词扩写

| 详图 | 从图中可追踪的计算或数据 | 可编辑源文件 | 模型文档与依据 |
|---|---|---|---|
| [11 · 图像 DiT 与六步 PDD](11-image-pdd.svg) | 语义、参考与目标三种输入；按区间选择输出头；目标的 Euler 更新 | [Excalidraw](11-image-pdd.excalidraw) | [分册](../image-dit.md) · [PDD 网格](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/pdd_config.json) · [图像 DiT 配置](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/transformer/config.json) |
| [12 · 图像 VAE 与二维 ViT 解码器](12-image-vae.svg) | 两套网格与参考编码路径；目标行到 2D ViT；像素展开与最终尺寸 | [Excalidraw](12-image-vae.excalidraw) | [分册](../image-vae.md) · [图像 VAE 配置](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/vae/config.json) · [ViT 实现](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae/vae_vit.py) |
| [13 · Image-PE 的混合注意力与结构化扩写](13-image-pe.svg) | 64 层混合注意力语言主干；文本解码与画幅交接；编辑模板与视觉输入 | [Excalidraw](13-image-pe.excalidraw) | [分册](../minimax-h3-image-pe.md) · [PE 配置](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE/blob/35603d4b63949afa12cb098227fffefedf081afa/config.json) · [采样契约](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE/blob/35603d4b63949afa12cb098227fffefedf081afa/prompt/t2i/request_params.json) |

## 开放的高分辨率精炼器

| 详图 | 从图中可追踪的计算或数据 | 可编辑源文件 | 模型文档与依据 |
|---|---|---|---|
| [14 · Latent Upscaler 的时空残差网络](14-latent-upscaler.svg) | 在潜空间内放大画布；缩放量怎样影响残差；TemporalConv 的时间感受野 | [Excalidraw](14-latent-upscaler.excalidraw) | [分册](../latent-upscaler.md) · [放大器实现](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) |
| [15 · FL2VA 与 Ref2VA-IC 两种精炼器](15-open-refiners.svg) | FL2VA · 草稿提供初值；Ref2VA-IC · 两份视觉表示 | [Excalidraw](15-open-refiners.excalidraw) | [分册](../open-regenerate-2k-ic.md) · [方法与配方](https://nvlabs.github.io/Sana/Open-H3-Regenerate-2K/) · [推理代码](https://github.com/NVlabs/Sana/tree/sol-engine/models/Open-H3-Regenerate-2K) |

## 托管模型的公开接口

| 详图 | 从图中可追踪的计算或数据 | 可编辑源文件 | 模型文档与依据 |
|---|---|---|---|
| [16 · 视频扩写、高速生成与官方 2K 再生成](16-video-services.svg) | H3-Context-IR；Highspeed 与 Lite；H3-Regenerate-2K | [Excalidraw](16-video-services.excalidraw) | [分册](../h3-highspeed.md) · [生成契约](https://platform.minimax.io/docs/api-reference/video-generation-v2-create) · [再生成契约](https://platform.minimax.io/docs/api-reference/video-generation-v2-regeneration) |
| [17 · Max、Max-Turbo、NC 与 MG 提供方接口](17-partner-video.svg) | fal · Max 与 Max-Turbo；Nunchux · NC；MachGen · MG | [Excalidraw](17-partner-video.excalidraw) | [分册](../h3-max.md) · [提供方目录](https://www.minimax.io/h3-family) · [视频 V2](https://platform.minimax.io/docs/api-reference/video-generation-v2-create) |
| [18 · 图像扩写、生成和编辑接口](18-image-services.svg) | H3-Image-Context-IR；MiniMax-H3-Image-Highspeed | [Excalidraw](18-image-services.excalidraw) | [分册](../image-context-ir.md) · [扩写](https://platform.minimax.io/docs/api-reference/image-generation-h3-context-ir) · [生成](https://platform.minimax.io/docs/api-reference/image-generation-h3-generations) · [编辑](https://platform.minimax.io/docs/api-reference/image-generation-h3-edits) |

视频例中，[1,24,37,48,84] 按 B、C、T、H、W 排列。其 1×2×2 patch 展开为 37296 行，每行 96 维。立体声同一窗口有 2×207 行，每行 32 维。图 04 选择有效文本长度 128 来展示每一段的行区间。图 11、12 则采用独立的 4096×4096 图像例。
