# MiniMax H3 模型与架构图

要从源码理解视频如何生成，先读 [H3-Base](h3-base.md)，再按输入选择 [FL2VA](fl2va.md) 或 [Ref2VA](ref2va.md)。想直接看计算量最大的模块，可从 [H3-Omni-Transformer](omni-transformer.md) 入手。每份分册都有可单独打开的 SVG 架构图，图下保留可展开的 Mermaid 源码。[端到端推理总览](../README.md)

按张量形状和算子展开的 18 张图集中在[模型结构详图集](architecture/README.md)，每张都有 SVG 与可独立编辑的 Excalidraw 源文件。

[推理算子索引](operators.md) 可按模型或算子查询功能、输入、输出、权重与用途。

## 一、音视频推理主线

| 模型／组件 | 这份文档回答的问题 | 架构图 |
|---|---|---|
| [MiniMax H3 与 H3-Base](h3-base.md) | 官方系统怎样从提示词、素材走到带声音的 768p 草稿和 2K 成片？ | [SVG](figures/h3-base.svg) |
| [H3-Context-IR](context-ir.md) | 多模态指令如何整理为供 Base 使用的文本？哪些素材还要继续传递？ | [SVG](figures/context-ir.svg) |
| [FL2VA 权重](fl2va.md) | 为什么纯文本、首帧、尾帧、双帧共用一套权重？ | [SVG](figures/fl2va.svg) |
| [Ref2VA 权重](ref2va.md) | 怎样同时参考外观、动作、原声，并区分参考行与目标行？ | [SVG](figures/ref2va.svg) |
| [H3-Encoder](h3-encoder.md) | 参考画面怎样进入 Qwen3-VL；如何提取第 50 层的条件特征？ | [SVG](figures/h3-encoder.svg) |
| [H3-VisualVAE](visual-vae.md) | 因果 CNN、24 通道 latent 与 36 层 ViT 怎样连接？ | [SVG](figures/visual-vae.svg) |
| [H3-AudioVAE](audio-vae.md) | 32 kHz 立体声怎样变成每声道 40 Hz 的表示并还原？ | [SVG](figures/audio-vae.svg) |
| [H3-Omni-Transformer](omni-transformer.md) | 50 层单流主干怎样在一步中使用两个时间值并预测两种速度？ | [SVG](figures/omni-transformer.svg) |
| [H3-Regenerate-2K](regenerate-2k.md) | 768p 草稿与原始上下文怎样进入官方再生成服务？ | [SVG](figures/regenerate-2k.svg) |

FL2VA 和 Ref2VA 是可独立加载的任务分区。Encoder、两种 VAE 和 Omni-Transformer 是其内部神经网络。processor、tokenizer、位置构造与 sigma 调度分别在消费它们的模型页中说明。视频源码沿用 MiniMax 的 `199b7d0` 和上游 SGLang 的 `9a72af9`；本地工作分支缺少视频 H3 实现。[分区索引][flindex] · [运行时组装][pipeline]

## 二、MiniMax 官方图像模型与扩写

| 分册 | 输入与输出 | 架构图 |
|---|---|---|
| [MiniMax-H3-Image](minimax-h3-image.md) | 文本／文本与参考图 → 六步生成或编辑图像 | [SVG](figures/minimax-h3-image.svg) |
| [图像 DiT 与 PDD 输出头](image-dit.md) | 语义、参考行与目标噪声 → 六步更新目标行 | [SVG](figures/image-dit.svg) |
| [图像 VAE](image-vae.md) | 参考图 → 24 通道条件；目标 latent → 高分辨率 RGB | [SVG](figures/image-vae.svg) |
| [MiniMax-H3-Image-PE](minimax-h3-image-pe.md) | 创作意图 → 本地扩写文本与画幅建议 | [SVG](figures/minimax-h3-image-pe.svg) |
| [H3-Image-Context-IR](image-context-ir.md) | 文本及可选图片 → 托管扩写接口的同步结果 | [SVG](figures/image-context-ir.svg) |
| [MiniMax-H3-Image-Highspeed](minimax-h3-image-highspeed.md) | 同系列高速图像服务的输入、输出与接口约束 | [SVG](figures/minimax-h3-image-highspeed.svg) |

## 三、视频 V2 的其他模型 ID

同一个平台入口可以选择不同服务。下表覆盖核查时 V2 枚举中除标准 `MiniMax-H3` 外的六个 ID；标准模型见第一节。托管页画出素材、模型调用与结果的公开关系，网络内部只记录提供方已披露的信息。RunningHub 承载的平台 480P 标准请求仍使用 `MiniMax-H3` ID。[官方 V2 模型枚举][create-api] · [家族与提供方][family]

| 分册 | 发布方／服务选项 | 架构图 |
|---|---|---|
| [MiniMax-H3-Highspeed](h3-highspeed.md) | 官方高速视频服务 | [SVG](figures/h3-highspeed.svg) |
| [MiniMax-H3-Lite](h3-lite.md) | 官方轻量服务；全参考请求需显式画幅 | [SVG](figures/h3-lite.svg) |
| [MiniMax-H3-Max](h3-max.md) | fal 合作模型 | [SVG](figures/h3-max.svg) |
| [MiniMax-H3-Max-Turbo](h3-max-turbo.md) | fal 的加速版本 | [SVG](figures/h3-max-turbo.svg) |
| [MiniMax-H3-MG](h3-mg.md) | MachGen 承载的 H3 | [SVG](figures/h3-mg.svg) |
| [MiniMax-H3-NC](h3-nc.md) | Nunchux AI 的预览服务 | [SVG](figures/h3-nc.svg) |

## 四、推理总览附录中的开放 2K 模型

| 分册 | 草稿如何进入模型 | 架构图 |
|---|---|---|
| [H3 Latent Upscaler](latent-upscaler.md) | 3D 卷积在 24 通道潜空间放大草稿 | [SVG](figures/latent-upscaler.svg) |
| [Open-H3-Regenerate-2K](open-regenerate-2k.md) | FL2VA 精炼器从放大、加噪后的草稿开始采样 | [SVG](figures/open-regenerate-2k.svg) |
| [Open-H3-Regenerate-2K-IC](open-regenerate-2k-ic.md) | Ref2VA 精炼器在每一步读取干净草稿前缀 | [SVG](figures/open-regenerate-2k-ic.svg) |

这些是总览附录涉及的第三方开放实现。其 LoRA、采样网格与时延均按各自发布资料解释。分册依据发布配置、源码和服务文档核对；张量尺寸为推导值，本次未运行模型或调用付费生成接口。[NVlabs 项目页][nv]

[create-api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-create
[family]: https://www.minimax.io/h3-family
[flindex]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/model_index.json
[nv]: https://nvlabs.github.io/Sana/Open-H3-Regenerate-2K/
[pipeline]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py
