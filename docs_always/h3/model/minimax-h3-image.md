# MiniMax-H3-Image · 静态图像生成与编辑

给一段描述，模型从噪声生成一张图；再给参考图，同一套权重就能按指令编辑。文生图与编辑的区别在于每个采样步能看到哪些条件。它直接在目标画布的潜空间生成，支持约 16 MP 的原生输出。官方权重索引的 `partition=image` 下同时声明 `t2i` 和 `edit`；不同画幅共用这一个 checkpoint。[模型卡][card] · [发布索引][index]

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![图像 DiT 与六步 PDD](architecture/11-image-pdd.svg)](architecture/11-image-pdd.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| 图像 DiT 与六步 PDD | [SVG](architecture/11-image-pdd.svg) | [Excalidraw](architecture/11-image-pdd.excalidraw) |
| 图像 VAE 与二维 ViT 解码器 | [SVG](architecture/12-image-vae.svg) | [Excalidraw](architecture/12-image-vae.excalidraw) |
| Qwen3-VL 视觉塔与语言块 | [SVG](architecture/03-qwen-encoder.svg) | [Excalidraw](architecture/03-qwen-encoder.excalidraw) |
| Image-PE 的混合注意力与结构化扩写 | [SVG](architecture/13-image-pe.svg) | [Excalidraw](architecture/13-image-pe.excalidraw) |

## 推理架构

![MiniMax-H3-Image · 静态图像生成与编辑的架构图](figures/minimax-h3-image.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    T["输入描述或编辑指令"] --> Q["H3 的 Qwen3-VL-32B 编码器"]
    R["编辑用的有序参考图，1–16 张"] --> Q
    R --> E["图像 VAE 的 CNN 编码器"]
    Q --> C["第 50 层隐藏状态，5120 维"]
    E --> A["参考 latent 行，保存条件锚点"]
    S["请求宽高、种子"] --> N["在生成画布上初始化目标噪声行"]
    C --> B["打包文本、参考行与目标行，使用多模态 RoPE"]
    A --> B
    N --> B
    B --> D["50 层单流 DiT，单个正向分支"]
    D --> P["选用本步 PDD 输出头，计算目标速度"]
    P --> U["Euler 更新目标行"]
    U -->|"进入下一步，参考行恢复锚点"| D
    U -->|"第 6 步结束"| V["还原图像 latent，24 层 2D ViT VAE 解码"]
    V --> O["必要时缩回请求尺寸，输出一张图像"]
```

</details>

图中参考路径仅在编辑请求出现。图像流水线从 `vae/` 加载模块，共享运行时内部把它命名为 `video_vae`。发布配置 `audio_enabled=false`，该流水线处理一幅画布，省去音频编码、采样和音视频封装。[流水线源码][pipeline] · [DiT 配置][dit]

## 权重、特征与尺寸

| 部件 | 公开配置 | 推理时传递的数据 |
| --- | --- | --- |
| 文本与语义编码 | 复用 MiniMax-H3 的 Qwen3-VL；编码器权重从 `MiniMaxAI/MiniMax-H3/text_encoder` 加载 | prompt 和可选参考图进入编码器，第 50 层特征进入 DiT；本地提示词最多 4096 tokens |
| 图像编码 | CNN，空间步长 16，latent 24 通道 | 编辑时将每张图送入语义编码器之外，再保留一份 VAE 空间条件。SGLang 按 EXIF 校正方向，分别为 Qwen 和 VAE 缩放参考图 |
| DiT 主干 | 约 33.1B，50 层，隐藏宽 5376，56 个注意力头，每头宽 128，FFN 宽 14336；文本 token refiner 为 2 层 | 同一 packed sequence 供稠密注意力读取。图像 latent 以 2×2 patch 入模，每个目标 token 覆盖 32×32 像素 |
| PDD 与解码 | 六个分步输出头，共用一个主干；VAE 解码器 24 层、16 头 | 每步由当前输出头预测目标行，最终 VAE 将去噪后的潜变量映射回 RGB |

例如请求 4096×4096。由上述两级空间步长可推得，VAE 网格为 256×256，每格 24 通道；再打包成 128×128 = **16,384 个目标图像 token**，每个 patch 含 96 个 latent 数值。文本及编辑参考 token 另计。给第二张参考图会增加条件长度，目标网格大小由请求画布决定。[DiT 配置][dit] · [VAE 配置][vae] · [上游部署说明][cookbook]

## 一次请求的执行顺序

1. **选择入口和画布。** 文生图向 `/v1/images/generations` 发送 JSON；编辑向 `/v1/images/edits` 发送表单，重复的 `image` 字段保持输入顺序。提示词用 `<Picture 1>`、`<Picture 2>` 指定素材角色。本地默认最小生成面积为 4,194,304 像素；例如请求 1024×1024 时，内部用 2048×2048，最后以 LANCZOS 缩回。大画幅可原生生成。[上游部署说明][cookbook]
2. **形成语义与空间条件。** 提示词直接进入编码器。本地输入无需 chat template。参考图为 Qwen 分支缩至短边 1024，为 VAE 分支按策略调整至短边 1024–2048；两条路径分别向主干提供语义特征与空间行。用直接写好的完整描述即可推理，亦可先运行独立的 [Image-PE](minimax-h3-image-pe.md) 获取扩写提示。[模型卡][card] · [上游部署说明][cookbook]
3. **初始化与排步。** 从请求种子采样目标噪声；发布文件给出七个噪声水平，依次约为 `1 → 0.967524 → 0.887549 → 0.75 → 0.532774 → 0.232009 → 0`，共六个区间。每个区间对应一个融合输出头；本地常规生成固定六步。[PDD 配置][pdd] · [时间表实现][schedule]
4. **六次网络前向。** 以第 k 个区间为例，上游将 `t = 1 − σ[k]` 输入时间条件，单次前向得到速度 `v`，用 `x ← x + (σ[k] − σ[k+1]) × v` 更新目标行。编辑时将前部参考行恢复为条件锚点，参考的条件时间固定。这样目标能逐步改变，而同一张参考图持续参与注意力。发布采样只走正分支，无额外负提示前向。[去噪循环][loop]
5. **解码和返回。** 从最终潜变量重组空间网格，VAE 解码器生成像素，高分辨率可以按重叠 tile 解码后拼合。按请求尺寸处理后，本地示例从 `data[0].b64_json` 读取 PNG。BF16 是 DiT 的主要精度，部分嵌入、时间和输出层保留 FP32，VAE 权重以 FP32 发布；上游的量化、分片和分块属于运行配置。[模型卡][card] · [上游部署说明][cookbook]

## 请求与复核

支持该图像模型的上游 SGLang 可使用 `sglang serve --model-path MiniMaxAI/MiniMax-H3-Image --port 30000 --warmup-mode off`。该路径需能读取图像权重和 H3 文本编码器。下列是一个单图 JSON 请求体，可用于 `POST /v1/images/generations`。[启动和请求示例][card]

```json
{
  "prompt": "A single pale ceramic cup on a dark walnut table, daylight from the left, fine surface texture.",
  "size": "4096x4096",
  "seed": 42,
  "generator_device": "cpu",
  "response_format": "b64_json"
}
```

常见约 16 MP 画布还有 4736×3552（4∶3）、5472×3072（16∶9）、6272×2688（21∶9）。这些值体现宽高比改变时的近似等面积设计。复核时记录请求尺寸、内部最小生成面积、参考顺序、生成器设备、模型修订和算子精度。本文依据公开配置和源码解释执行过程，示例与张量数量未作 GPU 实测。[模型卡][card] · [上游部署说明][cookbook]


<a id="operators"></a>

## 推理算子与张量


Nt 为目标行数，随内部生成尺寸变化。扩写属于可选前置模型。网络算子分别见 [Qwen](h3-encoder.md#operators)、[六步图像 DiT](image-dit.md#operators) 和 [图像 VAE](image-vae.md#operators)。

### 请求特有的算子执行顺序

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| 画布缩放、对齐与双路 resize | 由请求高宽求内部生成尺寸，编辑参考分别为语义和 VAE 缩放 | 请求画布、按顺序的原图 | 目标 latent 网格与两套参考图输入 | 本地默认最小面积 4194304；Qwen 短边 1024，VAE 参考短边按策略取 1024–2048 | 使小请求和多参考编辑都符合各网络的空间输入约定。 |
| randn 与 posterior.sample | 同一生成器依次采目标噪声、各参考的锚点噪声，再供各参考后验抽样 | 请求 seed、目标和各张参考网格 | [Nt,96] 目标噪声与逐参考的空间条件 | 参考按输入顺序；文生图只有目标噪声；视觉 latent 24 通道 | 固定 seed 时须保持抽样顺序才能复现同一编辑条件。 |
| 参考锚点混合与 PDD 步进 | 每步读取固定参考，用当前输出头速度更新目标行 | 语义、参考、目标与相邻 sigma | [Nt,96] 的最终画布行 | τ=0.999；6 步，目标更新乘 σᵢ−σᵢ₊₁；每步一次正条件主干前向 | 保留编辑依据并生成唯一目标画布。 |
| VAE 解码与 Lanczos resize | 恢复目标网格、解码像素，内部画布较大时再重采样 | 最终目标行和请求尺寸 | 请求大小的 RGB 图像 | 空间 latent 步长 16，DiT patch=2×2；例如 2048²→1024² 使用 Lanczos | 将内部生成分辨率与用户要求的输出分辨率对应。 |

[图像流水线][pipeline] · [模型与默认设置][card] · [请求尺寸说明][cookbook] · [去噪实现][loop]

[返回 H3 模型索引](README.md)

[card]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/README.md
[index]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/model_index.json
[dit]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/transformer/config.json
[vae]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/vae/config.json
[pdd]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/pdd_config.json
[pipeline]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py#L507
[schedule]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/time_request.py#L116
[loop]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py#L742
[cookbook]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/docs/cookbook/diffusion/MiniMax/MiniMax-H3-Image.mdx
