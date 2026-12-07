# MiniMax-H3-Image DiT：六个 PDD 步区间与共享主干

图像检查点把文生图与编辑统一到单幅画布的去噪。它沿用 H3 单流架构，发布配置关闭音频分支，并为固定六步轨迹提供分步输出头。与[音视频 Omni-Transformer](omni-transformer.md)共用上游代码时，应按图像 release 的 sigma 表和输出头选择逻辑解释每一步。[图像 DiT 配置][image-dit-conf] · [PDD 网格][image-pdd]

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![图像 DiT 与六步 PDD](architecture/11-image-pdd.svg)](architecture/11-image-pdd.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| 图像 DiT 与六步 PDD | [SVG](architecture/11-image-pdd.svg) | [Excalidraw](architecture/11-image-pdd.excalidraw) |
| 文本精炼、时间嵌入与 AdaLN | [SVG](architecture/05-conditioning.svg) | [Excalidraw](architecture/05-conditioning.excalidraw) |
| 单个 DiT 主块、联合注意力与双输出头 | [SVG](architecture/06-omni-block.svg) | [Excalidraw](architecture/06-omni-block.excalidraw) |
| 图像 VAE 与二维 ViT 解码器 | [SVG](architecture/12-image-vae.svg) | [Excalidraw](architecture/12-image-vae.excalidraw) |

## 架构图

![MiniMax-H3-Image DiT：六个 PDD 步区间与共享主干的架构图](figures/image-dit.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    Q["Qwen 语义行"] --> P["文本精炼与联合行打包"]
    R["编辑时的参考 latent"] --> P
    X["目标图像 latent"] --> P
    P --> H["共享 50 层 Transformer 主干"]
    S["步编号与配置中的 sigma 区间"] --> H
    S --> O["选择本区间的 PDD 输出头"]
    H --> O
    O --> V["预测目标行速度"]
    V --> U["用本区间步长更新目标"]
    U -->|"后续区间"| P
    U -->|"末端 sigma 为零"| D["交给二维图像 VAE"]
```

</details>

**维度。** 条件语义宽 5120，图像 patch 宽 96。两层 token refiner 与输入投影为主干准备 5376 维行。联合注意力有 56 个 128 维头，FFN 中间宽 14336；单个目标行最终回到 96 维速度。配置中还可看到 `audio_latents_dim` 这一通用字段，实际图像 release 的 `audio_enabled=false` 决定此路径无声音目标。[发布 DiT 配置][image-dit-conf] · [主干实现][dit]

**采样。** 发布网格依次约为 `1.0000, 0.9675, 0.8875, 0.7500, 0.5328, 0.2320, 0`。七个点形成六个区间；每个区间使用对应输出头，主干复用。上游在 FP32 中对目标行执行 `x_next = x + (σ_i−σ_next) × v_i`。精确复现应读取 JSON 原值并采用运行时的浮点时间换算。编辑时参考进入同一条序列并供每个区间读取；外部维护的参考锚点不会被目标行更新覆盖。[原始网格][image-pdd] · [时间换算][time] · [图像步进实现][loop]

**检查位置。** 两条编辑请求若第一步就分叉，先核对参考图顺序、两个编码路径的网格、目标噪声和位置索引。若只有某一区间开始分叉，应保存该区间起止 sigma、输出头编号、输出速度和更新前后的目标后缀。若目标 latent 一致，问题转到[图像 VAE](image-vae.md)与缩放处理。[完整图像模型与请求](minimax-h3-image.md)


<a id="operators"></a>

## 推理算子与张量


图像权重使用与视频相同宽度的单流主干。本表给出图像特有的算子与参数；Q/K RMSNorm、RoPE、SDPA、AdaLN、SwiGLU 的公式和逻辑矩阵形状见[共享主块算子](omni-transformer.md#operators)。

### 从目标图像行到 PDD 速度

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| 图像 patch 投影与语义精炼 | 映射图像行，投影并精炼语义行，按位置组装 | 4096² 时目标 [16384,96]，另有编辑参考及 [L,5120] 语义 | packed [S,5376] | 图像投影 96→5376；语义投影 5120→5376、refiner ×2；audio_enabled=false | 让固定参考、文字、单幅目标共享注意力。 |
| 时间条件与稠密 Transformer | 用 tᵢ=1−σᵢ 调制块，在联合序列上做注意力和前馈 | packed [S,5376]、三轴坐标、逐行时间 | [S,5376] | 50 块、56 头×128、FFN 14336；固定参考时间 τ=0.999 | 使目标同时读取参考与语义，且随当前区间改变修正方向。 |
| PDD 分步 Linear | 按区间 i 选择权重 Wᵢ 和 bᵢ，读取目标速度 | 最终归一化并调制的 hidden、i | 每目标行 96 维速度 | 6 个区间各自的融合输出头；单头 W[96,5376]、b[96]；主干复用 | 同一主干在不同噪声区间使用各自的速度读出。 |
| Euler 逐元素更新 | x_next=x+(σᵢ−σᵢ₊₁)vᵢ，保持或恢复固定条件前缀 | 目标状态和速度，形状均 [Nt,96] | 同形目标，最后还原 24 通道网格 | FP32；网格约为 1/.967524/.887549/.75/.532774/.232009/0 | 六次前向完成一张图，不将每步输出误解成六幅图。 |

[图像权重配置][image-dit-conf] · [PDD sigma 表][image-pdd] · [分步头实现][dit] · [采样循环][loop]

[返回 H3 模型索引](README.md)

[dit]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py
[image-dit-conf]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/transformer/config.json
[image-pdd]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/pdd_config.json
[loop]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py
[time]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/time_request.py
