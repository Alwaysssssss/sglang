# NVlabs Open-H3-Regenerate-2K-IC：把干净草稿留在每一步的上下文中

IC 版使用 H3 的 Ref2VA 主干。它将低分辨率草稿编码为只读参考前缀，把高分辨率目标放在另一段序列。这样，后期重绘面部、嘴形或文字时，模型依然可以回看未经加噪的原始草稿。作者冻结底座，训练 IC LoRA，训练损失只施加在目标 token 上。[作者 IC 方法][nv] · [发布源码][nv-code]

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![FL2VA 与 Ref2VA-IC 两种精炼器](architecture/15-open-refiners.svg)](architecture/15-open-refiners.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| FL2VA 与 Ref2VA-IC 两种精炼器 | [SVG](architecture/15-open-refiners.svg) | [Excalidraw](architecture/15-open-refiners.excalidraw) |
| Latent Upscaler 的时空残差网络 | [SVG](architecture/14-latent-upscaler.svg) | [Excalidraw](architecture/14-latent-upscaler.excalidraw) |
| 首尾帧与有序多模态参考 | [SVG](architecture/02-video-conditions.svg) | [Excalidraw](architecture/02-video-conditions.excalidraw) |

## 架构图

![NVlabs Open-H3-Regenerate-2K-IC：把干净草稿留在每一步的上下文中的架构图](figures/open-regenerate-2k-ic.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    V["低分辨率草稿"] --> Z["VAE 编码 → 干净参考 latent"]
    V --> Q["草稿帧与原 prompt → Qwen 语义"]
    Z --> P["每步保留参考前缀"]
    Z --> U["up3 或 up4：放大草稿后加噪"]
    N["hf8：从纯噪声出发"] --> D["Ref2VA 加 IC LoRA"]
    P --> D
    U --> D
    Q --> D
    D --> G["只更新高分辨率目标行"]
    G --> O["VAE 解码画面，封装草稿音轨"]
```

</details>

| 采样模式 | 高分辨率目标从哪里开始 | 参考如何持续生效 |
|---|---|---|
| `hf8` | 纯噪声，完整八步 | 每一步都能关注干净草稿 |
| `up3` | 放大后的 latent 加噪至 σ≈0.835，走最后三步 | 保留参考前缀，同时目标已有空间初始化 |
| `up4` | 放大后的 latent 加噪至 σ≈0.923，走最后四步 | 同样读取干净参考，目标起始噪声更高 |

**一次输入、两份视觉表示。** 在 up3/up4 中，同一草稿一份作为低分辨率干净条件进入 Ref2VA，一份经空间放大和加噪作为目标初值；hf8 只需要前者作参考。Qwen 对原始提示和草稿帧编码，提供语义条件。两段视觉 latent 拥有各自的时空网格和更新标志。[作者推理配方][nv]

**输出边界。** 该项目公开配方在 2K 使用快速 H3 VAE、4K 使用 H3 VAE，成片沿用草稿音轨。这里的“音画同步”依赖画面运动和草稿音轨的时间对应。若时间同步正确但嘴形或商标漂移，检查参考前缀是否按原顺序保留、每步是否只更新目标，以及运行的是 hf8、up3 还是 up4。与 [FL2VA 精炼初版](open-regenerate-2k.md) 对比时，应使用同一草稿和相同输出分辨率。[IC 版实验与实现][nv]


<a id="operators"></a>

## 推理算子与张量


IC 版以草稿作每一步可见的参考，Ref2VA 负责编码上下文。下列标记 R 为参考视觉行数，N 为高分辨率目标行数。

### 草稿前缀与高分辨率目标

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| 双路参考编码 | 同一草稿帧送 VAE 形成连续视觉行，并随原提示送 Qwen 形成语义行 | 低分辨率草稿和文本 | [R,96] 空间参考、[L,5120] 语义条件 | VAE latent 24 通道、patch 1×2×2；语义由 H3 Encoder 提取 | 每步保留原草稿中的空间和身份信息。 |
| 目标初始化 | hf8 采样纯噪声；up3/up4 将放大草稿与同形噪声线性混合 | 目标网格、seed；后两种另需放大器输出 | 目标 [N,96] | hf8 八步；up3 起点 σ≈0.835、三步；up4 起点 σ≈0.923、四步 | 给带参考的重画选择不同起始噪声强度。 |
| 拼接、联合注意力与目标切片 | 在独立网格上定位参考和目标，Ref2VA+IC LoRA 前向后取目标速度 | 只读前缀 [R,96]、可写目标 [N,96]、语义与时间 | 更新后的 [N,96]，下步继续读同一参考 | 主干隐藏宽 5376；索引、坐标按参考和目标区间分别构造 | 让重画中的脸、文字与运动在后续步仍能回看源帧。 |
| 逆打包、解码与音轨复用 | 将最终视觉行恢复网格，解码为帧后封装草稿音轨 | 生成目标与原始音轨 | 带源声音的高分辨率视频 | 每行 96=24×2×2；项目按分辨率选择对应 VAE 配方 | 单独精炼画面时保持源音轨及其时间对应。 |

[作者的 IC 模式与精炼配方][nv] · [开放源码][nv-code]

[返回 H3 模型索引](README.md)

[nv]: https://nvlabs.github.io/Sana/Open-H3-Regenerate-2K/
[nv-code]: https://github.com/NVlabs/Sana/tree/sol-engine/models/Open-H3-Regenerate-2K
