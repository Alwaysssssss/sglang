# H3 Latent Upscaler：直接放大视频潜空间的 3D 卷积模型

NVlabs 的公开再生成流程采用 LBH-123-AI 的 H3 latent 放大器。该网络有自己的权重，输入和输出都是 H3 的 24 通道视觉 latent。它负责把草稿搬到高分辨率网格，提供后续加噪和精炼的初值；RGB 输出由末端视觉 VAE 负责。[原作者项目][up-author] · [集成说明][nv]

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![Latent Upscaler 的时空残差网络](architecture/14-latent-upscaler.svg)](architecture/14-latent-upscaler.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| Latent Upscaler 的时空残差网络 | [SVG](architecture/14-latent-upscaler.svg) | [Excalidraw](architecture/14-latent-upscaler.excalidraw) |
| FL2VA 与 Ref2VA-IC 两种精炼器 | [SVG](architecture/15-open-refiners.svg) | [Excalidraw](architecture/15-open-refiners.excalidraw) |

## 架构图

![H3 Latent Upscaler：直接放大视频潜空间的 3D 卷积模型的架构图](figures/latent-upscaler.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    X["24 × T × h × w：草稿 latent"] --> C["输入 3D 卷积：24 → 512"]
    S["目标尺寸与缩放量"] --> E["缩放量编码：1 → 64"]
    C --> L["低分辨率残差块与时间卷积"]
    E --> L
    L --> I["三线性插值至目标网格，T 保持"]
    I --> H["高分辨率残差块与时间卷积"]
    E --> H
    H --> O["归一化与 3D 卷积：512 → 24"]
    O --> Z["24 × T × H × W：交给精炼器"]
```

</details>

## 权重怎样对应到图中

本地可读的 `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` 张量头给出入口核 `[512,24,3,3,3]` 和出口核 `[24,512,3,3,3]`。插值前后各有 12 个带缩放嵌入的残差块，每侧另有 6 个深度时间卷积，时间核为 5，例子权重形状 `[512,1,5,1,1]`。这些数字对应这份 v1 权重；节点代码会根据载入权重推断模型配置。[上游放大器][up-author] · [本机集成源码](/afs-mt/shanhai-ai/chenzx/Open-H3-Regenerate-2K/open_h3/upscaler_node.py) · [模型权重目录](/afs-mt/shanhai-ai/chenzx/Open-H3-Regenerate-2K/weights/latent_upsampler)

`LatentResizer3D._forward_seg` 先嵌入缩放量、在原网格上提取特征，再用三线性插值改变特征图的空间尺寸；目标网格上的残差层接下来可以学习修正插值产生的平滑。集成 wrapper 把目标 latent 高宽换算成像素尺寸后交给节点，选择 BF16 计算、32 像素对齐，并取回 FP32 表示供精炼器使用。目标时间长度与输入相同。[本机调用封装](/afs-mt/shanhai-ai/chenzx/Open-H3-Regenerate-2K/open_h3/upscaler.py) · [开放实现][nv-code]

例如目标为 2560×1440 时，对应视觉 latent 空间网格为宽 160、高 90。对于 `T=37` 的草稿，结果的形状是 `[24,37,90,160]`；进入 DiT 后 2×2 patch 才把每个时间位置变为 45×80 行。若误把这里的 H、W 当作已经 patchify 的尺寸，目标 token 数会差四倍。单独比较放大器时，应保持输入 latent 与归一化一致，在向结果注入精炼噪声前取样。[视觉 VAE](visual-vae.md) · [初版精炼器](open-regenerate-2k.md)


<a id="operators"></a>

## 推理算子与张量


以下尺寸来自已核查的 v1 BF16 权重和配套节点。记输入为 [B,24,T,h,w]，目标为 [B,24,T,H,W]，缩放主要改变空间轴。

### 潜空间放大的前向算子

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| 通道标准化与输入 Conv3d | 用 24 项统计量标准化，再提取三维邻域特征 | [B,24,T,h,w] | [B,512,T,h,w] | 入口 W[512,24,3,3,3]、stride=1、padding=1 | 在原网格上建立高通道表示。 |
| 缩放量 MLP | 将实际空间倍率减 1，用两层线性及 SiLU 编码 | 每样本 1 个倍率偏移 | 64 维 embedding，广播到各块 | 1→64→64；节点传 effective_scale 和目标 (T,H,W) | 让同一套卷积能适配不同放大倍数。 |
| ResBlockEmb3D | GroupNorm→SiLU→Conv3d；条件产生 scale、shift 调制第二次 Norm；SiLU→Dropout→Conv3d 后加回 x | 512 通道网格、64 维条件 | 同形网格 | Norm 32 组，卷积 k3；条件线性 64→1024 再拆两半；推理 eval 下 Dropout 直通 | 在原网格和目标网格分别学习细节修正，各执行 12 个块。 |
| 深度时间卷积与逐点卷积 | Norm 与 SiLU 后逐通道卷积时间，再用 k1 混合通道，残差加回 | [B,512,T,h,w] 或高分辨率同形通道输入 | 同形 | depthwise 核 [512,1,5,1,1]、groups=512；pointwise 512→512；每侧 6 个模块 | 从相邻帧得到细节线索，同时保持时间轴长度。 |
| trilinear interpolate | 按指定大小对三维特征插值 | [B,512,T,h,w] | [B,512,T,H,W] | size=(T,H,W)、align_corners=false，无学习参数 | 把两个残差网络连接起来，第二组卷积直接在新网格上工作。 |
| 输出 Conv3d 与反标准化 | Norm→SiLU→k3，再计算 y×std+mean | 高分辨率 [B,512,T,H,W] | [B,24,T,H,W] | W[24,512,3,3,3]；示例 H=90、W=160，对应像素 1440×2560 | 给后续高分辨率加噪与精炼提供 H3 latent。 |

[作者实现][up-author] · [本机推理节点](/afs-mt/shanhai-ai/chenzx/Open-H3-Regenerate-2K/open_h3/upscaler_node.py)

[返回 H3 模型索引](README.md)

[nv]: https://nvlabs.github.io/Sana/Open-H3-Regenerate-2K/
[nv-code]: https://github.com/NVlabs/Sana/tree/sol-engine/models/Open-H3-Regenerate-2K
[up-author]: https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler
