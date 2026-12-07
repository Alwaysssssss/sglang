# NVlabs Open-H3-Regenerate-2K：用草稿 latent 初始化的少步精炼器

这是推理总览附录中引用的 NVlabs 开放实现。作者冻结 H3 Transformer 和视频 VAE，用高分辨率原片与其退化版本训练精炼 LoRA，再将其与 FL2VA Turbo、LMS Sharp 适配器合并。推理在高分辨率 latent 网格上执行少步精炼，底座为 FL2VA。[作者方法与训练说明][nv] · [开放实现][nv-code]

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![FL2VA 与 Ref2VA-IC 两种精炼器](architecture/15-open-refiners.svg)](architecture/15-open-refiners.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| FL2VA 与 Ref2VA-IC 两种精炼器 | [SVG](architecture/15-open-refiners.svg) | [Excalidraw](architecture/15-open-refiners.excalidraw) |
| Latent Upscaler 的时空残差网络 | [SVG](architecture/14-latent-upscaler.svg) | [Excalidraw](architecture/14-latent-upscaler.excalidraw) |

## 架构图

![NVlabs Open-H3-Regenerate-2K：用草稿 latent 初始化的少步精炼器的架构图](figures/open-regenerate-2k.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    V["草稿视频"] --> E["H3 视觉 VAE 编码一次"]
    E --> Z["低分辨率 24 通道 latent"]
    I["已有 H3 草稿 latent"] --> Z
    Z --> U["3D 卷积 latent 放大器"]
    U --> N["高分辨率 latent 与高斯噪声混合"]
    T["提示词 → 文本特征"] --> D["FL2VA 主干与合并的精炼 LoRA"]
    N --> D
    D --> S["三次 Euler 更新至 sigma 0"]
    S --> O["视觉 VAE 解码为高分辨率帧"]
```

</details>

## 各部件承担什么

1. **取得草稿表示。** 已有 H3 latent 可直接使用；输入 MP4 时先用 H3 VAE 编码。后续 3D CNN 直接改变 latent 的空间尺寸，时间轴与通道数保持。作者举例把 36×64 的 latent 网格放大到 90×160，对应最终 1440×2560 像素。
2. **确定初始化与条件。** 在放大后的 latent 上注入噪声，起点仍保留草稿的粗略布局。文字提供镜头和主体语义。精炼 LoRA 学习恢复高分辨率细节，Turbo 适配少步计算，Sharp 适配清晰度。适配器合并后使用一个主干前向。
3. **高分辨率精炼与还原。** 公开三步基线的 sigma 约为 0.909 → 0.857 → 0.667 → 0，CFG 关闭，每步执行一次全分辨率预测。最终解码器把精炼 latent 转成帧。选择加速 VAE 或推理 kernel 时应同时记录解码器版本与质量设置。

[放大器的逐层结构](latent-upscaler.md) · [项目页的初始化、放大器与步进说明][nv] · [推理入口][nv-code]

草稿在这条路径上的主要作用是初始化。若后续重画改变了口型、小字或身份特征，先比较草稿、放大后的 latent 解码及最终帧，以确定偏差出现在放大还是精炼阶段。后续 [IC 版](open-regenerate-2k-ic.md) 增加了每步都可访问的干净参考；[官方托管 2K](regenerate-2k.md) 的公开协议另有输入要求，内部算法没有披露。[两版对照][nv]


<a id="operators"></a>

## 推理算子与张量


以下是 NVlabs 的 FL2VA 开放实现。24 通道 CNN 的全部卷积参数见[潜空间放大器](latent-upscaler.md#operators)，联合主干矩阵尺寸见[DiT](omni-transformer.md#operators)。

### FL2VA 草稿精炼

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| VAE 编码与 latent 放大 | 将源视频编码或直读草稿 latent，三维卷积和插值提高空间分辨率 | RGB 草稿或 [24,T,h,w] | 目标网格 [24,T,H,W] | 24 通道；H、W 由目标分辨率 /16 得到；T 保持 | 建立含草稿布局的精炼初值。 |
| randn、patchify 与线性混合 | x_start=(1−σ₀)z_up+σ₀ε | 放大后的目标行、同形高斯噪声 | FP32 目标状态 [T×H×W/4,96] | patch=1×2×2；默认三步 σ₀=0.909375；seed 控制 ε | 在保留草稿信息的同时为细节重画留出空间。 |
| 带 LoRA 的线性映射与 FL2VA 前向 | 适配器提供线性层权重增量，随后主干对高分辨率目标预测速度 | 目标状态、文本与当前时间 | 每目标行的 96 维速度 | 逻辑权重 W_eff=W+ΣsⱼBⱼAⱼ；合并的精炼、Turbo、Sharp 适配器按发布配方加载 | 把预训练 FL2VA 用于少步高分辨率精炼。 |
| Euler 更新与 VAE 解码 | state += (σᵢ−σᵢ₊₁)×velocity，最后逆打包并解码 | 目标行与速度 | 高分辨率 latent，再到 RGB 帧 | 3 步网格约 .909375/.857143/.666667/0；CFG=1；状态用 FP32 | 完成三次全网格修正后回到像素域。 |

[作者的方法与发布配方][nv] · [参考实现][nv-code] · [本机逐步计算](/afs-mt/shanhai-ai/chenzx/Open-H3-Regenerate-2K/open_h3/pipeline.py)

[返回 H3 模型索引](README.md)

[nv]: https://nvlabs.github.io/Sana/Open-H3-Regenerate-2K/
[nv-code]: https://github.com/NVlabs/Sana/tree/sol-engine/models/Open-H3-Regenerate-2K
