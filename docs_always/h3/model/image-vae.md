# MiniMax-H3-Image VAE：编辑参考编码与二维像素解码

H3-Image 的 `vae/` 是一份独立发布的图像 VAE。编辑请求使用编码端把参考图变成空间条件；文生图和编辑都使用解码端还原最终画布。视觉 latent 延续 H3 的 24 通道、16 倍空间压缩，图像版本选择专用的二维 ViT 解码器。[图像模型卡][image-card] · [图像 VAE 配置][image-vae-conf]

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![图像 VAE 与二维 ViT 解码器](architecture/12-image-vae.svg)](architecture/12-image-vae.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| 图像 VAE 与二维 ViT 解码器 | [SVG](architecture/12-image-vae.svg) | [Excalidraw](architecture/12-image-vae.excalidraw) |

## 架构图

![MiniMax-H3-Image VAE：编辑参考编码与二维像素解码的架构图](figures/image-vae.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    I["有序参考图"] --> C["图像预处理与 CNN 编码"]
    C --> N["24 通道参考 latent → 按通道标准化"]
    N --> P["2×2 patch：每行 96 个值"]
    P --> D["作为固定参考进入图像 DiT"]
    D --> Z["取最终目标行 → 还原目标网格与通道统计"]
    Z --> VI["单帧 latent → 二维投影"]
    VI --> B["24 个二维 ViT 解码块"]
    B --> O["展开 RGB 像素，按目标画布输出"]
```

</details>

| 构件 | 发布值与作用 |
|---|---|
| latent 统计 | mean 与 std 各有 24 项，编码与解码必须用相反方向的变换 |
| 解码器 | `vit_decoder_2d=true`，24 层，16 heads × 64 = 1024 宽，门控 SiLU FFN，Q/K 使用 RMSNorm，RoPE 比例 0.5 |
| 单帧路径 | 上游可以沿用 `[B,C,1,H,W]` 容器；在二维解码入口摘去长度为一的时间维，通过二维后投影与 ViT，再将图像交给输出处理 |
| 大画布 | 发布配置支持 tile 编解码，tile 大小 256、最小重叠 64。tile 的边界与 DiT 以 2×2 latent 为单位的 patch 是两个尺度 |

[图像 VAE 参数][image-vae-conf] · [2D 与 3D 分支][visual-kl] · [ViT 实现][visual-vit]

4096×4096 的正方形生成画布对应 256×256 个 24 维 latent，进入 DiT 时展为 16384 行，每行 96 维。反方向重建时先移除所有参考行，再恢复这张唯一的目标网格。若张量形状正确却发现参考图被误当输出，应先核对去噪阶段的目标范围；若差异只在像素域出现，再查均值、标准差、解码器选择和最终尺寸处理。[图像去噪实现][loop] · [图像解码分支][decode-stage] · [完整图像流水线](minimax-h3-image.md)


<a id="operators"></a>

## 推理算子与张量


h、w 是图像 latent 的高、宽。单帧输入在外层沿用 BCTHW；二维后投影和解码器接收 BCHW。编码 CNN 的残差和后验计算见[视觉编码算子](visual-vae.md#operators)。

### 参考图与目标图的空间变换

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| CNN、quant_conv 与后验采样 | 压缩参考图，预测高斯分布参数并重参数采样 | 每张编辑参考 [B,3,1,H,W] | [B,24,1,h,w]；标准化后为固定参考的来源 | 空间下采样 16；quant_conv 为 k1 Conv3d；图像编辑后验沿用请求生成器 | 把每张参考的构图编码成独立的空间条件。 |
| unpatchify 与反标准化 | 逆转 DiT 的 2×2 空间打包，做 z×std+mean | 4096² 例的目标 [16384,96] | [1,24,1,256,256] | 24 项均值、标准差；只取目标行 | 清除布局中的参考与填充，恢复单幅目标。 |
| squeeze、Conv2d 与 Linear | 摘去单帧时间轴，逐点混合通道，展平 HW 再投影 | [B,24,1,h,w] | N=h×w 个 1024 维 token，加后缀后 [B,N+5,1024] | post_quant_conv k1，24→24；Linear 24→1024，4 个寄存器与 1 个零后缀 | 进入二维像素解码器。 |
| 二维 RoPE / SDPA / 门控 FFN | RMSNorm、QKV、逐头 QK 归一化，旋转后双向聚合，再以门控 FFN 混合通道 | [B,N+5,1024] 与 HW 坐标 | 同形，进入下一个解码块 | 24 层、16 头×64，旋转 32 维、theta=100；FFN 门控 SiLU；残差逐通道缩放 | 在图像平面上传播上下文以重建纹理。 |
| LayerNorm、Linear 与像素 unpack | 归一化后读出每位置 RGB patch，去后缀并重排 | [B,N+5,1024] | [B,3,16h,16w] | Linear 1024→768，768=3×16×16；tile_size=256、最小重叠 64 | 恢复完整生成画布，大图可在重叠 tile 间融合。 |

[图像 VAE 发布参数][image-vae-conf] · [二维入口与后验][visual-kl] · [ViT 解码器][visual-vit]

[返回 H3 模型索引](README.md)

[decode-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/decoding.py
[image-card]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/README.md
[image-vae-conf]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/vae/config.json
[loop]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py
[visual-kl]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae/klvae.py
[visual-vit]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae/vae_vit.py
