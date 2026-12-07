# H3-VisualVAE：因果 3D 卷积编码器与 36 层 ViT 解码器

视觉 VAE 在视频 Base 里出现两次：输入侧把参考图／帧序列编码成时空条件，输出侧把 DiT 生成的目标 latent 还原为 RGB。两侧共享一套 latent 表示，网络结构却不对称。发布配置指定因果编码、非因果解码，latent 有 24 个通道。[模型配置][v-config] · [底层网络配置][visual-source] · [网络组装][visual-kl]

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![VisualVAE 六级因果编码器](architecture/08-visual-encoder.svg)](architecture/08-visual-encoder.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| VisualVAE 六级因果编码器 | [SVG](architecture/08-visual-encoder.svg) | [Excalidraw](architecture/08-visual-encoder.excalidraw) |
| VisualVAE 三维 ViT 解码器 | [SVG](architecture/09-visual-decoder.svg) | [Excalidraw](architecture/09-visual-decoder.excalidraw) |

## 架构图

![H3-VisualVAE：因果 3D 卷积编码器与 36 层 ViT 解码器的架构图](figures/visual-vae.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    RGB["参考 RGB 图或连续帧"] --> PX["像素预处理与分窗"]
    PX --> CNN["EncoderFCN3D：因果卷积、残差块、时空下采样"]
    CNN --> POST["quant_conv → 对角高斯后验"]
    POST --> Z["采样 24 通道 latent → 逐通道标准化"]
    Z --> P["1×2×2 patchify → 96 维视觉条件行"]
    P --> D["H3 DiT 与目标噪声联合计算"]
    D --> G["最终目标行 → unpatchify → 反标准化"]
    G --> VI["post_quant_conv → latent token 投影"]
    VI --> VT["非因果 ViT3DDecoder：36 层"]
    VT --> O["像素 patch 展开、窗口拼合、还原颜色和裁边"]
```

</details>

## 层级与压缩率

| 结构 | 配置与解释 |
|---|---|
| 3D CNN 编码塔 | 输入 RGB，基宽 128，六组通道倍率 `[1,2,2,4,4,8]`，配置每级 2 个残差块。空间下采样倍率 `[2,2,2,2,1,1]` 合计 16；时间倍率 `[1,2,2,1,1,1]` 合计 4 |
| 后验 | `quant_conv` 用 1×1×1 卷积处理两组 24 通道的分布参数；视觉条件路径在固定 seed 42 的作用域中采样。随后用权重给出的 24 个 mean/std 标准化 |
| 标准视频解码塔 | `post_quant_conv`、latent token 线性投影、寄存器／后缀位置、三维 RoPE、36 层 Transformer、输出投影与像素 patch 重组。配置为 32 heads × 64，即块内宽 2048，使用 RMSNorm、门控 SiLU FFN，RoPE 比例 0.75 |
| 时间窗与空间 tile | 外层配置 `vae_clip_length=17`、`vae_token_drop=3`，tile 大小 256，最小重叠 64。它们属于 VAE 运行配方；DiT 的 1×2×2 patch 是后续的另一层打包 |

[底层维度][visual-source] · [ViT 解码实现][visual-vit] · [视频 VAE 运行配置][v-config] · [后验采样与标准化][keyframe]

## 从 124 帧推回计算网格

对 1344×768、124 帧的目标，运行时按 `F=17n+5` 计算视频 latent 时间 `Tv=5n+2`，此处 n=7、Tv=37。原始 BCTHW 张量为 `[1,24,37,48,84]`。DiT 打包后的行数为 `37×24×42=37296`，行宽 `24×2×2=96`。单张关键帧在相同画布占一个 latent 面，即 1008 行。上述 Tv 已反映窗口边界；直接把 F 除以 4 会得到错误的时间长度。[窗口形状][time] · [打包函数][tokens]

解码方向先按目标行索引取回生成结果，恢复 BCTHW，再做 `z_raw = z_norm × std + mean`。ViT 在窗口／tile 内解码、拼合，processor 撤销像素归一化，并按目标尺寸裁掉右侧或底部补齐。参考图片已经标准化的 latent 应直接进入 DiT；若误用原始 latent 或把 mean/std 反向使用，空间尺寸可以完全正确，颜色与预测仍会失真。[解码 stage][decode-stage] · [逐通道统计][v-config]


<a id="operators"></a>

## 推理算子与张量


记 h、w 为 latent 空间尺寸，N 为单个解码窗或 tile 中的位置数。下表给出完整网络的逻辑形状，窗口实际占用的 T 和内存可更小。

### 因果 CNN 编码与条件后验

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| RGB 逐通道 Normalize | 对像素计算 (x−mean)/std；解码输出做逆变换并限幅 | [0,1] 范围的三通道 RGB，或解码后的归一化像素 | 相同网格上的归一化输入或可显示 RGB | ImageNet 均值 (.485,.456,.406)、标准差 (.229,.224,.225)；独立于 24 通道 latent 的统计量 | 使编码输入符合训练尺度，解码输出恢复正确颜色。 |
| Conv3d 输入投影 | 滑动三维卷积核提取局部特征 | RGB [B,3,T,H,W] | [B,128,T,H,W] | k=3×3×3，3→128，时间按因果规则填充 | 参考时刻的初始特征由本帧及可见历史决定。 |
| GroupNorm → SiLU → Conv3d | 按通道分组归一化，再逐元素激活和卷积；一个残差块执行两次 | [B,Cin,T,H,W] | [B,Cout,T,H,W] | GroupNorm 逐帧进行，32 组、eps=1e−6；两次 k3；同宽 identity，变宽用 k1 投影加回 | 在保持网格时提取时空局部特征。 |
| Downsample3D / pad | 按级用带步幅的卷积减小网格；空间 stride=2 时右侧、底部补齐 | 各级残差输出 | 末级为 1024 通道，空间 H/16×W/16 | 六级通道 128/256/256/512/512/1024；每级 2 块；时间 stride 1/2/2/1/1/1，空间 2/2/2/2/1/1 | 压缩每窗的时间与空间，窗口拼接另行决定整段的潜时间长度。 |
| 分布投影与重参数化 | 归一化、SiLU、k3 输出分布参数，quant_conv 后等分并采样 | 末级特征 → 48 通道矩 | μ、logvar 各 24 通道；z 与 μ 同形 | 1×1×1 Conv 48→48；logvar 截到 [−30,20]；z=μ+exp(logvar/2)×ε；关键帧路径局部 seed=42 | 产生一份可复用的空间参考。 |
| 标准化与 patchify | 先 (z−mean)/std，再重排每个 1×2×2 邻域 | [1,24,T,h,w] | [T×h/2×w/2,96] | 24 项均值与标准差；重排无权重，h、w 为偶数 | 将 VAE 特征交到 DiT 的视觉输入行。 |

### 非因果 ViT 解码与像素重组

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| unpatchify、反标准化与 post_quant_conv | 逆转行打包并计算 z×std+mean，以逐点卷积混合通道 | 目标行 [Nv,96] | [B,24,T,h,w] | patch 1×2×2，反标准化逐通道；Conv3d k1，24→24 | 恢复解码器训练时的 latent 数值范围。 |
| 展平、Linear、concat | 将网格转为 token，投影后在尾部拼寄存器与零 token | 每窗 [B,24,t,h,w]，N=t×h×w | [B,N+5,2048] | Linear 24→2048，4 个可学习 register、1 个零后缀 | 给窗内全注意力提供像素位置和辅助位置。 |
| QKV、逐头 RMSNorm、RoPE 与 SDPA | 计算双向注意力并回投 | [B,N+5,2048] 和三轴坐标 | 同形注意力分支 | 36 层，32 头×64；Q/K 旋转前 48 维，V 直通；每个窗口独立 | 在窗内综合时间及空间上下文，补足 CNN 压缩掉的像素信息。 |
| RMSNorm、门控 FFN 与缩放残差 | Linear→切分→SiLU(gate)×up→Linear；按通道缩放分支并加回 | 每个解码块的 [B,N+5,2048] | 同形 | 2 个 pre-norm；默认 FFN 中间宽 4×2048；scale1、scale2 按通道作用于注意力和 FFN | 逐位置混合通道并保留主残差流。 |
| LayerNorm、像素投影与 unpack | 最终归一化，投影到像素小块，截取前 N 个位置并重排 | [B,N+5,2048] | 每位置 3072 值 → [B,3,4t,16h,16w] | Linear 2048→3072；3072=3×4×16×16 | 把 decoder token 变回组成 RGB 帧的局部像素。 |
| 窗口拼合、tile 融合与裁切 | 按窗口处理冗余帧，融合空间重叠区，去除边缘补齐 | 每窗、每 tile 的像素块 | 目标画布及帧数；示例 [1,3,124,768,1344] | clip_length=17、token_drop=3、tile_size=256、最小重叠 64；无学习参数 | 还原请求的时长与分辨率，避免直接拼接造成接缝。 |

[像素处理器](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae/processor.py) · [CNN 实现](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae/vae_cnn.py) · [发布配置][visual-source] · [后验与编解码组装][visual-kl] · [ViT 解码][visual-vit]

[返回 H3 模型索引](README.md)

[decode-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/decoding.py
[keyframe]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/keyframe_encoding.py
[time]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/time_request.py
[tokens]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_tokens.py
[v-config]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/video_vae/config.json
[visual-kl]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae/klvae.py
[visual-source]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/video_vae/source/config.json
[visual-vit]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae/vae_vit.py
