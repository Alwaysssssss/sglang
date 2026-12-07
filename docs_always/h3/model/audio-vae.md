# H3-AudioVAE：32 kHz 立体声与 40 Hz 连续 latent

同一组单声道网络分别处理左右声道，立体声关系在后续联合 DiT 中建模。音频 VAE 的编码器服务于有声参考，解码器把生成的声音 latent 变成时域波形。纯文本生成可以跳过参考编码，输出仍需解码。[模型卡][release] · [权重配置][a-config] · [DAC 与 BigVGAN 组装][audio-code]

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![AudioVAE 的 DAC、连续瓶颈与 BigVGAN](architecture/10-audio-codec.svg)](architecture/10-audio-codec.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| AudioVAE 的 DAC、连续瓶颈与 BigVGAN | [SVG](architecture/10-audio-codec.svg) | [Excalidraw](architecture/10-audio-codec.excalidraw) |
| 联合序列、坐标与更新掩码 | [SVG](architecture/04-packing.svg) | [Excalidraw](architecture/04-packing.excalidraw) |

## 架构图

![H3-AudioVAE：32 kHz 立体声与 40 Hz 连续 latent的架构图](figures/audio-vae.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    A["独立音频或参考视频的原声"] --> W["32 kHz 双声道 → 左右分别作为单声道样本"]
    W --> E["DAC 编码器：Conv1D 与五个降采样级"]
    E --> AT["因果注意力投影 → mean_proj"]
    AT --> Z["每声道 32 维、40 Hz → 归一化并按声道打包"]
    Z --> D["DiT：参考行固定，目标音频行随步更新"]
    D --> U["取目标后缀 → 解包为 2 × 32 × Ta"]
    U --> B["反标准化 → dec_in_proj → BigVGAN 七级上采样"]
    B --> O["两路波形 → 一个双声道样本"]
```

</details>

## 编码器、瓶颈与解码器

| 路径 | 该发布权重的具体实现 |
|---|---|
| 波形输入 | 独立音频规整为立体声，视频原声路径可先提取 44.1 kHz 双声道 PCM，再重采样为 32 kHz。预处理按 800 样本 hop 在右侧补齐 |
| DAC 编码器 | 以宽 64 的一维卷积起步，残差单元和步幅 `[2,4,4,5,5]` 将时间长度缩短 800 倍，编码特征宽 2048 |
| 连续瓶颈 | 发布元数据 `attn_proj=true`。因果注意力投影含旁路投影和门控 MLP。参考推理取 `mean_proj` 的后验均值，每声道 32 个值；用音频专用 mean/std 处理 |
| 解码器 | `dec_in_proj` 从 32 映射回 2048；BigVGAN 初始通道 1024，依次上采样 `[5,5,2,2,2,2,2]`，乘积同为 800。各级用多尺度残差卷积重构波形 |

`latent_dim=2048` 描述编解码网络内部特征宽度，`vae_latent_channels=32` 才是 DiT 的音频行宽。类构造器可以支持多种采样率；该模型具体数值来自发布的元数据与 32 kHz 分支。[发布元数据][audio-meta] · [网络实现][audio-code] · [参考音频编码][ref-encode]

## 排列顺序与音画时长

设每声道的有效 latent 长度为 Ta。参考条件进入 DiT 时将 `[2,Ta,32]` 按左声道全部时间、右声道全部时间展平。目标采样完成后将 `[2Ta,32]` 恢复为 `[2,32,Ta]`。解码器把声道放在 batch 维，返回 `[2,1,L]`；输出适配器再转为 `[1,2,L]`。记录中间值时要标清“生成批次”和“声道”分别在哪一维。[打包与解包][tokens] · [音频解码][decode-stage]

例如 124 帧画面以 24 fps 播放，`Ta=round(124/24×40)=207`。DiT 更新 414 行，音频解码按 hop 形成约 165600 个采样/声道，画面时长对应约 165333 个采样。标准 Base 默认保留完整波形，封装校验另行比较两轨时长。若听到的是错误参考，先核对素材来源和行顺序；若中间 latent 相同而波形不同，再核对反标准化、解码精度和声道转置。[时间公式][time] · [流水线配置][pipe-config] · [输出校验][adapter]


<a id="operators"></a>

## 推理算子与张量


Lw 是右侧补齐后的每声道样本数，A=Lw/800。左右声道使用相同权重，以下张量首轴 2 代表两个单声道样本。

### 波形编码与连续表示

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| 重采样、pad 与声道重排 | 将音源规整到模型采样率并补齐 hop 边界 | 原始波形、原采样率 | [2,1,Lw] | 目标 32000 Hz、hop=800、右侧填充；无学习参数 | 一次前向可分别编码左右声道，末端不足一 hop 的音频仍可处理。 |
| WNConv1d 与 DAC 降采样 | 带权重归一化的卷积逐级缩短时轴并加宽通道 | [2,1,Lw] | [2,2048,A] | 入口 k7，1→64；五级 stride=2/4/4/5/5，每级 k=2×stride，C=128/256/512/1024/2048；末端 k3 | 把每秒 32000 个采样压为 40 个时间位置。 |
| Snake 与膨胀残差卷积 | 周期激活 x+sin²(αx)/(α+ε)，接 k7 膨胀卷积、再次 Snake、k1 卷积与残差加法 | 每个降采样级的输入 [2,C,l] | 同形残差输出 | α 按通道学习；每级串接 dilation=1、3、9 的三个单元 | 在抽稀前覆盖不同长度的局部声音模式。 |
| 因果 QKV 注意力 | LN 后投影 QKV；屏蔽未来时间并对 V 加权 | [2,A,2048] | 多头输出 [2,A,8,256] | 8 头×256；Q、V 有可学习偏置，K 偏置为 0 | 用已出现的声音上下文形成连续参考。 |
| mean / adaptive_avg_pool1d / Linear | 先跨头平均，再沿特征轴池化到 32，投影后加上另一条 LN→Linear 的旁路 | 多头输出与原始 2048 维输入 | h[2,A,32] | 均值与池化无权重；主路 Linear 32→32，旁路 2048→32 | 把上下文特征和原位特征压入同一低维空间，保留时间长度。 |
| GeGLU / mean_proj | 归一化后两路线性变换，GELU(w₀x)×w₁x，经 w₂ 投影、残差加回，再用 1D 逐点卷积读均值 | h[2,A,32] | [2,32,A] | 中间宽 64；GELU 用 tanh 近似；mean_proj k1、32→32 | 参考推理取后验均值，逐通道标准化后按先左后右打包。 |

### BigVGAN 重建

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| 反打包与逐点投影 | reshape/permute 还原声道再撤销标准化，投影到声码器入口 | [2A,32] | [2,2048,A] | 32 组音频 mean/std；dec_in_proj k1，32→2048 | 把生成的连续声音行还原为声码器特征。 |
| Conv1d 与 ConvTranspose1d | 预卷积变宽，七级转置卷积逐级延长时间 | [2,2048,A] | 末级 [2,8,800A] | conv_pre k7→1024；stride=5/5/2/2/2/2/2；核 9/9/4/4/4/4/4，通道逐级减半 | 恢复到 32 kHz 的采样网格。 |
| Activation1d / SnakeBeta | 在带抗混叠重采样的激活单元内计算 x+sin²(αx)/(β+ε) | 每个残差分支中的 [2,C,l] | 相同通道和目标时长 | α、β 各 C 项，发布配置以 log 参数取 exp；同一级 AMP 残差单元为每对卷积配两次激活 | 控制周期非线性引入的混叠，区别于负责整体升采样倍率的转置卷积。 |
| SnakeBeta 与多尺度残差融合 | 每级并行跑三组带周期激活的残差卷积，然后求平均 | 各级上采样后的 [2,C,l] | 同形 | 卷积核 3、7、11；分支 dilation=1、3、5；SnakeBeta 的频率与幅度参数按通道学习 | 同一时间位置同时聚合不同跨度的波形信息。 |
| conv_post、clamp 与 permute | 末端激活后投影为单声道，限幅再将声道放回正确轴 | [2,8,800A] | [2,1,800A] → [1,2,800A] | k7，8→1，末层无偏置；范围 [−1,1]；A=207 时每声道 165600 个采样 | 交付可封装的立体声波形。 |

[32 kHz 权重元数据][audio-meta] · [DAC 与注意力瓶颈][audio-code] · [BigVGAN 实现](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_audio_vae/bigvgan.py)

[返回 H3 模型索引](README.md)

[a-config]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/audio_vae/config.json
[adapter]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/video_adapter.py
[audio-code]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_audio_vae/audio_vae.py
[audio-meta]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/audio_vae/metadata.json
[decode-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/decoding.py
[pipe-config]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/configs/pipeline_configs/minimax_h3.py
[ref-encode]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/reference_encoding.py
[release]: https://www.minimax.io/news/minimax-h3-open-source
[time]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/time_request.py
[tokens]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_tokens.py
