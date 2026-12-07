# H3-Omni-Transformer：视频和声音共用的去噪主干

H3 以单个稠密 Transformer 同时预测目标视频和目标音频的速度。约 33B 参数中，官方估计约 13B 属于 AdaLN 相关分支。FL2VA 与 Ref2VA 的公开主干维度相同，职责、训练权重和输入序列构造各自对应其任务。[官方架构][release] · [FL2VA 配置][dit-config] · [Ref2VA 配置][ref-dit-config]

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![单个 DiT 主块、联合注意力与双输出头](architecture/06-omni-block.svg)](architecture/06-omni-block.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| 单个 DiT 主块、联合注意力与双输出头 | [SVG](architecture/06-omni-block.svg) | [Excalidraw](architecture/06-omni-block.excalidraw) |
| 文本精炼、时间嵌入与 AdaLN | [SVG](architecture/05-conditioning.svg) | [Excalidraw](architecture/05-conditioning.excalidraw) |
| 联合序列、坐标与更新掩码 | [SVG](architecture/04-packing.svg) | [Excalidraw](architecture/04-packing.excalidraw) |
| 音视频的双时间表与采样循环 | [SVG](architecture/07-flow-sampling.svg) | [Excalidraw](architecture/07-flow-sampling.excalidraw) |

## 架构图

![H3-Omni-Transformer：视频和声音共用的去噪主干的架构图](figures/omni-transformer.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    V["视觉行：96 维"] --> VP["视觉输入投影"]
    A["声音行：32 维"] --> AP["音频输入投影"]
    T["Qwen 语义：5120 维"] --> TR["condition_proj 与 2 个 token refiner 块"]
    VP --> H["按位置写入统一的 5376 维残差流"]
    AP --> H
    TR --> H
    TS["各模态和条件的时间"] --> AD["时间嵌入与逐块 AdaLN"]
    H --> B["主块 ×50：调制 → 联合注意力 → 门控残差 → 调制 → FFN → 门控残差"]
    AD --> B
    POS["时高宽坐标与三维 RoPE"] --> B
    B --> O["最后的调制与输出投影"]
    O --> OV["视觉速度 → 更新目标视频行"]
    O --> OA["声音速度 → 更新目标音频行"]
```

</details>

## 一个块内实际发生的事

1. **准备输入。** 视频、声音、语义分别投影至 5376 维，按索引放进同一个工作张量。文本 refiner 是两个 pre-norm 自注意力／MLP 残差块，不带该主干的 AdaLN 或 RoPE，可在请求内精炼一次。
2. **求时间调制。** 配置的正弦时间输入宽度为 256、时间 MLP 隐层 5376、输出 2688。每个主块按三种模态生成各 6 组长度 5376 的向量，即 `3×6×5376=96768` 个调制分量；注意力和 MLP 各取一组 shift、scale、gate。相同步数下的重复时间值可去重或用 AdaLN 缓存。
3. **联合注意力。** 对调制后的隐藏态投影 Q/K/V，Q/K 做归一化及三维 RoPE。每个头 128 维，其中 96 维参与旋转。56 个头得到内部注意力宽度 7168，输出投影回残差宽度 5376。时空坐标和序列边界使视频网格、声道位置和文本处于同一计算图。
4. **FFN 与预测头。** 注意力输出经门控加回残差，再进入另一组调制、门控前馈层（中间宽度 14336）及残差。50 个主块之后使用最终调制和模态输出投影。采样器保留目标位置的速度，固定参考在下一步仍会作为输入。

[块、refiner、时间与输出头实现][dit] · [打包与位置][pack] · [步内调制索引][loop]

## 两个时间表怎样控制一次联合前向

标准 Base 的正条件经过 CFG 蒸馏。默认 N=50，对应 N+1 个含终点 0 的 sigma。对线性基础刻度 u 用 `σ=s·u/(1+(s−1)u)` 变换，视频 s=12、声音 s=3，模型时间是 `t=1−σ`。当 u=0.5 时，视频 σ=12/13，声音 σ=3/4，两种值同时供同一步内不同的行使用。固定参考有自己的条件时间。主干从联合上下文预测两种速度，步长则由各模态自己的相邻 sigma 决定。[调度实现][schedule] · [分区默认值][flindex]

设 x 为某种模态的一组目标行，v 为其预测速度，当前与下一 sigma 为 σ、σ′。源码先算 `x0=x+σv`，再算 `x′=(σ′/σ)x+(1−σ′/σ)x0`。末步下一 sigma 为 0，得到该步的干净估计。上游保存 FP32 目标状态；索引边界保证更新只写回目标后缀。复现单步误差时应比对投影前的行、模态标签、时间值及速度，再比对更新后的状态。步数、缓存模式、坐标或速度符号任一项变更，都可能使后续轨迹分叉。[目标行更新][loop] · [阶段组装][denoise-stage]


<a id="operators"></a>

## 推理算子与张量


沿图 05 → 06 → 07 阅读。记 D=5376，S 为打包并补齐后的序列长度，L 为有效语义行数，M 为本步实际使用的不同时间值数。权重形状按 PyTorch 全量逻辑布局 [输出宽, 输入宽] 列出，最后一维在 TP 部署时可以分片。

### 输入、静态条件与时间调制

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| condition_proj / Linear | 仿射映射 xWᵀ+b | Qwen 特征 [L,5120] | [L,D] | W[D,5120]、b[D] | 把语义行映射到主干残差流的宽度。 |
| Token refiner ×2 | 每块执行 pre-RMSNorm → 自注意力 → 残差，再执行 pre-RMSNorm → SwiGLU → 残差 | [L,D] 与文本段边界 | 经末端 RMSNorm 得 [L,D] | 2 套块权重；Q/K/V 和 FFN 尺寸同下表；本支路不用 AdaLN、RoPE | 去噪前精炼语义，后续步可复用结果。 |
| video_patch_proj / audio_patch_proj | 分别做线性投影 | 视觉 [Nv,96]；声音 [Na,32] | 两份 [Nv,D]、[Na,D] | Wv[D,96]、Wa[D,32]，各有偏置；媒体输入投影为 FP32 权重 | 让图像 patch 和单声道音频行进入同一注意力空间。 |
| 索引写入 / scatter | 按模态位置把投影结果放回联合序列 | 三种嵌入、各自的目标行号 | [S,D] 与有效段信息 | 由请求生成的 text / image / audio 位置与 cu_seqlens；无学习参数 | 保留参考、目标及文本的物理位置，注意力按有效序列边界运行。 |
| 时间去重与正弦嵌入 | 按唯一时间求外积，再拼 cos、sin | 各行时间及 M 个唯一 t | [M,256] 与行到时间的索引 | 128 个频率，底数 10000；t=1−σ；三角函数用 FP32 | 相同时间的行只需算一次嵌入。 |
| Time MLP | Linear → SiLU → Linear，再做 SiLU 供 AdaLN 使用 | [M,256] | [M,2688] | 两层宽 256→5376→2688，带偏置；时间 MLP 为 FP32 | 将连续时间转为可控制各块的向量。 |
| AdaLN Linear / view / chunk / gather | 为每种时间和模态生成并取回调制向量 | [M,2688]、逐行时间索引与模态标签 | 每行逻辑上取 6 个 D 维向量 | 各主块有 W[96768,2688] 和偏置；96768=3×6×D；末层另投影为 2D=10752 | 分别控制注意力和 MLP 的 shift、scale、gate；末层只调尺度与偏移。 |

### 一个主块内的计算与最终读出

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| 调制表的逐行索引 | 通过整数索引选出当前时间、当前模态对应的参数行 | 每行的 time_index 和 token_tag，各长 S | 行索引 [S]，用于索引 [3M,D] 的某一组调制向量 | i=3×time_index+max(tag,0)；视觉 0、文本 1、声音 2、padding −1；索引本身无权重 | 同一步内让音频和画面使用各自的条件，避免为同一时间重复存整张调制表。 |
| RMSNorm 与逐行仿射 | 先除以最后一轴的均方根，再乘增益；按行执行 n×(1+scale)+shift | x[S,D]、调制表和行索引 | [S,D] | eps=1e−5，归一化轴 D；shift/scale 来自本步 AdaLN | 控制同一层在不同模态、不同噪声水平上的输入分布。 |
| 融合 QKV 投影 | 一次 Linear 后切为 Q、K、V，拆出头轴 | [S,D] | 三份 [S,56,128] | 无偏置，W[21504,5376]；单路宽 7168 | 每个位置产生查询、键和值；TP 分别切分各路的头。 |
| 逐头 Q/K RMSNorm | 沿 head_dim 分别归一化 Q 和 K | Q、K 各 [S,56,128] | 同形 Q、K | eps=1e−5，Q、K 各有 128 维增益；V 直通 | 控制注意力打分前每个头的幅度。 |
| 三轴 RoPE | 按坐标生成 cos/sin 并对 Q/K 的成对通道作旋转 | 位置 [S,3]，Q/K 各 [S,56,128] | 同形 Q、K | 时间、高、宽各 16 个频率，合计旋转 96 维；余下 32 维直通 | 让注意力分辨素材时刻与空间位置。 |
| 稠密 SDPA | 按段计算 softmax(QKᵀ/√128)V，再拼头 | 三份 [S,56,128] 与有效分段 | [S,7168] | 56 头、缩放 1/√128；算子本身无学习参数 | 同一有效段的文本、图像和声音可互相读取；融合实现可省去显式注意力矩阵。 |
| 注意力输出投影与残差 | 头拼接后投影，执行 x + gate_attn × branch | [S,7168]、x[S,D]、逐行门控 | [S,D] | 输出权重 [5376,7168]；gate 宽 D | 把跨位置汇总的结果写回主干。 |
| SwiGLU 前馈 | fc1 后沿末轴等分，SiLU(gate) × up，再经 fc2 | 第二次归一化、调制后的 [S,D] | 中间 [S,14336]，输出 [S,D] | W1[28672,5376]、W2[5376,14336]，均无偏置 | 逐行做非线性通道混合；注意力负责跨行交互。 |
| 第二条门控残差 | h + gate_mlp × FFN(h_mod) | 注意力残差、FFN 输出与门控 | [S,D] | 逐元素乘加；gate 取自此块 AdaLN | 送入下一个主块；同拓扑共 50 块，各块权重独立。 |
| 最终归一化与两路线性读出 | 归一化、shift/scale、转 FP32，各头投影后选媒体行和目标后缀 | 第 50 块输出 [S,D] | 目标视频速度 [Nv_target,96]、目标声音速度 [Na_target,32] | Wv[96,D]、Wa[32,D]，各带偏置；末层无残差 gate | 把同一 hidden 解读成两种 flow 速度，交给各自的 sigma 更新。 |

[视频主干实现][dit] · [发布维度][dit-config] · [双模态去噪循环][loop]

[返回 H3 模型索引](README.md)

[denoise-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/denoising.py
[dit]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py
[dit-config]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/transformer/config.json
[flindex]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/model_index.json
[loop]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py
[pack]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py
[ref-dit-config]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/Ref2VA/transformer/config.json
[release]: https://www.minimax.io/news/minimax-h3-open-source
[schedule]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/timestep_preparation.py
