# H3-Encoder：Qwen3-VL-32B 的条件特征提取路径

H3 使用 Qwen3-VL 提取逐位置语义。对于纯文本，输入是 prompt 的 token ID；对于关键帧和参考视频，图像特征与分词后的文本一起进入语言栈。视频版 H3 从第 50 层取一整段隐藏状态，交给 DiT 的 condition projection 和 token refiner。[发布说明][release] · [原始 Qwen 配置][qwen-config] · [上游 H3 适配][encoder]

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![Qwen3-VL 视觉塔与语言块](architecture/03-qwen-encoder.svg)](architecture/03-qwen-encoder.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| Qwen3-VL 视觉塔与语言块 | [SVG](architecture/03-qwen-encoder.svg) | [Excalidraw](architecture/03-qwen-encoder.excalidraw) |
| 文本精炼、时间嵌入与 AdaLN | [SVG](architecture/05-conditioning.svg) | [Excalidraw](architecture/05-conditioning.excalidraw) |

## 架构图

![H3-Encoder：Qwen3-VL-32B 的条件特征提取路径的架构图](figures/h3-encoder.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    T["prompt、素材编号、视频时间标签"] --> ID["H3 tokenizer → token IDs 和视觉占位"]
    K["关键帧、参考图、参考视频抽帧"] --> VP["Qwen processor → 像素块和 THW 网格"]
    VP --> V["视觉塔：27 层，宽 1152"]
    V --> VM["空间合并与 DeepStack 视觉特征"]
    ID --> LM["语言栈：带多模态位置的前 50 层"]
    VM --> LM
    LM --> H["中间残差特征：L × 5120，BF16"]
    H --> R["DiT 内的投影和两层 token refiner"]
```

</details>

## 权重与模型尺寸

| 位置 | 发布配置 | H3 如何使用 |
|---|---|---|
| 视觉塔 | 27 层、16 heads、宽 1152、MLP 4304。时间 patch=2，空间 patch=16，空间 merge=2 | 视觉输出宽 5120。DeepStack 索引为 8、16、24，向语言模型提供多层视觉信息 |
| 语言塔 | 配置 64 层、宽 5120、64 个查询头、8 个 KV 头、head dim 128、MLP 25600 | 上游 H3 载入有效前缀 50 层；返回未经过最终语言模型归一化的中间 residual |
| 词表与位置 | 配置词表 151936，图片和视频各有占位 ID，使用 Qwen 多模态 RoPE | 使用随 H3 发布的 tokenizer 保留专用 token；纯文本路径直接分词，对视觉路径则需要匹配占位数与网格 |
| 返回值 | `hidden_states[L,5120]`、长度 L、位置标签 | 每个位置保留，DiT 可以跨位置读取，提示词无需先解码成新文本 |

[Qwen 检查点配置][qwen-config] · [截断配置][enc-config] · [最终 norm 处理与 encode_ids][encoder]

## 三种输入呈现

1. **纯文本。** `minimax_h3_text_only_ids` 直接对 prompt 分词。一次 encoder 前向产生正条件。此处的序列长度 L 由实际 token 数决定。[文本构造][presentation]
2. **关键帧或参考图。** 先准备图片，再按每张图片处理后的 `grid_thw` 与 merge 因子计算占位数。把素材标签和视觉区插入输入序列，Qwen 的视觉编码填充对应位置。关键帧的另一条 VAE 路径独立产生 DiT 视觉行。[编码 stage][text-stage] · [视觉条件 stage][visual-stage]
3. **带声音的视频或独立音频。** 视频语义路径从 24 fps 的变换结果每 12 帧抽一帧，Qwen 时间 patch 为 2，按组产生时间标签。音频素材在语义序列中仅以标签／文字被引用；实际波形由[音频 VAE](audio-vae.md)编码。[视频采样实现][ref-encode] · [提示构造][presentation]

例如 Qwen 实际序列有 128 个位置，则交出 `[128,5120]`，DiT 再投影成 `[128,5376]`。带图时 L 包含视觉呈现的位置；估算显存还要另外加 VAE 的视觉条件行。定位提示词相同但结果有差异时，应记录 token IDs、视觉网格、时间标签、所取层，以及原图经过的缩放。[DiT 条件投影][dit] · [请求内静态条件][text-stage]


<a id="operators"></a>

## 推理算子与张量


本表的 P 是视觉塔合并前的 patch 数，L 是含视觉占位的有效语言序列长度。Qwen 的视觉 patch、DiT 的 latent patch 和 VAE 的输出像素 patch 在三个位置使用不同的尺度。

### 从素材到语义特征

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| 分词、视觉占位与 Embedding | 按词表查表，以 grid_thw 决定视觉占位数 | 提示、素材标签及图像网格 | token IDs [L] 与语言嵌入 [L,5120] | 词表 151936、向量宽 5120；图片和视频占位 ID 分别 151655、151656 | 保留素材编号和文本顺序；声音在此以标签呈现。 |
| 视觉 PatchEmbed | 用步幅等于核大小的 Conv3d 嵌入 RGB 小块 | 每块 [3,2,16,16] | [P,1152] | 时间 patch=2、空间 16×16、输出 1152 | 将像素转为视觉塔可处理的序列。 |
| 空间位置插值与相加 | 从基础位置表双线性插值得到当前网格的位置嵌入，按时间网格重复 | 视觉位置表、各图 grid_thw 和 patch 嵌入 | [P,1152] 的带位置信息特征 | 基础表 2304=48×48 个位置；按每张图片的实际高宽生成索引和权重 | 让不同分辨率与画幅的 patch 保有二维位置。 |
| 视觉自注意力与 MLP | 塔内进行头间并行的注意力和逐位置非线性投影 | 视觉 token [P,1152]、空间位置及分段 | [P,1152] | 27 层、16 头，每头 72；MLP 1152→4304→1152，GELU(tanh 近似) | 编码主体、布局和动作的视觉上下文。 |
| Patch merger / DeepStack | 重排相邻 2×2 位置、映射到语言宽度，取指定视觉层的补充特征 | [P,1152] 与中间层视觉特征 | 每张网格产生 P/4 个 5120 维视觉位置 | 组内拼接宽 4×1152=4608；中间视觉层索引 8、16、24 | 主特征填入视觉占位，多层信息注入语言栈。 |
| RMSNorm、GQA 与 mRoPE | 归一化后投影、旋转 Q/K，执行因果注意力，再经输出投影和残差 | [L,5120]、多模态位置 | Q [L,64,128]，K/V [L,8,128]；最终 [L,5120] | 每 8 个 Q 头共用 1 组 KV；eps=1e−6；theta=5000000，mrope_section=[24,20,20] | 令描述中的词联系前文和有序素材，减少 KV 头数。 |
| 门控 MLP / 残差加法 | SiLU(gate) × up，down 投影后加回输入 | [L,5120] | [L,5120] | gate 和 up 各投影到 25600，再回投 5120 | 为每个文本或视觉位置提取非线性语义。 |
| 中间状态读取 | 截取有效语言层的残差流，保留全部有效位置 | 末个有效块输出 | [L,5120] 正条件 | 发布配置 64 层，H3 使用前 50 层、跳过最终语言 norm 和词表解码 | 交给 DiT condition_proj，继续保留 token 级条件。 |

[同架构的视觉位置插值实现](../../../python/sglang/srt/models/qwen3_vl.py) · [Qwen 发布配置][qwen-config] · [H3 编码入口][encoder] · [素材呈现][presentation]

[返回 H3 模型索引](README.md)

[dit]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py
[enc-config]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/configs/models/encoders/minimax_h3_qwen3vl.py
[encoder]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/encoders/minimax_h3_qwen3vl.py
[presentation]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/presentation.py
[qwen-config]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/text_encoder/config.json
[ref-encode]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/reference_encoding.py
[release]: https://www.minimax.io/news/minimax-h3-open-source
[text-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/text_encoding.py
[visual-stage]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/visual_encoding.py
