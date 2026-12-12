# Wan2.1 14B 视频超分推理架构

从总览的两路输入开始读。固定提示词经 UMT5 形成可跨请求复用的文本条件。低清视频一份送 VAE 编码，另一份取窗口首帧送 CLIP。DiT 每窗结合这三路信息和历史前缀预测速度，Euler 更新得到 HQ latent，VAE 解码器只接收真实新增的部分。[窗口调度](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py)

| 架构图 | 可编辑源图 | 图中可追踪的路径 |
| --- | --- | --- |
| [推理总览](preview/00_pipeline.svg) | [Excalidraw](00_pipeline.excalidraw) | 五个模型的依赖、三步 Euler、跨窗历史和 RGB 帧输出 |
| [UMT5-XXL](preview/01_umt5.svg) | [Excalidraw](01_umt5.excalidraw) | 分词、24 层编码、相对位置偏置、门控前馈、有效位补零和文本投影 |
| [CLIP ViT-H/14](preview/02_clip.svg) | [Excalidraw](02_clip.excalidraw) | 窗口取帧、patch 与 CLS、32 层视觉编码、倒数第二层取值和图像投影 |
| [VAE Encode](preview/03_vae_encode.svg) | [Excalidraw](03_vae_encode.excalidraw) | 帧组、四级下采样、mid attention、高斯后验众数和 latent 标准化 |
| [VAE Decode](preview/04_vae_decode.svg) | [Excalidraw](04_vae_decode.excalidraw) | 逆标准化、单 latent 解码、四级上采样、首帧时间规则和空间 tile 融合 |
| [DiT](preview/05_dit.svg) | [Excalidraw](05_dit.excalidraw) | 36 通道输入、三轴 RoPE、逐帧调制、40 层稀疏自注意力、图文交叉注意力和速度输出头 |

沿实线箭头可以从输入读到输出。黑色框里是算子，框间的张量按 `名称 [shape] dtype` 标注。遇到分叉时，同一个张量分别送给各条支路；沿支路读到汇合处，可以看到执行相加、相乘或拼接的算子。绿色虚线从主干算子指向它的内部展开图，红色虚线框圈出按标注次数重复的层。DiT 展开图中的蓝色实线连接同一层的自注意力、交叉注意力和前馈输出。[T5 与 CLIP 参考图](../../../../alg-arch/T5&CLIP.excalidraw) · [VAE 参考图](../../../../alg-arch/Wan21-vae.excalidraw) · [DiT 参考图](../../../../alg-arch/Wan21_t2v1-3B-always.excalidraw)

例如，在 UMT5 图中，从 `a_norm` 会分出 Q、K、V 三条投影。Q 和 K 先在 `QKᵀ` 汇合，V 在 softmax 之后才进入乘法；最外侧的残差线把 `h_i` 直接送到加号。注意力分数和概率按逻辑形状标注，融合内核可分块计算。[查看 UMT5 数据流](preview/01_umt5.svg)

## 跟一帧检查形状

以生成画布 **1440×2560** 为例，首个 RGB 帧组为 FP32 `[1,3,1,1440,2560]`，后续每组 4 帧。两种组都编码为一个 BF16 `z_lq [1,16,1,180,320]`。每窗将当前状态（16 通道）、前缀 mask（4 通道）和 LQ/HQ 条件（16 通道）沿通道轴拼接，DiT 接收 `hidden_states [1,36,9,180,320]`。经过 `1×2×2` patch 卷积，序列有 `9×90×160=129600` 个视频 token，每个宽 5120。[编码与分组](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py) · [DiT 主干](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py)

每个视频 token 在交叉注意力中分别查询 257 个 CLIP 位置和 512 个文本位置。DiT 返回 BF16 `velocity [1,16,9,180,320]`，Euler 以 FP32 更新状态。完整首窗的 9 个新增 latent 解出 33 帧；完整续窗扣除 2 个历史位置，7 个新增 latent 解出 28 帧。末窗按真实帧数截取，空间补边也在写出前裁掉。[条件与采样公式](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py) · [请求实例](../../../../../output_results/vsr_wan21_14b/handoff-20261130-VrmBjd/before/full.json)

图示采用仓库中 14B student 的标准 BF16 三步推理配方，VAE、DiT 和 UMT5 的层间激活使用 BF16，CLIP 视觉主干使用 FP32。具体算子内的升精度与回转在详图中标出。[组件装载](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py) · [VAE 网络](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/autoencoder_kl_wan.py) · [DiT 稀疏注意力](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sparse_attn.py)

## 从一次注意力打分看懂位置编码

完整专题包含分桶公式、旋转推导、逐层张量形状、缓存容量和跨窗算例。[位置编码的算法与推理详解](position_encoding.md)

### 从两个 token 开始

固定一个 query，假设它遇到两个内容完全相同的有效 key。用最简单的一头注意力做实验，令 `q=k₁=k₂=(1,0)`。两个点积都是 1，softmax 后权重各为 1/2。为便于手算，这里省略共同的缩放因子。即使张量里两行的下标不同，矩阵乘法也只接收行内的数值。若把一次无掩码、无位置信号的自注意力输入整体重排，各行输出只会随之重排。这说明了为什么展平 patch 或按顺序存 token 还需要下一步。

| 如何把位置送进计算 | 对同一个例子做什么 | 推理时读的参数或计算的量 |
| --- | --- | --- |
| 给输入加位置向量 | 先做 `x[p] + E[p]`，再生成 Q、K、V。即使内容相同，不同位置也可得到不同表示。 | CLIP 按 patch 的绝对序号读取训练好的整行向量。经典正弦绝对编码则可用 `(sin(pω),cos(pω))` 生成同类输入向量。 |
| 给分数加相对偏置 | 先做点积，再按两位置的距离加标量。若两个偏置恰为 0 和 ln 2，softmax 后权重从 1:1 变成 1:2。 | UMT5 按相对距离分桶，每层每头读取自己的标量。例中的偏置仅用于手算。 |
| 按坐标旋转 Q 和 K | 令二者原本都是 (1,0)。两者同角旋转，点积仍为 1；相差一个角度 δ，点积变成 cos δ。 | DiT 用固定频率生成 cos/sin，逐对旋转当前层的 Q/K。一般 Q/K 的点积还依赖内容，距离增加时分数可以升也可以降。 |

前两种方法的区别可以直接在一次前向里看到。CLIP 加完位置后，同一层的 Q、K、V 都从带位置的输入产生；UMT5 保留本层已有的 Q、K、V，把相对距离引入本次读取的权重。各层的输出都会继续携带之前整合的位置和内容信息。[CLIP 输入算子](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/clip/modeling_clip.py#L173-L188) · [UMT5 分桶、查表与打分](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/umt5/modeling_umt5.py#L175-L309)

### 沿一次推理追踪五个模块

| 模块 | 位置坐标 | 实际发生的运算与复用范围 |
| --- | --- | --- |
| UMT5 文本编码 | 一条序列中 query 和 key 的有符号间距 `j−i` | 按补齐后的 512 个位置形成距离与桶号矩阵。24 层使用同一分桶规则，各自从 `[32,64]` 权重表取值，将偏置加到 softmax 前的分数上。PAD 的 key 列另由 mask 屏蔽。固定 prompt 的编码结果可跨窗复用。 |
| CLIP 图像编码 | 窗口起始 LQ 组代表帧中，patch 在 16×16 网格的位置 | 224×224 图像经步幅 14 的卷积得到 256 个 patch，按行展开。CLS 查第 0 行，patch (r,c) 查 `1+16r+c` 行。在进入第一个视觉 block 前，加一次位置表 `[257,1280]`。每窗复用同一张表，输入图像变化时重新算特征。 |
| VAE 编码 | RGB 张量的时间、行、列，以及卷积核相对中心的偏移 | 空间卷积用不同权重读取左邻、中心、右邻等位置；时间因果卷积读取当前及历史特征，分组边界由缓存接续。空间缩小 8 倍，首个 RGB 帧对应一个 latent，后续四帧一组。latent 已含历史上下文。 |
| DiT 视频去噪 | 当前窗口的 latent 时间槽、patch 行、patch 列 | 每层视频自注意力给 Q/K 施加三轴 RoPE。图像和文本交叉注意力各用自身编码后的 K/V；视频 query 分别读取两路条件，两路结果相加。CLIP 序号和文本序号各有自己的含义。 |
| VAE 解码 | 流中新增 latent 的顺序与其空间网格 | 因果卷积、时间展开和空间上采样按网格恢复 RGB。解码器保留自己的历史特征，首个 latent 输出 1 帧，以后每个输出 4 帧。编码器和解码器的中间注意力都把时间并入 batch，各自在一帧的空间位置上做注意力。 |

例如 CLIP 中第 2 行第 4 列（从 0 起）取位置表第 37 行；UMT5 中位置 2 读取位置 4 则取相对距离 +2 对应的桶 18。前者为一个 patch 取 1280 维向量，后者为一对词在一个头上取一个标量。CLIP 与 UMT5 的输出随后分别投影到 5120 维，由视频 query 学习对齐。即使某个视觉 patch 与某个文本 token 序号相同，两者之间也没有预设对应关系。[CLIP 数据流](preview/02_clip.svg) · [UMT5 数据流](preview/01_umt5.svg) · [VAE 因果卷积与帧内注意力](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/autoencoder_kl_wan.py) · [DiT 自注意力与交叉注意力调用](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L685-L710)

### 拆开 DiT 的一次旋转

1. **确定单位。** 以 1440×2560 画布为例，9 个 latent 的空间网格是 180×320。DiT 用核和步幅均为 (1,2,2) 的卷积得到 9×90×160 个 patch。展平后序号为 `s=(f×90+r)×160+c`。例如序号 159 和 160 分别是 (0,0,159) 与 (0,1,0)。两者在内存中相邻，在画面上却相距很远。三轴取表保留了这个区别。
2. **按轴取角度。** 每头 128 维分给时间 44 维、行 42 维、列 42 维。对轴宽 D，通道对 m 的角频率为 `ωₘ=10000^(−2m/D)`，坐标 p 得到角度 `φ=pωₘ`。一个 token 的时间段用 f 取表，行段用 r，列段用 c。不同频率让相同的位移在不同通道对上产生不同相位差。
3. **旋转当前内容。** 将每对相邻通道 (a,b) 变为 `(a cosφ − b sinφ, a sinφ + b cosφ)`。对于一对 query/key，有 `(Rᵢq)ᵀ(Rⱼk) = qᵀRⱼ₋ᵢ k`。若两个 patch 只相差一列，时间、行段的相对角度为零，列段带入这一列的相位差。随后根据旋转后的点积计算权重，对本层 V 求加权和。稀疏注意力决定参与打分的候选位置，RoPE 决定坐标如何进入这些点积。
4. **区分系数和内容。** 模型构造时按公式生成 cos、sin 两张基础表，各为 [1024,128]。前向按网格组合出各为 [1,129600,1,128] 的系数，头轴大小为 1，可广播给 40 个头。同一次前向的 40 层都用这组系数；每层的隐藏状态、投影权重各异，所以每层都要旋转自己的 Q/K。同一网格跨去噪步也可复用系数，代码在启用 RoPE 缓存且使用默认时间坐标时支持这条路径。改变噪声水平后，要重新计算视频 Q/K。[建表与网格取值](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L485-L578) · [前向与缓存条件](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L1051-L1071) · [RoPE 算法图](../model/rope/algorithm.svg)

### 用重叠窗口区分三种“时间”

取全片第 8 个 latent（从 0 起）。它对应原视频 RGB 帧 29…32。在首窗覆盖的全局 latent 0…8 中，它的局部时间坐标是 8。下一窗覆盖 7…15，同一个 latent 成了历史前缀的第二项，局部时间坐标变成 1。前后两个历史 latent 在两窗内的相对距离都为 1。

| 观察量 | 首窗 | 第二窗 | 谁消费这个量 |
| --- | --- | --- | --- |
| 全局 latent 编号 | 8 | 8 | 调度器用它取输入、传递历史、避免重复写出 RGB |
| 局部 RoPE 时间坐标 f | 8 | 1 | 视频自注意力按当前窗口的位置旋转 Q/K |
| 扩散 timestep | 新增位置取本步噪声对应的 timestep | 标准配方中，干净历史前缀取 0 | timestep 经正弦特征与 MLP 生成调制量，控制各层如何去噪 |

因此，在**同一窗**里从第一步 Euler 走到第二步，同一 patch 的 RoPE 角度保持一致，噪声状态和去噪调制发生变化。到了**下一窗**，重叠 latent 带着上窗输出的内容重新进入 DiT，使用新的局部坐标。实际视频时间线由窗口调度、历史前缀和 VAE 因果缓存接续。[帧与窗口索引](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py#L474-L510) · [前缀与逐帧 timestep](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L449-L470)
