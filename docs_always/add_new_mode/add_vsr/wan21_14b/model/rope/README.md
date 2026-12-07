# Wan2.1 14B 视频超分的三轴 RoPE

每个视频 token 都对应当前窗口中的一个 latent 帧、一行 patch、一列 patch。**`freqs` 给出这个位置应转多少，RoPE 把对应的角度施加到每层自注意力刚算出的 Q 和 K 上。** 例如两个 token 只相差一列，它们的时间、行两个通道段使用相同的角度，列通道段产生相位差。注意力打分因此能区分“同一位置”和“旁边一列”。

下文先跟随 SGLang 原生 `wan21_vsr` 路径走完一个窗口，再推导角频率、旋转和相对位置。示例采用当前 14B student 的 40 层、40 头、每头 128 维，以及高 1440、宽 2560 的**生成画布**。其他画幅按自己的 patch 网格取表。[14B DiT 与窗口规格](../dit.md) · [参考架构图](../../../../../alg-arch/Wan21_t2v1-3B-always.excalidraw)

## 一、推理时实际执行了什么

![从模型初始化、窗口三步去噪到每层自注意力的 RoPE 数据流](inference.svg)

[打开可编辑推理图](inference.excalidraw)

### 1. 加载模型时，先为三个轴准备可复用的表

构造 `WanTransformer3DModel` 时，`self.rope = WanRotaryPosEmbed(128, (1,2,2), 1024)`。对每头 D=128，行、列各分配 `2×⌊D/6⌋=42` 个实数通道，时间取余下的 `128−42−42=44` 个。按**时间、行、列**的顺序，分别调用 `get_1d_rotary_pos_embed`。每次都为轴坐标 0 到 1023 生成 cos、sin 系数，每对相邻通道重复存同一个系数。将三轴沿最后一维拼起来，得到两个 `persistent=False` 的 buffer。模型构造时按公式生成它们，随模块移动设备，`state_dict` 不保存这些表。[模型构造](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L718) · [建表与注册](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L407)

| 变量 | 形状 | 一行代表什么 | 何时生成 |
| --- | --- | --- | --- |
| `self.freqs_cos`、`self.freqs_sin` | 各 `[1024,128]` | 第 p 行依次存放时间取 p、行取 p、列取 p 时各自的系数 | 构造 RoPE 模块时 |
| `rotary_emb = (cos,sin)` | 各 `[1,S,1,128]` | 第 i 个 token 取时间 f、行 r、列 c，分别从上表的三段选行，再拼成一行 | 每次 DiT 前向 |
| `Q_rot`、`K_rot` | 各 `[B,S,40,128]` | 一行一头的 64 对特征，都已转到该 token 的相位 | 每个 block 的视频自注意力 |

1024 限定每一轴可查询的位置。三个轴各自取合法行再组合，所以一个窗口可以有远多于 1024 个 token。常规 NVIDIA 路径用 FP64 计算初始角频率和角度，Diffusers 的实数分支把重复后的 cos/sin 返回为 FP32。已有模型加载路径的算子记录对应 FP32 表与 BF16 Q/K。[建表参数](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L421) · [Diffusers v0.36.0 的 get_1d_rotary_pos_embed](https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/models/embeddings.py#L1120-L1184) · [精度与实测记录](../../rope_optimization_20261130.md)

### 2. 准备窗口，确定这次需要哪些位置

服务按目标生成画布准备像素，经 VAE 编码到高、宽各缩小 8 倍的 latent 网格。首窗读 9 个 latent 帧，续窗保留前窗末尾 2 个 SR latent 作为历史，再向前推进 7 个位置。末窗所缺的输入可以通过镜像取帧补齐，所以仍按完整窗口建立位置表。每步沿通道拼接当前状态 `x`（16）、前缀掩码（4）、条件 `y`（16）。同一个位置上的噪声、历史标志和 LQ 条件共同形成一个 patch 的输入。[窗口规划](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py#L456) · [镜像取帧](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L189) · [条件和 DiT 调用](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L228)

| 从输入到 token | 一次 2K 前向的形状 | 坐标单位 |
| --- | --- | --- |
| `hidden_states=cat(x,mask,y)` | `[1,36,9,180,320]` | latent 帧、latent 行、latent 列 |
| `Conv3d`，核与步幅均为 `(1,2,2)` | `[1,5120,9,90,160]` | latent 帧、patch 行、patch 列 |
| `flatten(2).transpose(1,2)` | `[1,129600,5120]` | 窗内 token 序号 |
| 自注意力拆头 | `[1,129600,40,128]` | 每 token 有 40 个头，每头 64 对特征 |

列向前一步等于跨过 2 个 latent 列，对应生成画布上的 16 像素步幅。时间向前一步等于跨过一个 latent 帧。RoPE 的坐标由进入 DiT 的形状决定，最终视频裁掉的边缘、容器中的原始帧号都无需传给 RoPE。

### 3. 每个去噪步先查表，再让 patch token 与表行对齐

`forward_pre` 先调用 `self.rope(hidden_states, temporal_ids)`。此时还保留五维输入，RoPE 只读取形状，用 patch 步幅算出网格 `F,R,C`。随后同一个输入经 patch 卷积并展平。以 cos 为例，sin 完全同序。[位置表展开](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L443) · [与 patch 展平相邻的调用](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L828)

| 从 `[1024,128]` 拆出的列 | 默认取行 | 加上单例维度 | 在哪两个轴上广播 |
| --- | --- | --- | --- |
| 时间 `0:44` | `0:F` | `[F,1,1,44]` | 行、列 |
| 行 `44:86` | `0:R` | `[1,R,1,42]` | 时间、列 |
| 列 `86:128` | `0:C` | `[1,1,C,42]` | 时间、行 |

三个 `expand` 视图共享网格 `[F,R,C]`。沿通道 `cat` 后得到 `[F,R,C,128]`，再 `reshape` 为 `[1,S,1,128]`，其中 `S=F×R×C`。形状中第 0 和第 2 维的单例轴分别让所有 batch 样本和所有头共享相同的坐标表。每头有独立的 Q/K 特征，读同一个 token 的同一行系数。

**跟踪一个 token。** 取 `(f,r,c)=(2,3,5)`，列变化最快，序号为 `i=(2×90+3)×160+5=29285`。它的 cos 行是 `cat(self.freqs_cos[2,:44], self.freqs_cos[3,44:86], self.freqs_cos[5,86:128])`。卷积输出的 `[:,:,2,3,5]` 在展平后也落在 `[:,29285,:]`。右邻 `i=29286` 只把最后 42 个系数换成列 6 的系数。换到下一行同一列时序号增加 160，换到下一帧同一位置时增加 14400。

**窗口时间与扩散时间。** 首窗的全局 latent 7、8 使用局部时间坐标 7、8。到下一窗，它们成为历史前缀，局部坐标依次为 0、1，新位置从 2 开始。同一窗内的三次 DiT 调用都使用相同坐标。去噪的逐帧 `timestep` 走独立的 256 维时间嵌入，用于调制 block。历史前缀可以都取去噪时间 0，同时拥有不同的 RoPE 时间坐标。模型接口支持显式 `temporal_ids`，要求展平后有 F 个索引且均在 `[0,1024)`，只替换时间轴的查表行。当前 VSR 会话调用 `e.dit` 时省略此参数。[逐步调用与前缀](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L272) · [时间索引选择](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L459) · [去噪时间嵌入](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L371)

### 4. 每层对本层的 Q、K 各旋转一次，再计算注意力

1. Block 对视频状态做归一化和逐帧调制，送入视频自注意力 `attn1`，并传入本次前向的 `rotary_emb`。
2. 线性投影生成 Q、K、V。Q 和 K 各自在 **5120 维**上做各自的 RMSNorm，再拆成 40 个 128 维的头。V 直接拆头。
3. `_apply_rotary_qk(query,key,*rotary_emb)` 读取每个 token 对应的 cos/sin 行，按相邻偶奇通道旋转。输出与输入同形，自注意力随后消费 `(Q_rot,K_rot,V)`。因此稀疏全局层的块匹配、局部层的按块汇集，都发生在 Q/K 已带位置的阶段。
4. 图文交叉注意力 `attn2` 使用视频查询与文本、图像上下文，该调用省略 `rotary_emb`。下一层用自己的投影权重计算新 Q/K，再读同一张位置表。[归一化维度](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L262) · [投影、旋转、注意力分派](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L153) · [block 中的两种注意力](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L580)

固定配方每窗执行 3 次 DiT 前向。**基础表建一次，每窗组装 3 次 token 表，每窗执行 3×40=120 次 Q/K 成对旋转。** 同一次前向中，40 层接收同一个 `rotary_emb`。下一步重新进入 `forward_pre`，即使网格一样也会重新组装。这区分了“重复使用角度”和“重新旋转特征”两类开销。[三步配方](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/config.py#L89) · [逐层传递位置表](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L803)

### 5. 这一乘法在 GPU 上怎么执行

PyTorch 路径把 Q、K 分别交给 `_apply_rotary_eager`。符合条件的 NVIDIA 推理使用一个 Triton kernel 同时处理 Q 和 K，两路各写一份输出。分派检查 CUDA 构建、计算能力主版本 ≥8、梯度关闭、四张量同设备且连续。Q/K 须为同形非空四维 BF16，B≤65535，每头 128 维。两张表须同为 FP32 或同为 BF16，形状严格为 `[1,S,1,128]`。其他情况走 eager。[分派与 eager 实现](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L39)

一个 Triton program 处理单个样本、一个 token 的一组 8 个头，从该 token 的一行读 cos 偶列和 sin 奇列。内核关闭浮点乘加融合。FP32 表路径按 FP32 乘、加减，最后写 BF16。BF16 表路径的四项乘积各自先舍入到 BF16，再加减并写回 BF16，以对齐 eager 的舍入顺序。在示例网格中，单份 BF16 Q 为 `129600×40×128×2` 字节，约 1.24 GiB；两张 FP32 token 表合计约 126.56 MiB。融合减少了处理这样的大张量时的中间读写。[内核实现](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/rotary_kernel.py#L9) · [逐位对照测试](../../../../../../python/sglang/multimodal_gen/test/unit/test_wan21_vsr_rotary.py) · [已有 L40S 同输入实测](../../rope_optimization_20261130.md)

## 二、算法为何如此建表、如此旋转

![三轴角频率、相邻通道旋转和相对位置](algorithm.svg)

[打开可编辑算法图](algorithm.excalidraw)

### 1. 从角频率到可查的 cos/sin 系数

取任意一轴，其实数宽度为 d，包含 d/2 对通道。以时间轴为例，d=44。第 j 对使用的角频率、坐标 p 处的相位分别为

$$
\omega_j=10000^{-2j/d},\qquad
\phi_{p,j}=p\,\omega_j,\qquad j=0,\ldots,d/2-1.
$$

这里角频率的单位是“每前进一个该轴的 patch 坐标所转的弧度”。每轴都从 j=0 重新计数，分母用该轴自己的 d。时间轴 22 对，行轴、列轴各 21 对。j=0 时每步转 1 弧度，更大的 j 每步转得更慢。把坐标向量 `[0,…,1023]` 与频率向量做外积得到相位矩阵，对元素取 cos、sin，即得旋转系数。源码中 `freqs` 这个名字既出现在一维频率向量，也出现在外积后的角度矩阵；带 `_cos/_sin` 后缀的 buffer 已经完成了三角函数计算。[一维频率与外积实现](https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/models/embeddings.py#L1120-L1184)

| 轴 | 头内实数通道编号 | 头内通道对编号 | 每轴从频率到实数表的形状 |
| --- | --- | --- | --- |
| 时间 | 0…43 | 0…21 | `[22] → [1024,22] → cos/sin 各 [1024,44]` |
| 行 | 44…85 | 22…42 | `[21] → [1024,21] → cos/sin 各 [1024,42]` |
| 列 | 86…127 | 43…63 | `[21] → [1024,21] → cos/sin 各 [1024,42]` |

实数表中，同一相位的 cos 在相邻两列各存一次，sin 也各存一次。例如列轴第一对占通道 86、87。对前面的 token `(2,3,5)`，该对从列轴位置 5 取角度 `5×1=5` 弧度，时间和行坐标不会进入这对通道的计算。所有坐标都取 0 时，全部 64 对的 cos 都为 1、sin 都为 0，原点 token 的旋转为恒等变换。

### 2. 一对通道就是平面中的一次旋转

取一个头中 Q 或 K 的第 j 对相邻特征 `(a,b)`，把它看作复数 `a+ib`。乘以单位复数就得到旋转。记该对按所属轴查到的相位为 φ，则

$$
(a+ib)e^{i\phi}
=(a\cos\phi-b\sin\phi)+i(a\sin\phi+b\cos\phi).
$$

因此偶通道写 `a*cos − b*sin`，奇通道写 `a*sin + b*cos`。代码通过 `x.unflatten(-1,(-1,2))` 将 128 个数分为 64 对，从表的 `0::2` 取 cos、从 `1::2` 取 sin，再写回各自的通道。这里切偶列和奇列之所以成立，是因为上游对每个系数做了相邻重复。[实数旋转源码](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L39)

接上例，若 Q 在通道 86、87 上恰为 `(1,0)`，旋转后得到 `(cos 5,sin 5) ≈ (0.28366,−0.95892)`。平方和仍为 1。一般情形下每一对都保持长度，改变方向；以上性质在实数运算下成立，实际存储精度会引入舍入误差。

### 3. 为什么注意力可以读出相对位置

用 R(φ) 表示上面的二维旋转矩阵。在同一轴、同一通道对中，查询坐标为 p，键坐标为 u，原始特征分别为 q、k，该对对注意力点积的贡献为

$$
\big(R(p\omega_j)q\big)^\top R(u\omega_j)k
=q^\top R\big((u-p)\omega_j\big)k .
$$

等式来自旋转的转置等于反向旋转。对两者同时平移一个坐标，右侧差值保持不变。推广到视频 token 时，时间段使用帧差，行段使用行差，列段使用列差。每头点积累加 64 对的贡献，再按注意力规则缩放和归一化。V 承载供加权汇总的内容，位置通过 Q、K 的匹配分数影响它被取用的权重。

例如取两个相邻列上的 token，并假设它们在列轴第一对的原始 q、k 都为 `(1,0)`。列 5 与 6 的贡献是 `cos(6−5)=cos(1)≈0.54030`；列 0 与 1 也得到同一值。对这两个 token，时间段、行段的相对角都是零。实际注意力还取决于两者的内容特征和稀疏层可访问的键集合，因此整张注意力图仍随输入变化。

### 4. 如何对读原始 Excalidraw

| 参考图中的节点 | 当前 14B VSR 对应物 |
| --- | --- |
| 三次 `rope_params` → `torch.polar` → `freqs[1024,64]` | 三次 `get_1d_rotary_pos_embed`，同样是 22+21+21 个单位复数的相位。代码保存拆开且逐对重复的两张 `[1024,128]` 实数表 |
| 三段按帧、高、宽截取，再扩展拼成 `[75600,1,64]` | 图中示例网格为 `21×45×80`；本文的超分窗口为 `9×90×160`，得到 cos/sin 各 `[1,129600,1,128]` |
| `rope_apply` | 自注意力中的 `_apply_rotary_qk`，复数乘法展开成偶奇通道上的实数乘加减 |
| `t_embedding[...,256]` | 扩散步的时间嵌入分支。RoPE 单独用每头的 128 维视频特征与窗口 patch 坐标 |

对照两张图时，可先跟一对通道核对它属于哪一轴，再跟一个 token 核对该轴取哪一行。这样便能从参考图的复数 `freqs` 一直对应到运行时写回的两个 BF16 特征值。[参考 Excalidraw](../../../../../alg-arch/Wan21_t2v1-3B-always.excalidraw) · [当前 WanRotaryPosEmbed](../../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L407)

## 附：用 12 个 token 复算算法图

在现有 VSR 运行环境里，下面的例子只需要 CPU。输入覆盖两帧 latent，每帧 4×6 个 latent 位置；分 patch 后正好得到图中的 2×2×3 网格。把每对 Q/K 设为 (1,0)，输出就能直接读出旋转的 cos 和 sin。

```python
import torch
from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import (
    WanRotaryPosEmbed,
    _apply_rotary_qk,
)

rope = WanRotaryPosEmbed(128, (1, 2, 2), 1024)
cos, sin = rope(torch.zeros(1, 36, 2, 4, 6))
assert cos.shape == sin.shape == (1, 12, 1, 128)
q = torch.zeros(1, 12, 2, 128)
q[..., ::2] = 1
q_rot, k_rot = _apply_rotary_qk(q, q.clone(), cos, sin)

# token 8 的坐标为 (1,0,2)。三轴第一对的角频率均为 1。
angles = torch.tensor([1., 0., 2.])
starts = torch.tensor([0, 44, 86])
for out in (q_rot, k_rot):
    torch.testing.assert_close(out[0, 8, 0, starts], angles.cos())
    torch.testing.assert_close(out[0, 8, 0, starts + 1], angles.sin())
```

本次用当前仓库源码在交付镜像中做了 CPU 小张量核验。token 8 三轴首对依次得到约 `(0.5403,0.8415)`、`(1,0)`、`(−0.4161,0.9093)`，与图中坐标和旋转方向一致。
