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
