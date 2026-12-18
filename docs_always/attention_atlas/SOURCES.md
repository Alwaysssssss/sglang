# 图解与源码对照

[导览](README.md) · [交互浏览](index.html) · [本地清单](LOCAL.md)

每行链接均指向具体类、方法或函数定义。优先沿 `forward`、`__call__` 或对应内核往下读，再查调用处的掩码与配置。图示省略不影响该主题的残差、归一化、数据布局和设备分支。

公开实现以 Transformers `v5.19.0`、Diffusers `v0.41.0` 以及链接中的各项目为准。分支链接可能随上游推进而移位，可在对应文件内搜索符号名。外部仓库中也包括独立复现。文献作为研究背景，逐图行为以所链接实现为准。

本地路径相对当前目录。符号及源码行号的核对日期为 2026-12-15。

## [01 分数从哪里来](pages/01-score.excalidraw)

给定一个查询 q，先算它与每个候选位置 j 的相关性，再决定如何聚合值。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **01A 缩放点积** · Scaled dot product | 每行按键位置归一化，d 是每头的键维度。ViT 中每个图块都能读取其他图块和类别标记。 | [`eager_attention_forward`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/vit/modeling_vit.py#L164) · transformers `modeling_vit.py#L164` |
| **01B 加性注意力** · Additive attention | 图像描述器把解码状态广播到像素位置，逐点打分。这里的非线性是 ReLU，最终对像素轴做 Softmax。 | [`Attention`](https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Image-Captioning/blob/master/models.py#L54) · a-PyTorch-Tutorial-to-Image-Captioning `models.py#L54` |
| **01C 双线性交互** · Bilinear attention | 每个输出通道 h 对区域和词的成对交互打分。BCNet 给出未归一化的分数，权重归一化由上层决定。 | [`BCNet`](https://github.com/jnhwkim/ban-vqa/blob/master/bc.py#L16) · ban-vqa `bc.py#L16` |
| **01D 余弦注意力** · Scaled cosine | Swin V2 先消去向量长度，再学习每头的分数尺度。相对位置偏置加在 Softmax 前，尺度有上界。 | [`Swinv2SelfAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/swinv2/modeling_swinv2.py#L359) · transformers `modeling_swinv2.py#L359` |

相关阅读包括 [Transformer](https://arxiv.org/abs/1706.03762)、[ViT](https://arxiv.org/abs/2010.11929)。


## [02 分数、权重与门控](pages/02-weights.excalidraw)

限制分数、扩展归一化分母、组合两张权重图和调节输出，作用点各不相同。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **02A 分数软截断** · Logit softcap | Gemma 2 可在加掩码前把分数平滑限制在 ±c 内。仅在 softcap 配置启用时经过这条路径。 | [`eager_attention_forward`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/gemma2/modeling_gemma2.py#L176) · transformers `modeling_gemma2.py#L176` |
| **02B 可学习吸收项** · Attention sink | 额外标量参与归一化，真实键获得的权重和可小于 1。该项没有对应的值向量。与保留首帧的窗口策略分开看。 | [`eager_attention_forward`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/gpt_oss/modeling_gpt_oss.py#L227) · transformers `modeling_gpt_oss.py#L227` |
| **02C 差分注意力** · Differential attention | 两个归一化分布相减，λ 由参数和层深共同决定。权重可以为负。这里展示通用骨干的实现。 | [`MultiheadDiffAttn`](https://github.com/microsoft/unilm/blob/master/Diff-Transformer/multihead_diffattn.py#L30) · unilm `multihead_diffattn.py#L30` |
| **02D 逐元素输出门** · Gated attention | Qwen3.5 的全注意力层在输出投影前施加门控。Q 和门来自同一投影的不同切片，Q/K 还会做 RMSNorm。 | [`Qwen3_5Attention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L739) · transformers `modeling_qwen3_5.py#L739` |


## [03 查询头怎样共享键和值](pages/03-heads.excalidraw)

右侧画出四个查询头与 KV 的依赖。头数仅作示例，具体比例由模型配置决定。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **03A 多头注意力** · MHA | 每个查询头有自己的键头和值头，一一配对。分头后可学习不同关系，通道拼接后再混合。 | [`ViTAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/vit/modeling_vit.py#L192) · transformers `modeling_vit.py#L192` |
| **03B 多查询注意力** · MQA | 所有查询头共读一组 KV，减少 KV 缓存和读取量。查看 Falcon 的 multi_query 分支，其他配置另有布局。 | [`FalconAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/falcon/modeling_falcon.py#L199) · transformers `modeling_falcon.py#L199` |
| **03C 分组查询注意力** · GQA | 按组共享 KV，查询头数必须是 KV 头数的整数倍。repeat_kv 展示逻辑展开，融合内核可以直接读取各组。 | [`repeat_kv`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/llama/modeling_llama.py#L168) · transformers `modeling_llama.py#L168` |
| **03D 多头潜在注意力** · MLA | DeepSeek-V2 分离内容和旋转位置分量，内容先压缩。示例前向会展开 KV，实际缓存形式还取决于推理后端。 | [`DeepseekV2Attention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/deepseek_v2/modeling_deepseek_v2.py#L291) · transformers `modeling_deepseek_v2.py#L291` |

延伸源码包括 [`DeepseekV2Attention.expand_kv`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/deepseek_v2/modeling_deepseek_v2.py#L349) · transformers `modeling_deepseek_v2.py#L349`。

相关阅读包括 [GQA](https://arxiv.org/abs/2305.13245)、[DeepSeek-V2 与 MLA](https://arxiv.org/abs/2405.04434)。


## [04 位置怎样影响匹配](pages/04-position.excalidraw)

看位置进入分数矩阵、Q/K 的旋转角或每个模态的坐标轴。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **04A 相对位置分桶** · Relative bias | T5 把近距离细分，远距离逐渐合并到更宽的桶中。双向和因果配置对正负距离使用不同的分桶逻辑。 | [`T5Attention.compute_bias`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/t5/modeling_t5.py#L264) · transformers `modeling_t5.py#L264` |
| **04B 线性距离偏置** · ALiBi | BLOOM 用掩码累积得到有效位置，再乘头特有的斜率。因果行内常量经 Softmax 抵消，可写成相对距离形式。 | [`build_alibi_tensor`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/bloom/modeling_bloom.py#L45) · transformers `modeling_bloom.py#L45` |
| **04C 旋转位置编码** · RoPE | 一对通道构成旋转平面，点积包含相位差。这条路径只旋转 Q 和 K，V 仍携带原值。 | [`apply_rotary_pos_emb`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/llama/modeling_llama.py#L127) · transformers `modeling_llama.py#L127` |
| **04D 多轴旋转编码** · M-RoPE | Qwen3-VL 以三条位置轴为图像和视频编码时空位置。文本位置可在三轴上相同。频段编排需匹配模型版本。 | [`Qwen3VLTextRotaryEmbedding`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L357) · transformers `modeling_qwen3_vl.py#L357` |

延伸源码包括 [`Qwen3VLTextRotaryEmbedding.recomposition_frequencies`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L410) · transformers `modeling_qwen3_vl.py#L410`。

相关阅读包括 [Qwen2.5-VL](https://arxiv.org/abs/2502.13923)。


## [05 跨模态连接的四种基本形状](pages/05-fusion.excalidraw)

判断谁在提问、谁提供内容，以及哪些流获得更新。箭头沿数据流方向。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **05A 模态内自注意力** · Self-attention | Q、K、V 来自同一序列，输出与查询行逐一对应。CLIP 的视觉塔、文本塔各有自己的层，可见范围可不同。 | [`CLIPAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/clip/modeling_clip.py#L280) · transformers `modeling_clip.py#L280` |
| **05B 单向交叉注意力** · Cross-attention | 视频位置向文本取值，注意力矩阵为视频长度 × 文本长度。本次调用只产生视频端的更新，条件文本是只读的。 | [`WanT2VCrossAttention`](../../python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L286) · SGLang `wanvideo.py#L286` |
| **05C 双向协同注意力** · Co-attention | LXMERT 以两次交叉注意力交换信息，两侧各自归一化。随后两流还有各自的自注意力和前馈层。 | [`LxmertXLayer.cross_att`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/lxmert/modeling_lxmert.py#L377) · transformers `modeling_lxmert.py#L377` |
| **05D 拼接后自注意力** · Early fusion | LayoutLMv3 把两路嵌入拼到一个序列，一起经过编码器。词与图块可以在同一次归一化内竞争权重。 | [`LayoutLMv3Model.forward`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/layoutlmv3/modeling_layoutlmv3.py#L623) · transformers `modeling_layoutlmv3.py#L623` |

延伸源码包括 [`LxmertXLayer.forward`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/lxmert/modeling_lxmert.py#L417) · transformers `modeling_lxmert.py#L417`。

相关阅读包括 [多模态 Transformer 综述](https://arxiv.org/abs/2206.06488)。


## [06 视觉怎样接入语言模型](pages/06-bridge.excalidraw)

从独立编码、占位符替换，到插层读取和少量共享中介，信息交换的时机不同。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **06A 双塔后期匹配** · CLIP dual encoder | 两塔各自完成序列处理，最终用全局向量做对比匹配。相似度矩阵用于匹配样本。塔间没有逐层交叉注意力。 | [`CLIPModel.forward`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/clip/modeling_clip.py#L748) · transformers `modeling_clip.py#L748` |
| **06B 视觉词元注入** · LLaVA token injection | 视觉向量写到占位符处，再走语言模型的自注意力。实际可见性取决于所接语言骨干，此处画常用因果路径。 | [`LlavaModel.forward`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/llava/modeling_llava.py#L219) · transformers `modeling_llava.py#L219` |
| **06C 插层门控交叉** · Flamingo gated cross | 依据媒体出现位置限定文本能读取哪些视觉词元。交叉分支和前馈分支有独立的零初始化门。 | [`GatedCrossAttentionBlock`](https://github.com/mlfoundations/open_flamingo/blob/main/open_flamingo/src/helpers.py#L236) · open_flamingo `helpers.py#L236` |
| **06D 共享瓶颈词元** · MBT bottleneck | 各流只带少量公共词元 B，通过它们跨层传递信息。图示为独立编码器的瓶颈融合分支，融合起始层可配。 | [`Encoder`](https://github.com/google-research/scenic/blob/main/scenic/projects/mbt/model.py#L241) · scenic `model.py#L241` |

延伸源码包括 [`MaskedCrossAttention`](https://github.com/mlfoundations/open_flamingo/blob/main/open_flamingo/src/helpers.py#L136) · open_flamingo `helpers.py#L136`、[`MllamaCrossAttentionDecoderLayer`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/mllama/modeling_mllama.py#L665) · transformers `modeling_mllama.py#L665`。

相关阅读包括 [Flamingo](https://arxiv.org/abs/2204.14198)、[MBT](https://arxiv.org/abs/2107.00135)、[CLIP](https://arxiv.org/abs/2103.00020)。


## [07 少量查询读取长输入](pages/07-query.excalidraw)

学习到的查询决定输出长度。区分查询是否也进入 KV，以及多轮迭代中谁被更新。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **07A 潜在阵列** · Perceiver | 用更短的潜在阵列吸收长输入，再在潜空间反复计算。输入长度和内部序列长度可以独立设定。 | [`PerceiverEncoder`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/perceiver/modeling_perceiver.py#L418) · transformers `modeling_perceiver.py#L418` |
| **07B 查询变换器** · BLIP-2 Q-Former | 带交叉层时，取查询前缀读取冻结视觉编码器的特征。仅指定层发生交叉读取，联合文本时查询与文本路径不同。 | [`Blip2QFormerLayer`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/blip_2/modeling_blip_2.py#L678) · transformers `modeling_blip_2.py#L678` |
| **07C 潜变量重采样** · Perceiver Resampler | Idefics2 把当前潜变量也拼到键和值中，参与本轮更新。输出行只对应潜变量，供后续语言模型消费。 | [`Idefics2PerceiverAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/idefics2/modeling_idefics2.py#L534) · transformers `modeling_idefics2.py#L534` |
| **07D 探针池化** · Attention pooling | SigLIP 2 用一个可学习的查询汇总有效图块。每张图得到一个向量，和直接对所有图块求均值不同。 | [`Siglip2MultiheadAttentionPoolingHead`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/siglip2/modeling_siglip2.py#L664) · transformers `modeling_siglip2.py#L664` |

延伸源码包括 [`Idefics2PerceiverResampler`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/idefics2/modeling_idefics2.py#L684) · transformers `modeling_idefics2.py#L684`、[`Blip2QFormerMultiHeadAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/blip_2/modeling_blip_2.py#L535) · transformers `modeling_blip_2.py#L535`。

相关阅读包括 [BLIP-2](https://arxiv.org/abs/2301.12597)。


## [08 从视觉位置到对象和区域](pages/08-object.excalidraw)

对象查询、区域掩码和槽竞争都能聚合像素，但归一化方向与迭代规则不同。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **08A 对象查询** · DETR decoder | 查询之间先交换信息，再从编码器的空间特征取值。对象位置嵌入进入匹配过程，输出继续预测类别和框。 | [`DetrDecoderLayer`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/detr/modeling_detr.py#L650) · transformers `modeling_detr.py#L650` |
| **08B 掩码交叉注意力** · Mask2Former | 上层预测的分割掩码限制本层每个查询读取的空间区域。按尺度轮换特征，区域选择会随预测结果改变。 | [`Mask2FormerMaskedAttentionDecoderLayer`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/mask2former/modeling_mask2former.py#L1593) · transformers `modeling_mask2former.py#L1593` |
| **08C 槽竞争** · Slot Attention | 每个位置先在多个槽之间分配，再对每个槽的输入加权平均。迭代使用 GRU 和残差 MLP，竞争轴是关键。 | [`SlotAttention`](https://github.com/google-research/google-research/blob/master/slot_attention/model.py#L22) · google-research `model.py#L22` |
| **08D 可学习分组** · GroupViT | 在组轴上分配图块，训练可用 Gumbel 和硬分配。组数控制下一阶段的序列长度，可保留分组图。 | [`GroupViTAssignAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/groupvit/modeling_groupvit.py#L160) · transformers `modeling_groupvit.py#L160` |

相关阅读包括 [Mask2Former](https://arxiv.org/abs/2112.01527)、[Slot Attention](https://arxiv.org/abs/2006.15055)。


## [09 扩散模型怎样读条件](pages/09-diffusion.excalidraw)

看文本、图像和噪声潜变量在归一化前后何时汇合。S 表示一次独立的 Softmax。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **09A 串行自注意与跨读** · U-Net transformer | 常见 Stable Diffusion 路径先在图像内部通信，再注入文本。层内有残差与归一化，only_cross_attention 等开关可改路。 | [`BasicTransformerBlock`](https://github.com/huggingface/diffusers/blob/v0.41.0/src/diffusers/models/attention.py#L752) · diffusers `attention.py#L752` |
| **09B 解耦图像提示** · IP-Adapter | 两次注意力独立归一化，图像分支有独立的 K/V 投影。调整图像分支系数会直接改变参考图增量的大小。 | [`IPAttnProcessor`](https://github.com/tencent-ailab/IP-Adapter/blob/main/ip_adapter/attention_processor.py#L82) · IP-Adapter `attention_processor.py#L82` |
| **09C 图生视频双条件** · Wan I2V | Wan 把条件中的图像与文本部分拆开，两路共用视频查询。类似 IP-Adapter 的双路归一化，具体投影和缩放遵循 Wan。 | [`WanI2VCrossAttention.forward`](../../python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L369) · SGLang `wanvideo.py#L369` |
| **09D 双流联合注意力** · MM-DiT | 两套投影合并到一张注意力图，再按行切回各模态。图像键与文本键竞争同一个分母，条件输出按配置处理。 | [`JointAttnProcessor2_0`](https://github.com/huggingface/diffusers/blob/v0.41.0/src/diffusers/models/attention_processor.py#L1422) · diffusers `attention_processor.py#L1422` |

延伸源码包括 [`StableDiffusionAttention`](../../python/sglang/multimodal_gen/runtime/models/dits/stable_diffusion.py#L142) · SGLang `stable_diffusion.py#L142`、[`FluxAttention`](../../python/sglang/multimodal_gen/runtime/models/dits/flux.py#L489) · SGLang `flux.py#L489`。

相关阅读包括 [IP-Adapter](https://arxiv.org/abs/2308.06721)、[MM-DiT](https://arxiv.org/abs/2403.03206)。


## [10 图像、文本与音视频生成](pages/10-joint.excalidraw)

同为生成模型，单流、双流、双向交叉和混合序列对应不同的数据依赖。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **10A 单流并行投影** · FLUX.2 single stream | 单流块在共享序列上并行计算注意力与前馈分支。这里的并行指块内两路计算，与跨设备并行分开理解。 | [`Flux2ParallelSelfAttention`](../../python/sglang/multimodal_gen/runtime/models/dits/flux_2.py#L991) · SGLang `flux_2.py#L991` |
| **10B 联合缓冲区** · Qwen-Image | 类名带 CrossAttention，实际把两路 Q、K、V 放进联合序列。从 _project_qkv_into_joint_buffers 继续查写入与切分顺序。 | [`QwenImageCrossAttention`](../../python/sglang/multimodal_gen/runtime/models/dits/qwen_image.py#L746) · SGLang `qwen_image.py#L746` |
| **10C 音视频双向交叉** · LTX-2 | 音频到视频、视频到音频分别有注意力模块和调制参数。两个方向可以有不同序列长度，各自按对侧的键归一化。 | [`LTX2TransformerBlock`](../../python/sglang/multimodal_gen/runtime/models/dits/ltx_2.py#L1144) · SGLang `ltx_2.py#L1144` |
| **10D 混合模态打包** · MiniMax H3 | 多个媒体段进入同一条序列，一次读到其他模态内容。换脸 ref2av 的实际段顺序和最后一层行裁剪见 H3 专页。 | [`MiniMaxH3Attention`](../../python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py#L1432) · SGLang `minimax_h3.py#L1432` |

延伸源码包括 [`_project_qkv_into_joint_buffers`](../../python/sglang/multimodal_gen/runtime/models/dits/qwen_image.py#L683) · SGLang `qwen_image.py#L683`、[`LTX2Attention`](../../python/sglang/multimodal_gen/runtime/models/dits/ltx_2.py#L742) · SGLang `ltx_2.py#L742`。


## [11 哪些位置互相可见](pages/11-mask.excalidraw)

小图的行是查询 Q，列是键 K。深色格表示允许读取，浅灰表示屏蔽。均为缩小示例。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **11A 全双向** · Bidirectional | 每个查询可看见所有有效键，常见于图像编码器。如果存在填充，仍应屏蔽填充键。示意图省略填充。 | [`ViTAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/vit/modeling_vit.py#L192) · transformers `modeling_vit.py#L192` |
| **11B 因果自注意力** · Causal | 预填充阶段是下三角，增量解码只需计算新增查询。缓存命中时，K 的长度可大于本轮 Q 的长度。 | [`LlamaModel.forward`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/llama/modeling_llama.py#L356) · transformers `modeling_llama.py#L356` |
| **11C 双向前缀** · Prefix LM | PaliGemma 的提示前缀内部互见，回答可读前缀和已有回答。图示为预填充提供 token_type_ids 的分支，前三格是前缀。 | [`PaliGemmaModel.forward`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/paligemma/modeling_paligemma.py#L178) · transformers `modeling_paligemma.py#L178` |
| **11D 图像块内双向** · Image block mask | 全局层中，同图内部可双向读取，其他位置遵守因果规则。第 2、3 格与第 5、6 格分属两幅图，图像之间有先后。 | [`create_masks_for_vision_model`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/gemma3/modeling_gemma3.py#L698) · transformers `modeling_gemma3.py#L698` |


## [12 长序列怎样保留远处信息](pages/12-long.excalidraw)

沿对角线限制读取、交替插入全局层，或让少数位置成为跨窗口通路。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **12A 因果滑窗** · Sliding window | 第 i 行只读取最近 w 个有效位置，图中 w 为 3。窗口之外的信息仍可能经前层传播，实际宽度取自配置。 | [`Gemma3Attention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/gemma3/modeling_gemma3.py#L297) · transformers `modeling_gemma3.py#L297` |
| **12B 局部与全局交替** · Local / global layers | 不同层使用不同可见范围，全局层直接读取更长的历史。图示为全局因果层。图像块内部规则由多模态掩码决定。 | [`Gemma3TextModel.forward`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/gemma3/modeling_gemma3.py#L500) · transformers `modeling_gemma3.py#L500` |
| **12C 滑窗与全局词元** · Longformer | 普通位置读近邻和全局词元，全局词元可以反向读全序列。示意首位为全局词元，常用作分类或问题摘要。 | [`LongformerSelfAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/longformer/modeling_longformer.py#L446) · transformers `modeling_longformer.py#L446` |
| **12D 随机块稀疏** · BigBird | 给局部块增加远处随机连接和全局连接。每格代表一块，实际随机布局受块数、种子和边界影响。 | [`BigBirdBlockSparseAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/big_bird/modeling_big_bird.py#L210) · transformers `modeling_big_bird.py#L210` |


## [13 视觉窗口与下采样](pages/13-windows.excalidraw)

缩小候选区域或压缩键值序列，都会减少比较次数。压缩后的值可能含有多处信息。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **13A 移动窗口** · Shifted windows | Swin 相邻层改变窗口边界，让相邻窗口逐层交换信息。图中画单层分块。循环平移后还需要阻止跨边界误连。 | [`SwinLayer`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/swin/modeling_swin.py#L508) · transformers `modeling_swin.py#L508` |
| **13B 分窗与全图层** · Qwen2.5-VL ViT | 视觉骨干按层号选择窗口或完整分段边界。全图仍尊重样本和时间片边界，不会让整个批次彼此通信。 | [`Qwen2_5_VisionTransformerPretrainedModel`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L387) · transformers `modeling_qwen2_5_vl.py#L387` |
| **13C 滑动邻域** · 3D neighborhood | LTX 视频解码器给每个位置定义时间、高、宽的三维邻域。边缘窗口向内移以保持核大小。小图仅画一维切片。 | [`_neighborhood_block_mask`](../../python/sglang/multimodal_gen/runtime/models/decoders/ltx_2_5_diffusion_decoder.py#L170) · SGLang `ltx_2_5_diffusion_decoder.py#L170` |
| **13D 空间降采样** · PVT spatial reduction | 保留高分辨率查询，在更低分辨率上生成键和值。图示为 sr_ratio 大于 1 的卷积分支，输出行数仍等于输入。 | [`PvtV2SelfAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/pvt_v2/modeling_pvt_v2.py#L85) · transformers `modeling_pvt_v2.py#L85` |

延伸源码包括 [`LTX2VideoVaeNeighborhoodAttention`](../../python/sglang/multimodal_gen/runtime/models/decoders/ltx_2_5_diffusion_decoder.py#L350) · SGLang `ltx_2_5_diffusion_decoder.py#L350`。

相关阅读包括 [Swin Transformer](https://arxiv.org/abs/2103.14030)。


## [14 时空展开、分解与流式更新](pages/14-video.excalidraw)

T 是帧数，S 是每帧的空间位置数。比较一次读取 T×S、分轴读取和保留历史的开销。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **14A 联合时空注意力** · VideoMAE | 可见的时空块在同一个序列中做全局注意力。预训练可能先去掉部分输入块，图中只画进入本层的块。 | [`VideoMAESelfAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/videomae/modeling_videomae.py#L209) · transformers `modeling_videomae.py#L209` |
| **14B 先时间后空间** · Divided space-time | TimeSformer 分解路径先建立跨帧关系，再建立帧内关系。两次归一化，类别词元另行处理。每头主项为 ST² + TS²。 | [`TimesformerLayer`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/timesformer/modeling_timesformer.py#L278) · transformers `modeling_timesformer.py#L278` |
| **14C 轴向注意力** · Axial attention | 每次只在一条轴上形成注意力矩阵，其他轴折入批维度。图示为并行求和分支，代码也支持沿轴依次执行。 | [`AxialAttention`](https://github.com/lucidrains/axial-attention/blob/master/axial_attention/axial_attention.py#L153) · axial-attention `axial_attention.py#L153` |
| **14D 流式缓存读取** · Causal Wan | 当前块查询读取可用的缓存和本块键值，后续块尚未写入。示意每块有两行，实际保留长度与缓存布局有关。 | [`CausalWanSelfAttention`](../../python/sglang/multimodal_gen/runtime/models/dits/causal_wanvideo.py#L79) · SGLang `causal_wanvideo.py#L79` |

相关阅读包括 [TimeSformer](https://arxiv.org/abs/2102.05095)。


## [15 声音序列怎样汇聚](pages/15-audio.excalidraw)

音频编码常按时间分块，语音解码按文字查询声音，声纹任务还会对时间统计量加权。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **15A 语音解码跨读** · Whisper | 解码器用已生成词元作为查询，读取编码好的音频帧。文本侧因果约束和声音侧有效帧掩码承担不同职责。 | [`WhisperDecoderLayer`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/whisper/modeling_whisper.py#L418) · transformers `modeling_whisper.py#L418` |
| **15B 相对时间打分** · Conformer | 相对位置分支将位置分数移位后与内容分数配准。查看 relative 配置，同一类也容纳其他位置编码方式。 | [`Wav2Vec2ConformerSelfAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/wav2vec2_conformer/modeling_wav2vec2_conformer.py#L496) · transformers `modeling_wav2vec2_conformer.py#L496` |
| **15C 分块与重叠上下文** · Gemma 4 audio | 相邻查询块不重叠，各块读取的左右上下文可以重叠。上下文大小和有效掩码共同限定可见范围，小图展示候选窗。 | [`Gemma4AudioAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/gemma4/modeling_gemma4.py#L257) · transformers `modeling_gemma4.py#L257` |
| **15D 注意力统计池化** · Attentive statistics | Qwen2.5-Omni 的声纹分支把可变时长压成固定统计量。权重沿有效时间步归一化，输出同时携带中心和离散程度。 | [`AttentiveStatisticsPooling`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen2_5_omni/modeling_qwen2_5_omni.py#L2537) · transformers `modeling_qwen2_5_omni.py#L2537` |

延伸源码包括 [`WhisperAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/whisper/modeling_whisper.py#L242) · transformers `modeling_whisper.py#L242`。


## [16 音画对齐与多源融合](pages/16-av.excalidraw)

时间可以作为批维、打包分段或池化后的主轴。最后一格展示用门控混合两路声音特征。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **16A 逐帧音频注入** · Wan S2V | 在注入层把时间折进批维，每帧视频读取对应的音频条件。音频特征可能已聚合上下文，本层的配对仍按帧组织。 | [`WanModelS2V.after_transformer_block`](../../python/sglang/multimodal_gen/runtime/models/dits/wan_s2v.py#L1044) · SGLang `wan_s2v.py#L1044` |
| **16B 逐帧探针池化** · MOVA | 每帧独立压缩空间位置，保留完整时间轴供跨塔连接。输出是 B × T × D，查询向量在帧间共享。 | [`PerFrameAttentionPooling`](../../python/sglang/multimodal_gen/runtime/models/bridges/mova_dual_tower.py#L104) · SGLang `mova_dual_tower.py#L104` |
| **16C 变长音频分段** · Omni audio | 用累计长度切出多个音频段，避免跨段混合。融合内核可直接使用边界，其他实现可先拆段再拼回。 | [`Qwen2_5OmniAudioAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen2_5_omni/modeling_qwen2_5_omni.py#L561) · transformers `modeling_qwen2_5_omni.py#L561` |
| **16D 局部全局融合** · CLAP AFF | 门值来自局部和全局特征，输出为 2gX + 2(1−g)R。这是特征重标定，权重不沿词元维做 Softmax。 | [`ClapAudioAFFBlock`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/clap/modeling_clap.py#L184) · transformers `modeling_clap.py#L184` |

延伸源码包括 [`ConditionalCrossAttention`](../../python/sglang/multimodal_gen/runtime/models/bridges/mova_dual_tower.py#L209) · SGLang `mova_dual_tower.py#L209`。


## [17 从二维采样到三维坐标](pages/17-geometry.excalidraw)

关键是候选点怎样产生、坐标怎样对齐，以及汇聚时是否为不同通道保留不同权重。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **17A 多尺度可变形** · Deformable DETR | 查询预测每个尺度少量采样点的偏移和权重，按坐标插值。权重由查询预测，可直接避开对所有像素做点积。 | [`DeformableDetrMultiscaleDeformableAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/deformable_detr/modeling_deformable_detr.py#L542) · transformers `modeling_deformable_detr.py#L542` |
| **17B 多相机空间跨读** · BEV spatial cross | BEVFormer 只把对某个相机可见的查询送去跨读。同一个鸟瞰位置可能落在多路视野中，按可见相机数归一。 | [`SpatialCrossAttention`](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/spatial_cross_attention.py#L32) · BEVFormer `spatial_cross_attention.py#L32` |
| **17C 鸟瞰时序融合** · BEV temporal self | 当前查询从历史和当前的鸟瞰平面采样，聚合跨时信息。历史坐标对齐依赖上游提供的参考点和运动补偿。 | [`TemporalSelfAttention`](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/temporal_self_attention.py#L26) · BEVFormer `temporal_self_attention.py#L26` |
| **17D 点云向量注意力** · Point Transformer | 对邻点维归一化，不同通道组可以给同一邻点不同权重。几何偏移既影响打分，也进入被聚合的值。 | [`PointTransformerLayer`](https://github.com/POSTECH-CVLab/point-transformer/blob/master/model/pointtransformer/pointtransformer_seg.py#L7) · point-transformer `pointtransformer_seg.py#L7` |

延伸源码包括 [`MSDeformableAttention3D`](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/spatial_cross_attention.py#L179) · BEVFormer `spatial_cross_attention.py#L179`。

相关阅读包括 [Deformable DETR](https://arxiv.org/abs/2010.04159)、[BEVFormer](https://arxiv.org/abs/2203.17270)。


## [18 雷达扫描与动作生成](pages/18-sensor.excalidraw)

同一个模型栈中，角度有环形边界，时间有方向，动作块则需要按组定义先后关系。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **18A 环形空间邻域** · LiDAR neighborhood | 当 circular 开启时，方位角两端的格点也互为邻居。图中截取一条水平扫描线，垂直方向另有边界处理。 | [`LidarNeighborhoodAttention`](../../python/sglang/multimodal_gen/runtime/models/vaes/cosmos3_lidar/layers.py#L131) · SGLang `layers.py#L131` |
| **18B 沿扫描时间读取** · LiDAR temporal | 把高度和宽度折入批维，给每个位置独立维护时间历史。流式调用把历史 K/V 与新扫描合并，保留时间顺序。 | [`LidarCausalTemporalAttention`](../../python/sglang/multimodal_gen/runtime/models/vaes/cosmos3_lidar/layers.py#L260) · SGLang `layers.py#L260` |
| **18C 因果时空联合** · LiDAR joint | 瓶颈层同时读取时间和空间，当前扫描内的位置可以互看。缓存保留未旋转的键，便于滑出较早的扫描后重新定位。 | [`LidarJointAttention`](../../python/sglang/multimodal_gen/runtime/models/vaes/cosmos3_lidar/layers.py#L383) · SGLang `layers.py#L383` |
| **18D 视觉语言动作分块** · π0.5 block mask | 组内双向，后组可读前组。分段由输入标记决定。动作后缀可整体更新，同时保护前缀不受后组影响。 | [`make_att_2d_masks`](../../python/sglang/multimodal_gen/runtime/models/vlas/pi05_core.py#L928) · SGLang `pi05_core.py#L928` |

延伸源码包括 [`PiGemmaAttention`](../../python/sglang/multimodal_gen/runtime/models/vlas/pi05_core.py#L257) · SGLang `pi05_core.py#L257`。


## [19 提示、区域和文本怎样对齐](pages/19-grounding.excalidraw)

区分共享一张打分图、顺序交换两个方向，以及把外部对象作为额外词元写入视觉流。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **19A 双向提示交互** · SAM two-way | 先细化点、框和掩码查询，再由图像位置反向读取提示。第二次跨读使用已经更新过的提示，两个方向有先后。 | [`SamTwoWayAttentionBlock`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/sam/modeling_sam.py#L273) · transformers `modeling_sam.py#L273` |
| **19B 共用跨模态分数** · Grounding DINO | 一次矩阵乘法提供两个方向的分数，再各自加掩码归一化。转置发生在 Softmax 之前，两个权重矩阵通常互不为转置。 | [`GroundingDinoBiMultiHeadAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/grounding_dino/modeling_grounding_dino.py#L712) · transformers `modeling_grounding_dino.py#L712` |
| **19C 自引导交叉** · MCAN guided attention | 问答模型先在图像内部建模，再根据问题词选择相关区域信息。堆叠的 SGA 层接收已编码的问题，输出行数与区域数相同。 | [`SGA`](https://github.com/MILVLG/mcan-vqa/blob/master/core/model/mca.py#L134) · mcan-vqa `mca.py#L134` |
| **19D 对象门控注入** · GLIGEN gated SA | 加入对象条件后联合计算，只把视觉行回写主干。注意力和前馈增量有各自的门，关闭时可旁路。 | [`GatedSelfAttentionDense`](https://github.com/huggingface/diffusers/blob/v0.41.0/src/diffusers/models/attention.py#L538) · diffusers `attention.py#L538` |

延伸源码包括 [`GroundingDinoFusionLayer`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/grounding_dino/modeling_grounding_dino.py#L888) · transformers `modeling_grounding_dino.py#L888`。

相关阅读包括 [Segment Anything](https://arxiv.org/abs/2304.02643)。


## [20 注意力层内外的复用](pages/20-variants.excalidraw)

比较共享键值、对头做线性混合、跨层选择残差，以及对生成条件分支插值。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **20A 跨层共享键值** · Cross-layer KV sharing | Gemma 4 的共享层沿用先前同类型层保存的 KV。查询仍由当前层产生，是否启用取决于共享层数配置。 | [`Gemma4TextAttention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/gemma4/modeling_gemma4.py#L1153) · transformers `modeling_gemma4.py#L1153` |
| **20B 头间混合** · Talking heads | CaiT 在概率归一化前后分别让头之间通信。第二次线性变换后，单头的最终权重未必仍是概率分布。 | [`Attention_talking_head`](https://github.com/facebookresearch/deit/blob/main/cait_models.py#L86) · deit `cait_models.py#L86` |
| **20C 深度方向残差** · Block attention residual | Sana Video 2 为每个位置选择先前不同块的表示。这里加权的轴是残差来源，序列中的位置没有相互交换。 | [`BlockAttentionResidual`](../../python/sglang/multimodal_gen/runtime/models/dits/sana_video2.py#L259) · SGLang `sana_video2.py#L259` |
| **20D 双条件插值** · Dual Transformer | 同一输入在两种条件下分别经过变换器，按比例混合增量。融合发生在整个子模型之后，可与层内解耦交叉对照。 | [`DualTransformer2DModel.forward`](https://github.com/huggingface/diffusers/blob/v0.41.0/src/diffusers/models/transformers/dual_transformer_2d.py#L97) · diffusers `dual_transformer_2d.py#L97` |

延伸源码包括 [`SanaVideo2Transformer3DModel`](../../python/sglang/multimodal_gen/runtime/models/dits/sana_video2.py#L282) · SGLang `sana_video2.py#L282`。


## [21 视觉与声音的通道重标定](pages/21-gates.excalidraw)

先压缩特征得到门值，再与原特征逐元素相乘。这里的注意力不需要显式构造 QK 矩阵。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **21A 通道挤压与激励** · SE | Qwen2.5-Omni 声音模块以时间均值为每个通道估计门值。沿时间广播，同一通道在不同时间位置共享尺度。 | [`SqueezeExcitationBlock`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen2_5_omni/modeling_qwen2_5_omni.py#L2507) · transformers `modeling_qwen2_5_omni.py#L2507` |
| **21B 通道与空间串联** · CBAM | 先由全局平均与最大池化生成通道门，再学习空间门。第二个门使用已做过通道加权的特征，两步依次执行。 | [`CBAM`](https://github.com/Jongchan/attention-module/blob/master/MODELS/cbam.py#L84) · attention-module `cbam.py#L84` |
| **21C 高效通道注意力** · ECA | 在通道序列上做轻量一维卷积，让相邻通道交换统计量。核宽决定每个通道估计门值时用到多大的局部范围。 | [`eca_layer`](https://github.com/BangguWu/ECANet/blob/master/models/eca_module.py#L5) · ECANet `eca_module.py#L5` |
| **21D 坐标注意力** · Coordinate attention | 分别保留水平、垂直方向的位置，再广播两个一维门。每个通道的二维调制图由两条方向门共同决定。 | [`CoordAtt`](https://github.com/houqb/CoordAttention/blob/main/coordatt.py#L22) · CoordAttention `coordatt.py#L22` |


## [22 空间关系、通道关系与尺度选择](pages/22-maps.excalidraw)

先确定权重的两个轴。空间相似度、通道协方差与分支选择对应的矩阵维度完全不同。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **22A 非局部块** · Non-local block | 每个位置读取远处位置的特征，键和值可先做空间池化。实现可选 Softmax 或点积归一化，常用于视频特征图。 | [`NonLocal`](https://github.com/facebookresearch/pytorchvideo/blob/main/pytorchvideo/layers/nonlocal_net.py#L10) · pytorchvideo `nonlocal_net.py#L10` |
| **22B 通道交叉协方差** · XCiT XCA | 每头在通道间计算相关性，序列长度 N 进入内积轴。d 为头内通道数，学习到的温度控制分布集中程度。 | [`XCA`](https://github.com/facebookresearch/xcit/blob/main/xcit.py#L221) · xcit `xcit.py#L221` |
| **22C 三轴交互门** · Triplet attention | 通过轴置换，用二维门分别捕获三组维度之间的依赖。图中包含空间分支，关闭该分支时只混合另外两路。 | [`TripletAttention`](https://github.com/LandskapeAI/triplet-attention/blob/master/triplet_attention.py#L70) · triplet-attention `triplet_attention.py#L70` |
| **22D 选择性卷积核** · Selective kernel | 把不同感受野的输出按通道分配到多个尺度分支。每个通道沿分支轴竞争，选择随输入变化。 | [`SKConv`](https://github.com/developer0hye/SKNet-PyTorch/blob/master/sknet.py#L7) · SKNet-PyTorch `sknet.py#L7` |


## [23 像素级空间关系](pages/23-pixels.excalidraw)

从跨行列的长连接，到间隔取样和按通道统计量重标定。右侧方格的中心点是空间查询位置。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **23A 十字交叉** · Criss-cross | 一个查询读取整行和整列，交点在归一化时只计算一次。同一轮共同归一化，与沿两个轴各自独立计算的 14C 不同。 | [`CrissCrossAttention`](https://github.com/open-mmlab/mmcv/blob/main/mmcv/ops/cc_attention.py#L20) · mmcv `cc_attention.py#L20` |
| **23B 膨胀局部窗口** · Dilated attention | 沿二维网格以固定间隔取邻居，控制采样点数量与感受野。示意为间隔 2 的九点采样，多组头可采用不同间隔。 | [`DilateAttention`](https://github.com/JIAOJIAYUASD/dilateformer/blob/main/models/dilateformer.py#L27) · dilateformer `dilateformer.py#L27` |
| **23C 位置关系图** · DANet PAM | 构建所有空间位置间的矩阵，再把汇聚结果以可学系数加回。同一源码另有通道关系模块 CAM，归一化的轴不同。 | [`PAM_Module`](https://github.com/junfu1115/DANet/blob/master/encoding/nn/da_att.py#L19) · DANet `da_att.py#L19` |
| **23D 无参神经元门** · SimAM | 每个通道按空间均值与方差为每个神经元生成独立门值。无需学习门控权重，有数值稳定常量，和通道统一门不同。 | [`simam_module`](https://github.com/ZjjConan/SimAM/blob/master/networks/attentions/simam_module.py#L5) · SimAM `simam_module.py#L5` |

延伸源码包括 [`CAM_Module`](https://github.com/junfu1115/DANet/blob/master/encoding/nn/da_att.py#L54) · DANet `da_att.py#L54`。


## [24 把分数映射成权重](pages/24-distribution.excalidraw)

左侧为候选分数，右侧柱高仅示意不同映射的输出形态。稀疏概率并不自动省掉打分计算。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **24A 逐对激活** · Sigmoid attention | 每对连接独立激活，权重之和可以随序列长度变化。与 02D 的输出门位置不同，偏置用于调节整体激活水平。 | [`FlashSigmoidAttention`](https://github.com/apple/ml-sigmoid-attention/blob/main/attention_simulator/src/attention_simulator/layers/flash_sigmoid_attention.py#L107) · ml-sigmoid-attention `flash_sigmoid_attention.py#L107` |
| **24B 单纯形投影** · Sparsemax | 将打分投影到概率单纯形，低于阈值的候选权重为零。所链接的是权重映射函数，应用到注意力时应沿键轴执行。 | [`SparsemaxFunction`](https://github.com/deep-spin/entmax/blob/master/entmax/activations.py#L145) · entmax `activations.py#L145` |
| **24C 稀疏概率映射** · 1.5-entmax | 用正部平方产生可含精确零的概率向量，阈值确保总和为 1。同样属于可嵌入注意力的归一化函数，未假定骨干默认采用。 | [`Entmax15Function`](https://github.com/deep-spin/entmax/blob/master/entmax/activations.py#L169) · entmax `activations.py#L169` |
| **24D 硬选择与直通梯度** · Hard Softmax | 前向仅保留最大分量对应的位置，反向沿软分布传梯度。GroupViT 的组分配可用此路径，训练还可引入 Gumbel 噪声。 | [`hard_softmax`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/groupvit/modeling_groupvit.py#L53) · transformers `modeling_groupvit.py#L53` |

相关阅读包括 [Sigmoid Attention](https://arxiv.org/abs/2409.04431)。


## [25 用特征映射或状态代替逐对读取](pages/25-linear.excalidraw)

S 代表内容状态。每步查询可以直接读取状态，具体更新律决定模型保留了什么。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **25A 非负特征映射** · Sana linear attention | 先算 KᵀV，再用查询点乘键的总和作分母，并设下限。固定头维时开销随长度线性增长，权重核与 Softmax 不同。 | [`SanaLinearAttention.forward`](../../python/sglang/multimodal_gen/runtime/models/dits/sana.py#L346) · SGLang `sana.py#L346` |
| **25B 随机特征近似** · Performer FAVOR+ | 用随机特征内积近似指数点积核，再交换矩阵乘法次序。画的是 Softmax 核近似分支，精度随随机投影和特征数变化。 | [`FastAttention`](https://github.com/lucidrains/performer-pytorch/blob/main/performer_pytorch/performer_pytorch.py#L221) · performer-pytorch `performer_pytorch.py#L221` |
| **25C 带遗忘门的线性层** · GLA | 门控制各部分历史的保留比例，可按块或循环执行。状态累积键值关联，固定状态大小不等于保留原始完整 KV。 | [`GatedLinearAttention`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gla.py#L29) · flash-linear-attention `gla.py#L29` |
| **25D 门控增量更新** · Gated DeltaNet | 先用当前键预测值，只按步长 β 写入真实值与预测值之差。Qwen3.5 的递归参考路径可逐行核对衰减、修正与读取。 | [`torch_recurrent_gated_delta_rule`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L428) · transformers `modeling_qwen3_5.py#L428` |

延伸源码包括 [`Qwen3_5GatedDeltaNet`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L494) · transformers `modeling_qwen3_5.py#L494`、[`torch_chunk_gated_delta_rule`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L291) · transformers `modeling_qwen3_5.py#L291`。

相关阅读包括 [Gated Delta Networks](https://arxiv.org/abs/2412.06464)、[Qwen3.5 模型说明](https://huggingface.co/docs/transformers/v5.14.0/model_doc/qwen3_5)。


## [26 低秩近似与内容分桶](pages/26-approx.excalidraw)

前两种缩小矩阵的中间维度，后两种按内容给查询选择候选。它们都可能改变输出。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **26A 序列低秩投影** · Linformer | 在序列轴把键和值从 N 投影到 k，再与所有查询交互。投影混合原位置，因果任务需特别处理未来泄漏。 | [`LinformerSelfAttention`](https://github.com/lucidrains/linformer/blob/master/linformer/linformer.py#L66) · linformer `linformer.py#L66` |
| **26B 地标近似** · Nyströmformer | 用少量地标连接长序列两端，中间的小矩阵使用近似伪逆。地标数控制开销，代码还允许添加卷积残差。 | [`NystromAttention`](https://github.com/lucidrains/nystrom-attention/blob/main/nystrom_attention/nystrom_attention.py#L32) · nystrom-attention `nystrom_attention.py#L32` |
| **26C 局部敏感哈希** · Reformer LSH | 把相近向量送入相同或相邻候选桶，再做局部注意力。多轮哈希结果按归一化信息合并。小图只表示候选稀疏性。 | [`LSHAttention`](https://github.com/lucidrains/reformer-pytorch/blob/master/reformer_pytorch/reformer_pytorch.py#L180) · reformer-pytorch `reformer_pytorch.py#L180` |
| **26D 聚类路由** · Routing Transformer | 按与中心的相似度为每个簇收集固定数量的候选。聚类在特征空间进行，分组不要求原位置连续。 | [`KmeansAttention`](https://github.com/lucidrains/routing-transformer/blob/master/routing_transformer/routing_transformer.py#L362) · routing-transformer `routing_transformer.py#L362` |

相关阅读包括 [Nyströmformer](https://arxiv.org/abs/2102.03902)。


## [27 混合层和压缩历史](pages/27-hybrid.excalidraw)

注意区分按层选择一种算子、同层融合多个分支，以及为滑窗补充压缩记忆。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **27A 交替线性与全注意力** · Qwen3.5 hybrid | 每个解码层根据 layer_type 使用两种机制中的一种。全注意力层保留显式长程读取，线性层维护递推状态。 | [`Qwen3_5DecoderLayer`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L851) · transformers `modeling_qwen3_5.py#L851` |
| **27B 原生稀疏三分支** · NSA | 压缩分支还提供原块选择信号，局部分支保留近处细节。图据独立参考实现。三个分支的划分属于模型设计。 | [`SparseAttention`](https://github.com/lucidrains/native-sparse-attention-pytorch/blob/main/native_sparse_attention_pytorch/native_sparse_attention.py#L188) · native-sparse-attention-pytorch `native_sparse_attention.py#L188` |
| **27C 高压缩历史** · DeepSeek V4 HCA | 窗口外的远程信息通过高压缩记忆提供，已完成块才可见。通用语言骨干案例，压缩记忆与局部项的因果边界分别处理。 | [`DeepseekV4HCACompressor`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/deepseek_v4/modeling_deepseek_v4.py#L358) · transformers `modeling_deepseek_v4.py#L358` |
| **27D 索引压缩历史** · DeepSeek V4 CSA | 索引器按查询给压缩条目打分，只开放被选中的历史项。可查同文件的 DeepseekV4Indexer，索引空间与内容维度分开。 | [`DeepseekV4CSACompressor`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/deepseek_v4/modeling_deepseek_v4.py#L585) · transformers `modeling_deepseek_v4.py#L585` |

延伸源码包括 [`DeepseekV4Attention`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/deepseek_v4/modeling_deepseek_v4.py#L751) · transformers `modeling_deepseek_v4.py#L751`、[`DeepseekV4Indexer`](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/deepseek_v4/modeling_deepseek_v4.py#L458) · transformers `modeling_deepseek_v4.py#L458`。

相关阅读包括 [NSA](https://arxiv.org/abs/2502.11089)、[Qwen3.5 模型说明](https://huggingface.co/docs/transformers/v5.14.0/model_doc/qwen3_5)。


## [28 固定时空结构的稀疏读取](pages/28-tiles.excalidraw)

图中的小格代表候选块关系。示意图用于比较拓扑，窗口半径、边界和锚点以实际实现为准。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **28A 滑动瓦片窗口** · STA | 把局部可见范围对齐到计算块，便于整块处理。实现支持按头设置窗口，也有与完整窗口做误差比较的路径。 | [`SlidingTileAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sliding_tile_attn.py#L93) · SGLang `sliding_tile_attn.py#L93` |
| **28B 网格块窗口** · Magi2 grid | 以网格坐标判断两块是否相邻，另行处理填充与边界。图示为窄窗例子。块内词元的排列要匹配掩码索引。 | [`build_mask_mod`](../../python/sglang/multimodal_gen/runtime/models/dits/magi2_refiner.py#L387) · SGLang `magi2_refiner.py#L387` |
| **28C 径向稀疏** · Radial attention | 距离不同的帧对采用不同的带宽，远处减少空间候选。在 Wan 路径还能保留首帧。图示只编码稀疏形态。 | [`gen_log_mask_shrinked`](../../../faceswap/lightx2v/common/ops/attn/radial_attn.py#L65) · LightX2V `radial_attn.py#L65` |
| **28D 邻近块加锚点** · Neighborhood + sink | 按帧距和块位置确定邻域，再加入始终可见的开头块。这里的锚点含真实 K/V，和 02B 的额外归一化项不同。 | [`generate_nbhd_mask`](../../../faceswap/lightx2v/common/ops/attn/nbhd_attn.py#L20) · LightX2V `nbhd_attn.py#L20` |

延伸源码包括 [`window_mask_frames`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/hybrid_window_attn_h3.py#L63) · SGLang `hybrid_window_attn_h3.py#L63`。

相关阅读包括 [STA](https://arxiv.org/abs/2502.04507)。


## [29 根据视频内容和头选择候选](pages/29-routing.excalidraw)

从选择时空模式，到打分筛块、聚类重排。小图只示意路由结果，实际掩码随层和输入改变。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **29A 时空头分类** · Sparse VideoGen | 用采样结果为注意力头选择更匹配的时空稀疏模式。模式选择作用在头上，空间头与时间头读取的区域不同。 | [`SvgAttnWeight`](../../../faceswap/lightx2v/common/ops/attn/svg_attn.py#L184) · LightX2V `svg_attn.py#L184` |
| **29B 语义重排** · Sparse VideoGen 2 | 先把语义相近的位置放在一起，再按簇对选择计算区域。重排本身可逆，限制簇间连接会改变全量注意力结果。 | [`SparseVideoGen2AttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sparse_video_gen_2_attn.py#L160) · SGLang `sparse_video_gen_2_attn.py#L160` |
| **29C 低分辨率预判** · Draft attention | 在低分辨率上估计连接，随后映射回原始空间索引。该路径还保留首帧和同帧区域，避免完全依赖预测结果。 | [`DraftAttnWeight`](../../../faceswap/lightx2v/common/ops/attn/draft_attn.py#L36) · LightX2V `draft_attn.py#L36` |
| **29D 视频块混合** · vMoBA | 按照层编号轮换分块布局和 Top-k 预算，传入视频路由内核。图示三种配置分支，具体执行只选择当前层对应的一种。 | [`VMOBAAttentionImpl.forward`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/vmoba.py#L162) · SGLang `vmoba.py#L162` |

延伸源码包括 [`Svg2AttnWeight`](../../../faceswap/lightx2v/common/ops/attn/svg2_attn.py#L120) · LightX2V `svg2_attn.py#L120`。

相关阅读包括 [Sparse VideoGen 2](https://arxiv.org/abs/2505.18875)。


## [30 视频稀疏与线性补偿](pages/30-sparse.excalidraw)

比较普通视频、混合段布局、窗口外线性分支和可学习稀疏补偿。它们的权重需求不同。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **30A 视频稀疏注意力** · VSA | 用块级信息选择部分视频块，细粒度读取与压缩结果合并。本页源码对应 VSA。VSA2 的细粒度路由见第 39 页。 | [`VideoSparseAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/video_sparse_attn.py#L224) · SGLang `video_sparse_attn.py#L224` |
| **30B 混合段视频稀疏** · VSA for H3 | 非视频查询保持稠密，视频查询对视频块筛选，前缀策略可配。压缩门取决于权重。普通 H3 与带蒸馏门的版本行为不同。 | [`VideoSparseAttentionH3Impl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/video_sparse_attn_h3.py#L580) · SGLang `video_sparse_attn_h3.py#L580` |
| **30C 窗口与补集** · VDN-H3 hybrid | 局部帧窗与全局锚点走 Softmax，窗口补集由线性分支覆盖。需要配套结构和权重。换脸末层裁查询的语义另见 H3 专页。 | [`MiniMaxH3VDNHybridAttention`](../../python/sglang/multimodal_gen/runtime/models/dits/minimax_h3_vdn_attention.py#L69) · SGLang `minimax_h3_vdn_attention.py#L69` |
| **30D 稀疏线性融合** · SLA | 重要块走细粒度注意力，线性支路提供额外的全局信息。线性分支需要配套参数，不能假设抵消了每个被省略的键。 | [`SparseLinearAttentionImpl.forward`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sparse_linear_attn.py#L153) · SGLang `sparse_linear_attn.py#L153` |

延伸源码包括 [`_region_tile_lists`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/video_sparse_attn_h3.py#L312) · SGLang `video_sparse_attn_h3.py#L312`、[`HybridWindowAttentionH3Impl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/hybrid_window_attn_h3.py#L299) · SGLang `hybrid_window_attn_h3.py#L299`、[`SageSparseLinearAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sparse_linear_attn.py#L318) · SGLang `sparse_linear_attn.py#L318`。

相关阅读包括 [VSA](https://arxiv.org/abs/2505.13389)、[VSA2](https://arxiv.org/abs/2609.32882)。


## [31 从块级估计到执行计划](pages/31-block.excalidraw)

路由负责决定读什么，稀疏内核负责执行所选块。两部分都要纳入质量和耗时评估。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **31A 自适应块稀疏** · Block sparse | 把估计结果编码成块掩码和计数表，减少需要访问的块对。保留率和估计器的成本都会影响最终速度。 | [`BlockSparseAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/block_sparse_attn.py#L128) · SGLang `block_sparse_attn.py#L128` |
| **31B 子块路由** · SubBlock | 在每个计算块内先做多份小摘要，再决定保留哪些大块。打分粒度和执行粒度不同，子块数会影响路由开销。 | [`SubBlockRouter`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/subblock_sparse/router.py#L184) · SGLang `router.py#L184` |
| **31C 立方块路由** · Cube sparse | 从池化特征生成语义候选，转换为物理 KV 块位置。预算可以随去噪步变化，保留率为 1 时有稠密路径。 | [`cube_sparse_attention`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/cube_sparse_attn/backend.py#L221) · SGLang `backend.py#L221` |
| **31D 重排与池化筛选** · RainFusion | 用 Top-k 的末位分数作阈值，选出达到阈值的候选块。同分块可能使实际数量超过 k，必须看最终掩码。 | [`RainFusionAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/rain_fusion_attn.py#L88) · SGLang `rain_fusion_attn.py#L88` |

延伸源码包括 [`SubBlockSparseAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/subblock_sparse_attn.py#L497) · SGLang `subblock_sparse_attn.py#L497`、[`SolAttnImpl._run_sol_attn_thd`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sol_attn.py#L202) · SGLang `sol_attn.py#L202`。


## [32 视觉词元数量和权重](pages/32-pyramid.excalidraw)

看查询长度有没有改变，局部卷积、池化、可学习选点和词元合并怎样与注意力配合。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **32A 类别查询** · Class attention | 类别词元作为单一查询，图块词元沿原路径保留。与 07D 的探针相比，CLS 已在输入序列内，也参与 KV。 | [`ClassAttention`](https://github.com/facebookresearch/xcit/blob/main/xcit.py#L144) · xcit `xcit.py#L144` |
| **32B 多尺度池化** · MViT pooling | MViT 对查询、键值分别选池化步幅，查询步幅影响输出尺寸。与 13D 仅压缩 KV 的路径对照，可在阶段交界处降采样。 | [`MultiScaleAttention`](https://github.com/facebookresearch/SlowFast/blob/main/slowfast/models/attention.py#L150) · SlowFast `attention.py#L150` |
| **32C 可学习词元选择** · TokenLearner | 每张空间权重图汇聚出一个词元，数量由配置指定。V1.1 使用 Softmax，原版对选择图用 sigmoid。 | [`TokenLearnerModuleV11`](https://github.com/google-research/scenic/blob/main/scenic/projects/token_learner/model.py#L127) · scenic `model.py#L127` |
| **32D 按合并规模校正** · ToMe proportional | 合并后的词元代表多个原位置，按规模给键分数增加偏置。需启用比例校正且有有效 size，词元合并发生在外层。 | [`ToMeAttention`](https://github.com/facebookresearch/ToMe/blob/main/tome/patch/timm.py#L59) · ToMe `timm.py#L59` |


## [33 图像编辑与生成时控制](pages/33-control.excalidraw)

改变注意力分数、替换权重或扰动某个分支，会改变生成轨迹。图中描述控制点。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **33A 交叉权重干预** · Prompt-to-Prompt | 编辑控制器可依据词对齐与时间表替换或重加权注意力图。此处定位注入控制器的钩子，具体策略取决于传入的控制器。 | [`register_attention_control`](https://github.com/google/prompt-to-prompt/blob/main/ptp_utils.py#L173) · prompt-to-prompt `ptp_utils.py#L173` |
| **33B 扰动注意力引导** · PAG | 扰动样本在指定层以恒等连接代替位置间混合。两路预测的组合由采样管线完成，图中只展示层内处理。 | [`PAGIdentitySelfAttnProcessor2_0`](https://github.com/huggingface/diffusers/blob/v0.41.0/src/diffusers/models/attention_processor.py#L5043) · diffusers `attention_processor.py#L5043` |
| **33C 联合注意力加图像提示** · FLUX IP-Adapter | 主干执行联合注意力，同时用图像侧查询独立读取提示图。与 09B 对照，主干已是联合序列，两路增量需对齐图像行。 | [`FluxIPAdapterAttnProcessor`](https://github.com/huggingface/diffusers/blob/v0.41.0/src/diffusers/models/transformers/transformer_flux.py#L145) · diffusers `transformer_flux.py#L145` |
| **33D 同帧参考约束** · FlexAttention | LightX2V 用索引函数构造可见性，另对指定键区间加分。mask_mod 决定能否访问，score_mod 改变允许区域内的分数。 | [`FlexAttnWeight`](../../../faceswap/lightx2v/common/ops/attn/flex_attn.py#L80) · LightX2V `flex_attn.py#L80` |

延伸源码包括 [`_score_mod_impl`](../../../faceswap/lightx2v/common/ops/attn/flex_attn.py#L18) · LightX2V `flex_attn.py#L18`、[`_mask_mod`](../../../faceswap/lightx2v/common/ops/attn/flex_attn.py#L28) · LightX2V `flex_attn.py#L28`。

相关阅读包括 [Prompt-to-Prompt](https://arxiv.org/abs/2208.01626)。


## [34 稠密注意力怎样执行](pages/34-kernel.excalidraw)

本页关注调用接口、显存读写和存储布局。固定输入、掩码与精度时，可用小张量逐行比对。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **34A 统一调用接口** · PyTorch SDPA | SGLang 封装负责输入布局、后端上下文以及必要的填充。接口名无法单独确定实际运行的内核，需结合设备和配置。 | [`SDPAImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sdpa.py#L141) · SGLang `sdpa.py#L141` |
| **34B 在线分块归一** · FlashAttention | 每读一块就更新最大值、指数和与加权值，无需存整张分数图。原始算法保留所有合法配对。浮点归约顺序可带来数值差。 | [`_fwd_kernel`](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_triton.py#L66) · flash-attention `flash_attn_triton.py#L66` |
| **34C 变长打包** · Varlen attention | 累计长度标记每个样本的边界，Q 与 KV 可使用不同分段长度。相邻样本不能跨界读取，混合模态内部能否互见由分段决定。 | [`FlashAttentionImpl.forward_varlen`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/flash_attn.py#L562) · SGLang `flash_attn.py#L562` |
| **34D 分页缓存读取** · Paged KV | 逻辑连续的历史可分散在物理页中，内核通过页表定位。这个 LightX2V 入口用于单词元解码，缓存需跨步存活。 | [`PagedFlashAttn3Weight.apply_decode`](../../../faceswap/lightx2v/common/ops/attn/paged_flash_attn.py#L125) · LightX2V `paged_flash_attn.py#L125` |

延伸源码包括 [`LocalAttention`](../../python/sglang/multimodal_gen/runtime/layers/attention/layer.py#L731) · SGLang `layer.py#L731`、[`FlashAttention2Impl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/flash_attn_2.py#L38) · SGLang `flash_attn_2.py#L38`。

相关阅读包括 [FlashAttention](https://arxiv.org/abs/2205.14135)、[PagedAttention](https://arxiv.org/abs/2309.06180)。


## [35 低精度与运行时近似](pages/35-precision.excalidraw)

区分改变乘法精度与减少访问的块数。两类优化都需要结合任务测误差。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **35A 量化注意力** · SageAttention | 根据后端分支对操作数做量化，量化粒度和累加方式随实现变化。稠密 Sage 路径也可能产生数值差异，须单独验证成片质量。 | [`SageAttentionImpl.forward`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sage_attn.py#L87) · SGLang `sage_attn.py#L87` |
| **35B 每头 FP8** · FP8 Flash SM120 | 特定设备与形状走此路径，其他情况可回退到 cuDNN SDPA。稠密计算仍保留配对，输入量化带来额外误差。 | [`FP8FlashAttentionSM120Impl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/fp8_fa_sm120_attn.py#L102) · SGLang `fp8_fa_sm120_attn.py#L102` |
| **35C 量化加筛块** · SpargeAttention | 调用 meansim_topk 内核，预算影响保留的候选块。同时涉及稀疏与精度变化，建议对两项分别做消融测试。 | [`SpargeAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sparge_attn.py#L69) · SGLang `sparge_attn.py#L69` |
| **35D 运行时跳过** · Skip Softmax | 封装把阈值传入 TRT-LLM 变长注意力实现，按配置启用近似。实际跳过规则位于底层内核。仅凭调用处不能推断跳过比例。 | [`run_skip_softmax`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/skip_softmax.py#L102) · SGLang `skip_softmax.py#L102` |

延伸源码包括 [`SageAttention3Impl.forward`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sage_attn3.py#L51) · SGLang `sage_attn3.py#L51`。


## [36 多卡怎样计算同一张注意力图](pages/36-parallel.excalidraw)

保持完整配对时，围绕查询行、键值块或头分工。通信顺序和缓冲区需求各不相同。

| 图号和机制 | 关键计算 | 源码入口 |
| --- | --- | --- |
| **36A 序列换头** · Ulysses SP | H3 换脸的 SP 路径把不同位置的同组头集中到一张卡。每个头看全体键，完成后反向交换。SP4 示例每卡 14 个头。 | [`Exchange.attend`](../../python/sglang/multimodal_gen/runtime/faceswap/parallel_exchange.py#L185) · SGLang `parallel_exchange.py#L185` |
| **36B 环形注意力** · Ring attention | 查询留在本卡，依次接收远端键值并合并各块结果。按分块对数归一化常数加权，不能对各卡结果直接算术平均。 | [`RingAttnWeight._apply_ring_pipeline`](../../../faceswap/lightx2v/common/ops/attn/ring_attn.py#L207) · LightX2V `ring_attn.py#L207` |
| **36C 二维序列并行** · USP | 组合 Ulysses 与 Ring 两种通信，可根据设备拓扑划分组。该封装还支持 KV gather 路径，实际策略由运行时选择。 | [`USPAttention`](../../python/sglang/multimodal_gen/runtime/layers/attention/layer.py#L875) · SGLang `layer.py#L875` |
| **36D 按头切权重** · Tensor parallel | QKV 投影按输出头切分，输出投影按输入通道切分后归约。H3 的归约见 Exchange.reduce。分片改变累加次序。 | [`shard`](../../python/sglang/multimodal_gen/runtime/faceswap/parallel_weights.py#L64) · SGLang `parallel_weights.py#L64` |

延伸源码包括 [`USPAttention._forward_with_kv_gather`](../../python/sglang/multimodal_gen/runtime/layers/attention/layer.py#L1998) · SGLang `layer.py#L1998`、[`Exchange.reduce`](../../python/sglang/multimodal_gen/runtime/faceswap/parallel_exchange.py#L44) · SGLang `parallel_exchange.py#L44`、[`_merge_attention_blocks`](../../../faceswap/lightx2v/common/ops/attn/ring_attn.py#L18) · LightX2V `ring_attn.py#L18`。


## [37 MiniMax H3 换脸如何保留全部条件](pages/37-faceswap-h3.excalidraw)

LightX2V ref2av  ·  单卡 full 命中末层优化  ·  90 帧、1024 × 576 的已有示例  ·  每头配对数

按下方顺序查布局构造、旋转、连续后缀守卫、截取 Q 与目标行计算。未命中条件时使用全量查询。

延伸源码包括 [`build_ref2av_packed_sequence`](../../../faceswap/lightx2v/models/networks/minimax_h3/packing_ref2av.py#L210) · LightX2V `packing_ref2av.py#L210`、[`QKRotary.apply`](../../python/sglang/multimodal_gen/runtime/faceswap/qk_rope.py#L74) · SGLang `qk_rope.py#L74`、[`_target_start`](../../python/sglang/multimodal_gen/runtime/faceswap/invariants.py#L46) · SGLang `invariants.py#L46`、[`_packed_suffix`](../../python/sglang/multimodal_gen/runtime/faceswap/invariants.py#L61) · SGLang `invariants.py#L61`、[`_RequestState.attention`](../../python/sglang/multimodal_gen/runtime/faceswap/invariants.py#L273) · SGLang `invariants.py#L273`、[`_infer_block`](../../python/sglang/multimodal_gen/runtime/faceswap/modulation.py#L139) · SGLang `modulation.py#L139`。

相关阅读包括 [本地换脸无损优化记录](../add_new_mode/add_faceswap/LOSSLESS.md)。


## [38 同一个查询，为什么会得到 5 或 12](pages/38-softmax-example.excalidraw)

固定一个图像查询，两个文本键和一个图像键的打分全为 0。V 为标量，省略输出投影、门和残差。

零分数下，单次归一权重均为 1/3，分支内分别为 (1/2, 1/2) 和 (1)。数值仅用于对照分母。

延伸源码包括 [`JointAttnProcessor2_0`](https://github.com/huggingface/diffusers/blob/v0.41.0/src/diffusers/models/attention_processor.py#L1422) · diffusers `attention_processor.py#L1422`、[`IPAttnProcessor`](https://github.com/tencent-ailab/IP-Adapter/blob/main/ip_adapter/attention_processor.py#L82) · IP-Adapter `attention_processor.py#L82`、[`WanI2VCrossAttention.forward`](../../python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L369) · SGLang `wanvideo.py#L369`。

相关阅读包括 [IP-Adapter](https://arxiv.org/abs/2308.06721)、[MM-DiT](https://arxiv.org/abs/2403.03206)。


## [39 从固定预算到按查询分配预算](pages/39-vsa-routing.excalidraw)

对照源码与论文中的路由粒度。色块仅示意保留的 KV，分数和数量均为教学例子。

本地入口计算普通 VSA 与 H3 的块预算。VSA2 一侧仅据论文绘制，未关联本地实现。另附 SVG2 的聚类入口，以区分两条路线。

延伸源码包括 [`_compute_cur_topk`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/video_sparse_attn.py#L167) · SGLang `video_sparse_attn.py#L167`、[`_compute_topk`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/video_sparse_attn_h3.py#L307) · SGLang `video_sparse_attn_h3.py#L307`、[`SparseVideoGen2AttentionImpl.kmeans_clustering`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sparse_video_gen_2_attn.py#L260) · SGLang `sparse_video_gen_2_attn.py#L260`。

相关阅读包括 [VSA](https://arxiv.org/abs/2505.13389)、[VSA2](https://arxiv.org/abs/2609.32882)、[Sparse VideoGen 2](https://arxiv.org/abs/2505.18875)。


## [40 SGLang  ·  30 个注意力后端枚举项](pages/40-backends.excalidraw)

按 AttentionBackendEnum 的声明顺序排列。右侧给出代表实现或用途，实际设备路由还要看平台和配置。

查看[全部枚举项和实现类](LOCAL.md)。

延伸源码包括 [`AttentionBackendEnum`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L28) · SGLang `interface.py#L28`、[`AttentionBackendEnum.is_sparse`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L64) · SGLang `interface.py#L64`。

