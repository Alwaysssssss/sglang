# CLIP ViT-H/14 · 每个窗口的视觉条件

VAE 提供逐位置的 LQ 视频 latent。CLIP 额外看一张图，把窗口起点的低清内容编码成 257 个视觉 token，供每层 DiT 的图像交叉注意力读取。同一窗口里的三次速度预测共享这些 token，换窗时随起点更新。[取图与窗口条件](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L197) · [CLIP 特征提取](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py#L426)

![CLIP ViT-H/14 视觉编码器](clip.svg)

## CLIP ViT 残差连接与取层

![CLIP ViT 残差连接与取层](clip_layers.svg)

## 哪一帧进入视觉编码器

读帧阶段先将 LQ 转成 `[1,3,T,H_g,W_g]` 的 RGB 浮点张量。它已按输出尺寸插值、按生成尺寸补边。对每个 latent 组 `j`，`encode_lq` 取组内第一帧，并裁去右侧和底部补边，得到 `clip_frames[j] = px[:,:,0,:H_out,:W_out]`。做窗口条件时，以**窗口起始 latent 下标**查这张图。即使已有 HQ 历史前缀，CLIP 仍读缓存的原 LQ 图像。[预处理](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py#L663) · [保存和选择首帧](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L197)

在固定的 9-latent 窗口、2-latent 历史下，窗口起点为 0、7、14……。流的组 0 单独包含第 0 帧，组 `j≥1` 的第一帧是 `4j−3`。121 帧的五个窗口依次选源帧 **0、25、53、81、109**（从 0 计数）。例如第二窗开始向文件新增第 33 帧，此窗的视觉条件却来自第 25 帧；第 25 帧属于该窗前缀覆盖的第一个 LQ 组。[帧组与窗口公式](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py#L446)

## 从首帧到 257 个 token

| 变换 | 单视频张量 | 细节 |
| --- | --- | --- |
| 转 PIL | `[1,3,H_out,W_out]` → 一张 RGB 图 | clamp 到 `[-1,1]`，执行 `round((x+1)×127.5)` 转 uint8，换 HWC 顺序，在 CPU 上创建 PIL 图像。 |
| `CLIPImageProcessor` | `[1,3,224,224]` FP32 | RGB，bicubic 定尺寸缩放到 224×224，中心裁剪关闭。按 1/255 缩放，再逐通道减均值、除标准差。即使原始长宽比不同，也得到方形图。 |
| Patch embedding | `[1,1280,16,16]` → `[1,257,1280]` | 核和步长均为 14 的二维卷积得到 256 个 patch。前置一个可学习 class token，加位置嵌入，进入预归一化层。 |
| ViT 编码 | `[1,257,1280]` FP32 | 32 个 block。每个 block 含 LayerNorm、多头自注意力（16 头×80 维）及残差，再经 LayerNorm、MLP（1280→5120→1280，GELU）及残差。 |
| 选择隐藏层 | `[1,257,1280]` BF16 | 调用完整 `CLIPVisionModel(..., output_hidden_states=True)`，取 `hidden_states[-2]`（第 31 个 block 的输出），含 class token 与全部 256 个 patch token，再转成 DiT 的 BF16。 |
| DiT 图像投影 | `[1,257,5120]` | `WanImageEmbedding` 做 FP32 LayerNorm 归一化、GELU 前馈投影、FP32 LayerNorm 归一化。teacher 配置的 `pos_embed_seq_len=null`，沿用 257 个位置。 |

该 processor 的 RGB 均值是 `[0.48145466, 0.4578275, 0.40821073]`，标准差是 `[0.26862954, 0.26130258, 0.27577711]`。权重来自 `model_path/image_encoder/model.safetensors`。磁盘头记录 BF16，加载器显式选择 FP32 运行视觉模型。checkpoint 带有 1024 维 `visual_projection`，pipeline 实例化的是 `CLIPVisionModel`，条件直接取隐藏状态，完整保留 patch 序列。[处理器配置](</afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers/image_processor/preprocessor_config.json>) · [CLIP 权重配置](</afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers/image_encoder/config.json>) · [加载器](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py#L765) · [Transformers 4.57.3 CLIP 实现](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/clip/modeling_clip.py)

## 视觉条件如何进入采样

`RequestState.condition` 把视觉投影放在前，缓存的文本投影放在后，沿 token 轴拼成 `[1,257+512,5120]`。每个 DiT block 的 `_cross_kv` 按末尾固定 512 项拆出文本，对图像单独做 K/V 投影。来自视频 patch 的同一组 Q 分别查询图像和文本，各自计算注意力，两路输出相加，再做输出投影。CLIP 的 257 项视觉提示通过这一路进入 DiT；逐位置的 LQ、历史前缀和 mask 则通过 36 通道视频输入进入。[视觉投影](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L297) · [图文交叉注意力](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L73) · [条件与采样调用](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L211)

整图解码模式 `vae_stream_tiling="none"` 中，Condition 先将 FP32 图像编码器放到 GPU，在本窗提取特征后把权重移回 CPU，为 VAE 解码留显存。`"decode"` 模式沿用初始的 GPU 驻留方式。两种模式都只在每窗 Condition 调用 CLIP 一次。[窗口驻留逻辑](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L224)
