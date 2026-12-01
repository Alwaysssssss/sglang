# Wan2.1-I2V-14B-720P-Diffusers 逐文件清单

根目录为 `/afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers`。本地递归统计到 **48 个普通文件，共 90,104,324,403 字节（90.104 GB，83.916 GiB）**，含隐藏文件。大小采用文件逻辑长度。

## 目录与 VSR 加载关系

| 目录 | 文件数 | 字节 | 用途 |
| --- | ---: | ---: | --- |
| `.` | 5 | 23,228 | 发布说明与下载元数据 |
| `assets` | 9 | 6,494,734 | 文档插图 |
| `examples` | 1 | 250,628 | 演示输入 |
| `text_encoder` | 7 | 22,723,695,074 | VSR 启动时编码固定提示词 |
| `tokenizer` | 4 | 21,454,609 | VSR 启动时将提示词转为 token ID |
| `image_processor` | 1 | 478 | VSR 每窗预处理 CLIP 输入 |
| `image_encoder` | 2 | 1,264,218,342 | VSR 每窗编码一张 LQ 图 |
| `vae` | 2 | 507,592,616 | VSR 逐组编码、逐窗解码 |
| `scheduler` | 1 | 751 | 原版 I2V 采样调度配置 |
| `transformer` | 16 | 65,580,593,943 | 原版 I2V 的去噪主干 |

VSR 从此目录加载 UMT5、CLIP、VAE 和配套预处理文件。DiT 来自外部 SR teacher，并在启动时合入 student LoRA。下表中的分片层号从 0 开始，一层的权重可以跨分片。分片统计来自公开发布索引，其字节长度与本地两个索引分别一致。本地文件权限允许读取目录项和大小，未对文件正文做逐字节校验。[VSR 加载代码](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py) · [官方文本索引](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P-Diffusers/blob/main/text_encoder/model.safetensors.index.json) · [官方 DiT 索引](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P-Diffusers/blob/main/transformer/diffusion_pytorch_model.safetensors.index.json)

## 根目录

| 相对路径 | 字节 | 文件作用 |
| --- | ---: | --- |
| `.msc` | 4,311 | ModelScope 本地下载缓存的文件记录，供客户端判断哪些文件已缓存。 |
| `.mv` | 36 | ModelScope 本地快照的版本记录，供下载客户端识别版本。 |
| `README.md` | 18,242 | 模型卡，介绍 Wan 系列、I2V 用法、架构和评测，并引用配图。 |
| `configuration.json` | 72 | ModelScope 发布元数据。公开同名文件声明 PyTorch 框架、image-to-video 任务及 allow_remote 标记。 |
| `model_index.json` | 567 | Diffusers 的 pipeline 装配清单。声明 WanImageToVideoPipeline 以及各组件的库和类名，供 from_pretrained 从根目录组装原版 I2V。 |

## assets

| 相对路径 | 字节 | 文件作用 |
| --- | ---: | --- |
| `assets/comp_effic.png` | 1,793,594 | 模型计算效率的比较图。 |
| `assets/data_for_diff_stage.jpg` | 528,268 | 不同训练阶段的数据选择或分布示意图。 |
| `assets/i2v_res.png` | 891,681 | 图生视频（I2V）结果对比图。 |
| `assets/logo.png` | 56,322 | Wan 项目标志。 |
| `assets/t2v_res.jpg` | 301,030 | 文生视频（T2V）结果图。 |
| `assets/vben_1.3b_vs_sota.png` | 515,765 | 1.3B 模型与其他模型的 VBench 评测比较。 |
| `assets/vben_vs_sota.png` | 1,552,119 | Wan 与其他模型的 VBench 评测比较。 |
| `assets/video_dit_arch.jpg` | 643,369 | 视频扩散 Transformer 的架构示意图。 |
| `assets/video_vae_res.jpg` | 212,586 | 视频 VAE 的结果对比图。 |

## examples

| 相对路径 | 字节 | 文件作用 |
| --- | ---: | --- |
| `examples/i2v_input.JPG` | 250,628 | 原版图生视频示例的输入图片，可作为起始图像测试生成流程。 |

## text_encoder

| 相对路径 | 字节 | 文件作用 |
| --- | ---: | --- |
| `text_encoder/config.json` | 854 | 定义 UMT5-XXL 编码器，包括 24 层、4096 维隐藏状态、64 个注意力头和 10240 维前馈中间层。 |
| `text_encoder/model-00001-of-00005.safetensors` | 4,972,389,712 | 11 个参数张量，涉及 block 0，另含共享词嵌入表。 |
| `text_encoder/model-00002-of-00005.safetensors` | 4,899,225,672 | 66 个参数张量，涉及 block 1–7。 |
| `text_encoder/model-00003-of-00005.safetensors` | 4,966,309,504 | 62 个参数张量，涉及 block 7–13。 |
| `text_encoder/model-00004-of-00005.safetensors` | 4,999,880,704 | 65 个参数张量，涉及 block 13–20。 |
| `text_encoder/model-00005-of-00005.safetensors` | 2,885,866,152 | 38 个参数张量，涉及 block 20–23，另含编码器最终归一化。 |
| `text_encoder/model.safetensors.index.json` | 22,476 | UMT5 的权重索引，weight_map 将参数名映射到 5 个分片，供加载器定位和还原整套编码器。 |

## tokenizer

| 相对路径 | 字节 | 文件作用 |
| --- | ---: | --- |
| `tokenizer/special_tokens_map.json` | 7,079 | 将 padding、序列结束、未知词等角色绑定到具体特殊 token，使分词器与编码器约定一致。 |
| `tokenizer/spiece.model` | 4,548,313 | SentencePiece 二进制分词模型，保存词片、分值及分词规则，可供 SentencePiece 路径使用。 |
| `tokenizer/tokenizer.json` | 16,837,459 | fast tokenizer 的序列化分词流程，包含词表与分词处理规则，供快速分词后端恢复。 |
| `tokenizer/tokenizer_config.json` | 61,758 | Transformers 分词器初始化配置，描述分词器类别、特殊 token 等设置。VSR 调用时指定截断和填充到 512 位。 |

## image_processor

| 相对路径 | 字节 | 文件作用 |
| --- | ---: | --- |
| `image_processor/preprocessor_config.json` | 478 | 定义 CLIP 输入的缩放、插值、像素范围及逐通道归一化参数，将窗口起点的低清图变成视觉编码器输入。 |

## image_encoder

| 相对路径 | 字节 | 文件作用 |
| --- | ---: | --- |
| `image_encoder/config.json` | 582 | 定义 CLIP ViT-H/14 的网络形状，包括 224 像素输入、14 像素 patch、1280 维隐藏状态与 32 个视觉 block。 |
| `image_encoder/model.safetensors` | 1,264,217,760 | CLIP 视觉网络权重，包括图像切块、位置嵌入、Transformer 和发布包的视觉投影。VSR 取第 31 个 block 的 257 个 token，再用 DiT 的图像投影。 |

## vae

| 相对路径 | 字节 | 文件作用 |
| --- | ---: | --- |
| `vae/config.json` | 724 | 定义 Wan 视频 VAE 的通道宽度、重采样层与 16 通道 latent 的逐通道均值和标准差。 |
| `vae/diffusion_pytorch_model.safetensors` | 507,591,892 | 一套权重包含 encoder、decoder、quant_conv 和 post_quant_conv。VSR 用 encoder 压缩 LQ 帧组，用 decoder 连续还原新增 SR latent。 |

## scheduler

| 相对路径 | 字节 | 文件作用 |
| --- | ---: | --- |
| `scheduler/scheduler_config.json` | 751 | 保存原版 UniPC 多步调度器的配置，用于从模型预测推进采样状态。VSR 使用 student 配方指定的三步 Euler 更新。 |

## transformer

| 相对路径 | 字节 | 文件作用 |
| --- | ---: | --- |
| `transformer/config.json` | 466 | 原版 I2V 去噪主干的构造参数，决定 patch、注意力与层宽等网络形状。VSR 从外部 SR teacher 读取自己的主干配置。 |
| `transformer/diffusion_pytorch_model-00001-of-00014.safetensors` | 4,929,161,040 | 106 个参数张量，涉及 block 0–2，另含patch 嵌入、图文及时间条件投影、输出调制表。 |
| `transformer/diffusion_pytorch_model-00002-of-00014.safetensors` | 4,951,011,392 | 101 个参数张量，涉及 block 2–5。 |
| `transformer/diffusion_pytorch_model-00003-of-00014.safetensors` | 4,951,011,392 | 101 个参数张量，涉及 block 5–8。 |
| `transformer/diffusion_pytorch_model-00004-of-00014.safetensors` | 4,951,093,744 | 105 个参数张量，涉及 block 8–11。 |
| `transformer/diffusion_pytorch_model-00005-of-00014.safetensors` | 4,846,133,208 | 99 个参数张量，涉及 block 11–14。 |
| `transformer/diffusion_pytorch_model-00006-of-00014.safetensors` | 4,846,133,208 | 99 个参数张量，涉及 block 14–17。 |
| `transformer/diffusion_pytorch_model-00007-of-00014.safetensors` | 4,846,133,208 | 99 个参数张量，涉及 block 17–20。 |
| `transformer/diffusion_pytorch_model-00008-of-00014.safetensors` | 4,846,133,208 | 99 个参数张量，涉及 block 20–23。 |
| `transformer/diffusion_pytorch_model-00009-of-00014.safetensors` | 4,846,133,208 | 99 个参数张量，涉及 block 23–26。 |
| `transformer/diffusion_pytorch_model-00010-of-00014.safetensors` | 4,846,133,208 | 99 个参数张量，涉及 block 26–29。 |
| `transformer/diffusion_pytorch_model-00011-of-00014.safetensors` | 4,846,133,208 | 99 个参数张量，涉及 block 29–32。 |
| `transformer/diffusion_pytorch_model-00012-of-00014.safetensors` | 4,846,133,208 | 99 个参数张量，涉及 block 32–35。 |
| `transformer/diffusion_pytorch_model-00013-of-00014.safetensors` | 4,846,133,208 | 99 个参数张量，涉及 block 35–38。 |
| `transformer/diffusion_pytorch_model-00014-of-00014.safetensors` | 2,182,996,112 | 39 个参数张量，涉及 block 38–39，另含速度预测输出投影。 |
| `transformer/diffusion_pytorch_model.safetensors.index.json` | 120,925 | 原版 Wan DiT 的权重索引，将参数名映射到 14 个分片，支持分片加载。 |

发布清单和缓存文件的说明可对照[官方 pipeline 配置](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P-Diffusers/blob/main/model_index.json)、[ModelScope 发布配置](https://modelscope.cn/models/Wan-AI/Wan2.1-I2V-14B-720P-Diffusers/resolve/master/configuration.json)和[ModelScope 缓存实现](https://github.com/modelscope/modelscope/blob/master/modelscope/hub/utils/caching.py)。
