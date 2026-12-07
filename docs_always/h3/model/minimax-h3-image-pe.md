# MiniMax-H3-Image-PE · 图像提示词扩写模型

输入“雨后的小站，傍晚”，这个 27B 模型可以补充构图、材质、光照等信息，并建议画幅。其输出是可交给图像生成器的文本与比例。MiniMax 为文生图扩写发布了独立的 NVFP4 权重；同仓还给出图像编辑的扩写模板与多模态消息组装方法，供开发者选择视觉语言模型执行。[PE 模型卡][card] · [图像生成器](minimax-h3-image.md)

## 分层结构详图

[按前向顺序查算子、形状与参数](#operators)

[![Image-PE 的混合注意力与结构化扩写](architecture/13-image-pe.svg)](architecture/13-image-pe.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| Image-PE 的混合注意力与结构化扩写 | [SVG](architecture/13-image-pe.svg) | [Excalidraw](architecture/13-image-pe.excalidraw) |
| 图像扩写、生成和编辑接口 | [SVG](architecture/18-image-services.svg) | [Excalidraw](architecture/18-image-services.excalidraw) |

## 从创作意图到图像条件

![MiniMax-H3-Image-PE · 图像提示词扩写模型的架构图](figures/minimax-h3-image-pe.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    T["文生图指令"] --> M["组合系统提示与 T2I 任务模板"]
    M --> E["Tokenizer 与聊天模板"]
    E --> Q["PE 文本主干，64 层混合注意力"]
    Q --> L["生成下一个 token，XGrammar 约束最终 JSON"]
    L -->|"继续生成"| Q
    L --> C["expanded_caption 与 aspect_ratio"]
    R["编辑指令与有序参考图"] --> V["编辑模板、图片编号与各图宽高比"]
    V --> X["可处理交错图文的视觉语言模型"]
    X --> P["expanded_caption 与 target_aspect_ratio"]
    C --> A["按用户指定或建议比例选取目标尺寸"]
    P --> A
    A --> G["图像生成器；编辑时还传原始参考图"]
```

</details>

上图左侧为 T2I 专用权重的官方调用方法。右侧为编辑模板公开的消息协议。模型卡还给出了 Modular Diffusers 在同一环境驱动两条任务路径的用法；在编辑路径中使用哪个兼容 VLM，是部署时的选择。[模型卡及示例][card] · [编辑任务模板][edit]

## 结构与发布配置

| 项目 | 已公开值 | 与输出的关系 |
| --- | --- | --- |
| 权重来源和模型类型 | 官方说明基于 Qwen3.8-27B 微调。配置兼容类名为 `Qwen3_5ForConditionalGeneration` | 以自回归方式输出文本 token |
| 文本主干 | 64 层，隐藏宽 5120，FFN 宽 17408。每四层为 3 个 linear attention 和 1 个 full attention，共 48 和 16 层 | 全注意力配置 24 个 query 头、4 个 KV 头、head dim 256 |
| 模型中的视觉塔 | 27 层，宽 1152，16 头，空间 patch 16、merge 2，输出维 5120 | 供多模态模型消费图像；纯文本扩写的示例仅输入系统文本与用户文本 |
| 量化 | ModelOpt NVFP4，group size 16，配置列有排除模块，模型声明的 dtype 为 BF16 | 下载规模约 17.9 GB，运行内存随环境和缓存配置变化 |
| 最终输出 | 文生图 schema 两个必填字段，禁用额外字段；画幅为枚举 | 调用方可稳定解析 JSON，显式指定画幅时以用户值为准 |

这里的 27B 模型做指令扩写。图像生成阶段另载 H3 的 Qwen3-VL 文本编码器，负责将最终描述与视觉参考编码成 DiT 条件。两者的权重、输入协议和用途各有记录。[PE 配置][config] · [T2I 请求参数及 schema][params] · [图像模型发布索引][image]

## 一次 T2I 扩写如何交接

1. 从权重仓库读取 `prompt/t2i/task_prompt.txt`，通过 `.format(user_query)` 填入原请求；读取 `system_prompt.txt`，分别组成 user 和 system 消息，按 system 在前的顺序发到 `POST /v1/chat/completions`。[官方示例客户端][client]
2. MiniMax 的本地服务配方指定 `--model-type llm`、`--served-model-name MiniMax-H3-Image-PE`、`--reasoning-parser qwen3`、`--grammar-backend xgrammar` 和 `--constrained-json-disable-any-whitespace`。发布请求默认 `temperature=1.0`、`top_p=0.95`、`top_k=20`、`max_tokens=4096`；这个预算含思考和最终回答。解析器将最终回答放入 `message.content`。[部署说明][card] · [请求配置][params]
3. 解析 `choices[0].message.content` 的 JSON 字符串，取得 `expanded_caption` 与 `aspect_ratio`。默认 T2I schema 可给出 `1:1`、`5:4`、`4:3`、`3:2`、`16:9`、`21:9`、`4:5`、`3:4`、`2:3`、`9:16`。例如返回 `3:2` 后，可将其映射为图像服务的 `size="5024x3360"` 并把长描述传为 `prompt`；当用户已指定尺寸时采用其尺寸。[请求 schema][params] · [图像尺寸表][sizes]
4. 对于“把第一图的水壶替换成第二图的杯子”这样的编辑，将固定编辑模板放在一条 user 消息的开头，再依序写入参考总数、每张图编号、源宽高比和对应图片，最后放编辑指令及目标比例。编辑模板期望 `expanded_caption` 和 **`target_aspect_ratio`**，该字段名与 T2I 不同。编辑生成器仍需原图，以便保留要求保留的内容。[编辑流程与返回结构][card] · [编辑模板][edit]

### 托管 H3-Image-Context-IR

需要使用官方托管扩写时，可单独调用 `POST /v1/h3_image_context_ir`。接口名为 **H3-Image-Context-IR**，请求 `model="MiniMax-H3-Image"`。省略 `images` 走文生图，提供 1–16 张图走编辑，服务同步返回 `revised_prompt`，当服务决定比例时还返回 `aspect_ratio`。这套 HTTP 字段与本地 PE 模型的 JSON schema 不同。服务内部的具体权重及调度未披露。独立扩写后再调用云端文生图，可以将扩写结果作为 `prompt` 并关闭重复扩写；云端编辑接口总会执行扩写。[官方 Context-IR 契约][ir]

本页依据发布配置、模板和客户端静态核对。采样产生的具体描述依赖输入和解码参数，本次未运行模型。


<a id="operators"></a>

## 推理算子与张量


此表对应已发布的 Image-PE 文生图扩写权重。L 是输入或生成前缀长度，V 是词表宽。配置中的视觉塔可处理图文输入，官方纯文本扩写示例只运行文本主干。

### 从提示到结构化文本

| 算子 | 功能或计算 | 输入 | 输出 | 权重、超参数或运行参数 | 在本模型中的作用 |
|---|---|---|---|---|---|
| Embedding 与视觉 patch/merge | 文本按 ID 查表；启用视觉输入时，把像素块投影、在空间合并后对接语言宽度 | token IDs；可选图像 | [L,5120] 的语言输入 | 词表 V=248320；视觉塔 patch 2×16×16，宽 1152、27 层、16 头、merge 2×2 | 为自回归扩写提供可读的用户要求和可选视觉条件。 |
| GatedDeltaNet：投影、因果卷积和状态更新 | 生成 Q/K/V 与门控，对 QKV 作短因果卷积，按 token 更新状态并读出，门控归一化后回投 | [L,5120]、历史卷积与递推状态 | 每位置 48×128 个值，经回投得到 [L,5120] | 每四层的前三层使用本支路，共 48 层；K 16 头×128、V 48 头×128；卷积核 4 | 在这些层用递推状态传递过去的描述，支持逐 token 续写。 |
| GQA、partial RoPE 与输出门控 | Q/K 逐头归一化、部分旋转，KV 缓存供因果注意力读取；门控后投影 | [L,5120]、位置与 KV 历史 | [L,5120] | 每组第 4 层使用，共 16 层；Q 24 头、KV 4 头、head_dim 256；旋转比例 .25 即 64 维 | 周期性地直接读取历史 token，补充线性注意力层的状态信息。 |
| RMSNorm、门控 MLP 与残差 | 归一化后分两路投影，SiLU(gate)×up，经 down 投影回加 | [L,5120] | 同形 | eps=1e−6；中间宽 17408；发布 NVFP4 对所列目标线性层采用 group_size=16，配置保留排除项 | 逐位置完成非线性变换；量化参数说明权重与激活的存储或计算方式。 |
| lm_head、约束采样与循环 | 投影到词表；按解码设置从允许 token 中选取一个后追加至前缀 | 末位置 hidden [5120]、当前 schema 与前缀 | logits [248320] → 新 token，最终得到 JSON 文本 | 示例 temperature=1、top_p=.95、top_k=20、max_tokens=4096，XGrammar 约束最终 JSON | 输出 expanded_caption 和 aspect_ratio，再由生成器选择画布和图像条件。 |

[PE 发布配置][config] · [请求与结构约束][params] · [同架构的 GatedDeltaNet 与全注意力实现](../../../python/sglang/srt/models/qwen3_5.py)

[返回 H3 模型索引](README.md)

[card]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE/blob/35603d4b63949afa12cb098227fffefedf081afa/README.md
[config]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE/blob/35603d4b63949afa12cb098227fffefedf081afa/config.json
[params]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE/blob/35603d4b63949afa12cb098227fffefedf081afa/prompt/t2i/request_params.json
[edit]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE/blob/35603d4b63949afa12cb098227fffefedf081afa/prompt/edit/task_prompt.txt
[client]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE/blob/35603d4b63949afa12cb098227fffefedf081afa/scripts/expand_prompt.py
[image]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/model_index.json
[sizes]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/README.md
[ir]: https://platform.minimax.io/docs/api-reference/image-generation-h3-context-ir
