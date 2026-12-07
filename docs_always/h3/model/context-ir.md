# H3-Context-IR：从素材关系到生成指令

用户往往用一句话同时指定人、动作、镜头切换和声音，还会引用“第二张图里的人”。Context-IR 负责把这类自由输入变成 Base 可以消费的文本中间表示。它是 MiniMax 托管的多阶段、多模型服务。下面画出已披露的职责与调用边界；内部各模型的名字、层数和串并行方式在官方资料中未披露。[官方架构][overview] · [服务契约][ir-api]

## 服务接口详图

[![视频扩写、高速生成与官方 2K 再生成](architecture/16-video-services.svg)](architecture/16-video-services.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| 视频扩写、高速生成与官方 2K 再生成 | [SVG](architecture/16-video-services.svg) | [Excalidraw](architecture/16-video-services.excalidraw) |

## 架构图

![H3-Context-IR：从素材关系到生成指令的架构图](figures/context-ir.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    T["指令、目标时长和画幅"] --> C["Context-IR 托管服务"]
    M["有序素材及角色：关键帧或通用参考"] --> C
    C --> P["解析主体指代、跨模态关系和时序要求"]
    P --> IR["task.content.prompt：可供生成的文本"]
    IR --> B["H3-Base 语义编码"]
    M --> B
    IR --> R["2K 再生成请求的提示词"]
    M --> R
```

</details>

## 输入和输出分别长什么样

| 项目 | 契约及用途 |
|---|---|
| 提交 | `POST /v2/h3_context_ir`；指定模型、含文本的 `content[]`、时长和适用的画幅比例 |
| 条件绑定 | 首／尾图用 `first_frame`、`last_frame`。通用参考用 `reference_image`、`reference_video`、`reference_audio`。两组按云端输入规则选用 |
| 获取结果 | 创建返回 `task_id`；用 `GET /v2/query/video_generation/{task_id}` 查询，默认嵌套响应在成功后读取 `task.content.prompt` |
| 下游消费 | 把返回字符串传入本地 Base 的 `prompt`，另外把同一批真实素材映射为 `conditions[]`，保持各自模态的编号与角色 |

官方样例中，镜头描述、环境声和配乐可以各占一段。素材编号和角色保证了“谁穿哪件衣服”“要跟随哪一段节奏”能够跨阶段传递。实际返回内容随任务变化，应把完整返回字符串作为下一阶段输入。[Context-IR 请求与响应][ir-api] · [官方三类案例][overview]

## 例子与核对位置

假设素材包括一张演员图和一段鼓点，指令为“演员听到第二声鼓后转身”。IR 应保留人物来自参考图、鼓点来自音频、转身发生在第二声之后三个关系。随后 Qwen 读扩写词和图像；音频 VAE 编码原始鼓点；二者在 DiT 才会合。若最终动作对错了拍，依次核对 IR 是否保留时间关系、参考音频是否继续传入、Base 的草稿是否已经出现偏差。若手工写好同等信息，也可以从 Base 开始运行。[Qwen 呈现实现][presentation] · [参考音频处理][ref-encode]


<a id="operators"></a>

## 已披露的推理操作

托管扩写接收文字、素材角色、画幅与时长，查询成功后从 task.content.prompt 获取文字。返回协议未披露编码器、注意力、权重或中间张量尺寸。 [Context-IR 契约][ir-api]

[返回 H3 模型索引](README.md)

[ir-api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-h3-context-ir
[overview]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/README.md#full-2k-workflow
[presentation]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/presentation.py
[ref-encode]: https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/reference_encoding.py
