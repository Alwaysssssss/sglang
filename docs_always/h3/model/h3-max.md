# MiniMax-H3-Max · fal 后训练的音视频生成模型

`MiniMax-H3-Max` 是 MiniMax 开放平台分配给 fal H3 Max 的模型 ID。fal Research 从公开 H3 权重出发，引入额外后训练数据，着重提高提示词遵循和视觉质量，并针对这些权重调整推理引擎。它保留多模态条件输入和原生同步音视频生成能力。可观察到的运行结构包括扩写策略、生成条件和任务结果；fal 未在所引资料中给出可据以重建 Max 的逐层配置、采样步数和调度表。[fal 技术发布][fal] · [MiniMax 模型目录][family] · [MiniMax V2 契约][api]

## 服务接口详图

[![Max、Max-Turbo、NC 与 MG 提供方接口](architecture/17-partner-video.svg)](architecture/17-partner-video.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| Max、Max-Turbo、NC 与 MG 提供方接口 | [SVG](architecture/17-partner-video.svg) | [Excalidraw](architecture/17-partner-video.excalidraw) |

## 推理流程

![MiniMax-H3-Max · fal 后训练的音视频生成模型的架构图](figures/h3-max.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    T["提示词，至少一个非空 text 条目"] --> M["MiniMax V2，选择 H3-Max"]
    I["可选首尾帧或参考图、视频、音频"] --> M
    M --> P{"prompt_expansion_mode"}
    P -->|"disabled"| C["生成用描述及有序素材条件"]
    P -->|"balanced 或 quality"| X["按选定策略扩写"]
    X --> C
    C --> F["fal 托管的后训练 H3 Max 与专用推理引擎"]
    F --> V["生成目标视频，按请求保留音轨"]
    M --> ID["返回 task_id"]
    ID --> Q["查询任务状态"]
    V --> Q
    Q -->|"succeeded"| O["task.content.url"]
```

</details>

## 输入与结果

| 设置 | MiniMax V2 的约束 |
| --- | --- |
| 纯文本 | `content` 仅含文本；需明确画幅，例如 `16:9` |
| 首尾帧 | 可给首帧、尾帧或二者；图像的角色为 `first_frame`、`last_frame`，服务根据输入图决定画幅 |
| 参考生成 | 可给有角色的参考图像、视频、音频；与首尾帧模式互斥。参考模式可以指明画幅或使用自适应 |
| 目标 | 480P 或 768P，整数 5–15 秒，`generate_audio` 默认 true |
| 扩写 | `extra.prompt_expansion_mode` 接受 `disabled`、`balanced`、`quality`，默认 `balanced` |

例如，用户给出“从静止长镜头切到水滴落入杯中的近景，并听见清脆一响”。`quality` 将更多工作交给托管扩写；若已有精确的逐镜头描述，`disabled` 可以直接使用。MiniMax 的请求是在 `POST /v2/video_generation` 的 JSON 中嵌入 `extra`。fal 的独立入口将同一名称的策略字段放在其自有 schema 中，此外会按端点返回 seed、扩写结果和可用计时数据。[MiniMax 参数定义][api] · [fal 文生视频 schema][fal-api]

```json
{
  "model": "MiniMax-H3-Max",
  "content": [{"type": "text", "text": "近景拍摄水滴落入陶瓷杯，水滴落下时响起清脆的一声。"}],
  "resolution": "768P",
  "duration": 5,
  "ratio": "16:9",
  "extra": {"prompt_expansion_mode": "quality"}
}
```

提交后保留平台返回的 `task_id`。查询 `GET /v2/query/video_generation/{task_id}`，待 `task.status=succeeded` 时下载 `task.content.url`。排队、提示扩写、推理和结果传输都可能影响用户等待时间；fal 接口中的 `timings.inference` 仅描述后端 DiT 去噪时间。固定提交端点很重要，因为两个平台的字段和输出结构各有定义。[MiniMax 结果协议][query] · [fal 计时字段][fal-api]


<a id="operators"></a>

## 已披露的推理操作

Max 可按 prompt_expansion_mode 扩写，再由 fal 的后训练模型生成视频。公开资料描述了扩写选项、素材与输出规格，未披露逐层 attention、FFN 和采样公式。 [提供方说明][fal] · [视频生成契约][api]

[返回 H3 模型索引](README.md)

[api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-create
[query]: https://platform.minimax.io/docs/api-reference/video-generation-v2-query
[family]: https://www.minimax.io/h3-family
[fal]: https://fal.ai/learn/devs/introducing-h3-max-by-fal
[fal-api]: https://fal.ai/models/minimax/h3-max/text-to-video/api
