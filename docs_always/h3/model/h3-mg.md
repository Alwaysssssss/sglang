# MiniMax-H3-MG · MachGen 托管的 H3

`MiniMax-H3-MG` 在 MiniMax V2 中选择 MachGen 的 H3 推理服务，目标分辨率包括 **768P 和 2K**。MiniMax 家族目录说明 MachGen 托管原始 H3 权重并提供快速预览与自定义 LoRA 等能力。MG 因此首先标识服务提供方；可查的接口决定了从哪个平台能调用哪些能力。[MiniMax 家族目录][family] · [MiniMax V2 模型定义][api] · [MachGen 模型说明][provider]

## 服务接口详图

[![Max、Max-Turbo、NC 与 MG 提供方接口](architecture/17-partner-video.svg)](architecture/17-partner-video.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| Max、Max-Turbo、NC 与 MG 提供方接口 | [SVG](architecture/17-partner-video.svg) | [Excalidraw](architecture/17-partner-video.excalidraw) |

## 推理流程

![MiniMax-H3-MG · MachGen 托管的 H3的架构图](figures/h3-mg.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    T["文本指令，及可选首尾帧或多模态参考"] --> A["MiniMax V2 创建 MG 生成任务"]
    A --> D["选择目标画幅和 4–15 秒时长"]
    D --> R{"目标分辨率"}
    R -->|"768P"| M["MachGen 托管的 H3 服务"]
    R -->|"2K"| M
    M --> O["请求分辨率的视频，可附音轨"]
    A --> I["返回 task_id"]
    I --> Q["MiniMax V2 查状态"]
    O --> Q
    Q --> U["succeeded 后下载 task.content.url"]
```

</details>

图中的 2K 是可直接指定的**交付规格**。MachGen 另行披露了对已有 768p 视频执行独立升采样的接口。其自有接口可单独观察到两阶段交接；公开资料没有为每一条 V2 MG 的 2K 请求指定同一套内部采样器或升采样算子。[MiniMax 创建契约][api] · [MachGen 的 H3 及升采样说明][details]

## 输入与输出

- **纯文本。** 至少一个非空 `text` 条目，以明确比例发起生成。标准 V2 请求的目标是整数 4–15 秒，`resolution` 在该 ID 下取 `768P` 或 `2K`。[V2 输入说明][api]
- **首尾帧。** 图像条目用 `first_frame` 或 `last_frame` 标记，输入图像决定画幅；关键帧和通用参考角色属于两种不同的生成方式。[V2 输入说明][api]
- **参考模式。** 文字与有角色的参考图片、视频、音频共同提交。参考模式可以用 `ratio=adaptive` 或明确宽高比。成功时查询返回视频 URL、实际画幅等元信息；`generate_audio` 默认开启。[V2 输入与输出][api] · [查询结果][query]

例如文生 2K 的最小请求如下，提交到 `POST /v2/video_generation`。首个响应提供 `task_id`，最终视频 URL 需要用该 ID 获取。[生成示例][api] · [结果示例][query]

```json
{
  "model": "MiniMax-H3-MG",
  "content": [{"type": "text", "text": "全景拍摄林间的溪流，镜头缓慢向前，保留流水与鸟鸣。"}],
  "resolution": "2K",
  "duration": 6,
  "ratio": "16:9"
}
```

## 两个平台如何称呼同一个服务

直接调用 MachGen 时，平台使用 `POST /api/v0/generate`，模型名写 `MiniMax-H3`，通过 `task_type` 和 `video_config` 表达任务与尺寸。其文档还给出独立的 `task_type=UPSCALE`，上传符合规格的 768p 视频后，以 `height=1440` 请求 2K，保留片长与声音。自定义 LoRA 则在 MachGen 创建和确认 adapter 后，作为其本地 API 的 `adapter` 字段传入。MiniMax V2 的公开 MG schema 没有该字段；其 480P 路由也未向 MG 开放。部署选型时，精确到入口和字段才可复现请求。[MachGen H3 API][details] · [MachGen LoRA 协议][lora] · [MiniMax 支持矩阵][api]


<a id="operators"></a>

## 已披露的推理操作

MachGen 提供 H3 托管与可选 LoRA 能力，V2 可请求 768P 或 2K 视频。各入口允许设置的参数见本页；服务未披露每个请求的 LoRA 目标层、秩或 2K 采样网格。 [提供方说明][provider] · [LoRA 说明][lora]

[返回 H3 模型索引](README.md)

[family]: https://www.minimax.io/h3-family
[api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-create
[query]: https://platform.minimax.io/docs/api-reference/video-generation-v2-query
[provider]: https://www.machgen.ai/models/minimax/minimax-h3
[details]: https://www.machgen.ai/docs/rest_api/models/h3
[lora]: https://www.machgen.ai/docs/rest_api/custom-loras
