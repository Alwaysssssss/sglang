# MiniMax-H3-Image-Highspeed · 托管的高速图像生成与编辑

`MiniMax-H3-Image-Highspeed` 是 MiniMax 图像生成和编辑 API 的独立模型 ID。两个端点均接受它，并沿用标准版相同的参数和限制。官方权重目录列出 H3-Image 与可选 Image-PE，未列出独立 Highspeed checkpoint。这里能核实的是请求进入服务、扩写分流和结果返回的架构；线上具体主干、层数、步数、精度和加速方法未公开。[文生图 API][gen] · [编辑 API][edit] · [官方模型列表][zoo]

## 服务接口详图

[![图像扩写、生成和编辑接口](architecture/18-image-services.svg)](architecture/18-image-services.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| 图像扩写、生成和编辑接口 | [SVG](architecture/18-image-services.svg) | [Excalidraw](architecture/18-image-services.excalidraw) |

## 服务架构与数据流

![MiniMax-H3-Image-Highspeed · 托管的高速图像生成与编辑的架构图](figures/minimax-h3-image-highspeed.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    T["文生图，prompt 与尺寸要求"] --> A["POST /v1/images/generations"]
    I["编辑，指令与 1–16 张参考图"] --> B["POST /v1/images/edits"]
    A --> C{"开启文生图扩写？"}
    C -->|"默认开启"| E["服务端增强提示词"]
    C -->|"关闭时显式给定尺寸或比例"| S["生成用描述及目标画幅"]
    B --> F["结合参考图增强编辑指令"]
    E --> S
    S --> M["托管模型 MiniMax-H3-Image-Highspeed"]
    F --> M
    I -->|"有序参考素材"| M
    M --> O["每张结果的图像、尺寸或错误"]
    O --> U["同步 JSON，URL 或 Base64"]
    O --> V["可选 SSE，按完成顺序给出 URL"]
```

</details>

图中模型框表示平台承诺的服务边界。部署公开六步模型所取得的耗时和张量形状，不能用来确定该服务的步数或显存。[官方发布说明][blog] · [开放权重模型的具体架构](minimax-h3-image.md)

## 输入、画幅与输出

| 项目 | Highspeed 可核实的行为 |
| --- | --- |
| 文生图 | JSON，必填 `model`、非空 `prompt`，最多 32,000 个 Unicode 字符。默认开启提示增强；关闭时需显式给定宽高或比例，服务描述可读约前 4096 tokens |
| 编辑 | 有序 1–16 张参考图和文字指令。端点接受 JSON 图像列表或 multipart 表单。编辑请求始终执行提示增强 |
| 目标画幅 | 显式 `size=WIDTHxHEIGHT`，或使用 `size=auto` 搭配 `area` 和 `aspect_ratio`。显式尺寸允许面积 655,360–20,000,000 像素、宽高比 1∶3 至 3∶1 |
| 输出规模 | `n` 默认 1，支持 1–10。可选 PNG、JPEG、WebP。URL 为默认返回格式。Base64 受总像素数约束，流式只返回 URL |
| 结果 | 普通响应的 `data[]` 可含实际尺寸、图像 URL 或 Base64、扩写提示词，也可含单图错误；记录 `request_id` 和 `usage` 能将响应与任务对应起来 |

`area=1K/2K/4K` 设的是约 1024²/2048²/4096² 的目标像素面积。例如 2K、16∶9 的文档样例输出 2720×1536；模型选择仍由相同的 `model` 字段决定。[图像生成参数与示例][gen] · [参考图及返回规范][edit]

## 跟踪一条请求

向 MiniMax 全球 API 的 `POST /v1/images/generations` 发送下列 JSON，走默认文本增强后生成一张 2K 面积的横图。同步返回时，从 `data[0].url` 获取结果并读取 `data[0].size` 确认实际尺寸。[文生图接口][gen]

```json
{
  "model": "MiniMax-H3-Image-Highspeed",
  "prompt": "傍晚的小站，一列绿皮火车停在雨后的站台旁。",
  "aspect_ratio": "16:9",
  "area": "2K",
  "n": 1,
  "response_format": "url"
}
```

若独立调用托管扩写端点 `POST /v1/h3_image_context_ir`，该端点只接受标准 ID `MiniMax-H3-Image`；Highspeed 是生成和编辑端点上的选项。两种生成端点登记的图像模型标识是标准版和 Highspeed，公开枚举未列 `Ultra`。这项核查基于官方 API，未调用付费接口或测量延迟。[独立扩写接口][ir] · [文生图模型枚举][gen]


<a id="operators"></a>

## 已披露的推理操作

图像 Highspeed 接收文生图或带 1–16 张图的编辑请求，支持设置尺寸与输出数量。发布接口定义了图像响应，未公布步数、PDD 头或 VAE 通道数。 [生成契约][gen] · [编辑契约][edit]

[返回 H3 模型索引](README.md)

[gen]: https://platform.minimax.io/docs/api-reference/image-generation-h3-generations
[edit]: https://platform.minimax.io/docs/api-reference/image-generation-h3-edits
[ir]: https://platform.minimax.io/docs/api-reference/image-generation-h3-context-ir
[blog]: https://www.minimax.io/blog/minimax-h3-image
[zoo]: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/README.md
