# MiniMax-H3-NC · Nunchux AI 的 H3 Fast

MiniMax 通过 `MiniMax-H3-NC` 提供 Nunchux AI 的快速 H3 路线，面向预览、交互创作和快速迭代。家族目录将该方案称为 **MiniMax-H3-Fast (Radical Speed)**。从 MiniMax V2 可提交文本、首尾帧或多模态参考，获取 **4–15 秒、480P 或 768P** 的视频。[家族目录][family] · [V2 服务契约][api]

## 服务接口详图

[![Max、Max-Turbo、NC 与 MG 提供方接口](architecture/17-partner-video.svg)](architecture/17-partner-video.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| Max、Max-Turbo、NC 与 MG 提供方接口 | [SVG](architecture/17-partner-video.svg) | [Excalidraw](architecture/17-partner-video.excalidraw) |

## 推理流程

![MiniMax-H3-NC · Nunchux AI 的 H3 Fast的架构图](figures/h3-nc.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    C["文本或图片、视频、音频参考"] --> A["MiniMax V2 创建 H3-NC 任务"]
    A --> R{"请求类型"}
    R -->|"纯文本或多模态参考"| D["显式指定画幅"]
    R -->|"首帧或尾帧"| E["由图像决定画幅"]
    D --> P["Nunchux H3 Fast 托管推理"]
    E --> P
    P --> O["480P 或 768P 视频，按请求附音轨"]
    A --> I["task_id"]
    I --> Q["轮询任务状态"]
    O --> Q
    Q --> U["读取成功任务的成片 URL"]
```

</details>

**输入中容易漏掉的是参考模式的画幅。** MiniMax 的通用参考模式默认允许自适应，而 NC 的参考模式要求具体 `ratio`，如 `9:16`。纯文本同样需明确比例。使用首尾帧时以图片决定画幅；按 V2 规则，关键帧角色与 `reference_image`、`reference_video`、`reference_audio` 角色互斥。`generate_audio` 默认开启，值为 false 时交付静音视频。[画幅规则和模型选项][api]

## 一次有参考图的预览

下例中的 URL 是占位符。换成服务可读的素材后，数字“第一张”可指向唯一的参考图；图片作为身份和风格参考，目标构图由明确的竖屏画幅决定。结果通过 `GET /v2/query/video_generation/{task_id}` 查询，成功后从 `task.content.url` 读取。[MiniMax 创建接口][api] · [查询接口][query]

```json
{
  "model": "MiniMax-H3-NC",
  "content": [
    {"type": "text", "text": "沿用第一张参考图里风筝的颜色，让风筝在傍晚的海滩上缓慢升起。"},
    {"type": "image_url", "role": "reference_image", "image_url": {"url": "https://example.com/kite.png"}}
  ],
  "resolution": "480P",
  "duration": 4,
  "ratio": "9:16"
}
```

## 哪些加速细节有证据

Nunchux 自有参考视频 API 的示例使用 `nunchux-minimax-h3-fast-ref2va`、`tier=radical_speed`，并允许指定自己的提示扩展模式。MiniMax V2 通过 NC 这一标识选择路线，调用方使用 V2 的 `content`、`duration`、`ratio` 字段。[Nunchux 参考模式接口][provider] · [MiniMax 参数定义][api]

Nunchux 的 MI355X 实验联合优化模型与引擎，并报告自定义低精度内核。在 **8 张 MI355X、1344×768、124 帧**的实验中，公开计时为 **1.33 秒**，计入文本编码、DiT 去噪和音视频 VAE 解码，最后写入 MP4 的时间被排除。文章中的“50 个 Euler 步、BF16、AITER 稠密注意力”是其 SGLang **对照组**配置。NC 线上每次调用的 GPU 数、精度与步数没有随 V2 任务公开，用户端计时还会包含排队与交付；本页引用的值来自供应方实验。[Nunchux 测量方法与配置][bench]


<a id="operators"></a>

## 已披露的推理操作

NC 提供方报告了在 MI355X 上联合优化模型与自定义低精度内核。实验的对照组配置与线上 NC 的逐层算子清单是两个范围；服务响应中没有逐步精度或内核列表。 [提供方实验][bench] · [模型契约][api]

[返回 H3 模型索引](README.md)

[family]: https://www.minimax.io/h3-family
[api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-create
[query]: https://platform.minimax.io/docs/api-reference/video-generation-v2-query
[provider]: https://www.nunchux.ai/modelverse/nunchux/minimax-h3-fast/ref2v?view=api
[bench]: https://www.nunchux.ai/blog/video-generation-on-amd-mi355x
