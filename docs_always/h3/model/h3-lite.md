# MiniMax-H3-Lite：托管轻量音视频模型

`MiniMax-H3-Lite` 是 MiniMax 视频 V2 的轻量档。用户可用文本、首尾关键帧或多模态参考生成 4–15 秒的 480P／768P 视频。它有独立的线上模型 ID；内部参数量、编码器选择、是否量化及蒸馏步数均未随公开请求协议给出。[官方模型枚举][create-api] · [产品定位][family]

## 服务接口详图

[![视频扩写、高速生成与官方 2K 再生成](architecture/16-video-services.svg)](architecture/16-video-services.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| 视频扩写、高速生成与官方 2K 再生成 | [SVG](architecture/16-video-services.svg) | [Excalidraw](architecture/16-video-services.excalidraw) |

## 服务架构图

![MiniMax-H3-Lite：托管轻量音视频模型的架构图](figures/h3-lite.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    U["非空 prompt 与所选素材"] --> T["确定模式与画幅"]
    T --> K["关键帧：按首帧或尾帧角色提交"]
    T --> R["文本或全参考：显式指定具体比例"]
    K --> L["托管 Lite 生成，480P 或 768P"]
    R --> L
    L --> J["任务 ID → 查询状态"]
    J --> O["视频 URL、时长、实际比例"]
```

</details>

## 画幅是接入中的关键差异

纯文本必须指定具体比例。**Lite 的通用参考任务也需给出具体比例**，例如竖屏 9:16；将普通 H3 的参考请求原样保留 `adaptive` 会违反该模型的约束。关键帧模式仍按首／尾帧协议组装，画幅规则以接口对该模式的说明为准。可在发送前核对目标时长、分辨率和参考角色，避免任务在进入生成前被拒绝。[比例与素材规则][create-api]

例如检查竖屏角色设计时，可提交一段简短 prompt、一张 `role=reference_image` 的人物图、`ratio=9:16`、`duration=4`、`resolution=480P`。若要固定第一帧构图，改为 `first_frame` 并使用关键帧模式。Lite 的图只表示输入与服务交接；从请求中无法推出参考图在服务内部使用哪一种分辨率编码。[模型输入与输出][create-api]

提交和下载遵循异步协议。创建返回 `task_id`；成功后默认响应中的 `task.content.url` 给出产物，`task.ratio` 和 `task.duration` 可用于核验返回画幅与时长。`generate_audio=false` 可请求静音。对比 Lite 与另一档模型的质量时，应保存相同 prompt、素材、显式比例和输出规格。[查询协议][query-api] · [声音控制][create-api]


<a id="operators"></a>

## 已披露的推理操作

Lite 参考模式使用显式画幅，接收文字与可选素材，输出 480P/768P 视频。接口未给出缩减了哪些层、使用的量化算子或每步中间张量。 [模型输入与输出][create-api]

[返回 H3 模型索引](README.md)

[create-api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-create
[family]: https://www.minimax.io/h3-family
[query-api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-query
