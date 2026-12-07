# MiniMax-H3-Max-Turbo · fal 的高吞吐音视频生成版本

MiniMax V2 用独立 ID `MiniMax-H3-Max-Turbo` 选择 fal 的 Turbo 服务。官方将它定位为 Max 系列中更快、成本更低的版本。对调用方而言，切换到 Turbo 后仍可提交文字、首尾帧或多模态参考，并选择提示扩写强度。服务方公开了可比较的耗时与接口，尚无这些资料支持把速度差归因到特定层数、量化格式或去噪步数。[MiniMax V2][api] · [fal Turbo 文生视频][t2v] · [fal 对照测量][bench]

## 服务接口详图

[![Max、Max-Turbo、NC 与 MG 提供方接口](architecture/17-partner-video.svg)](architecture/17-partner-video.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| Max、Max-Turbo、NC 与 MG 提供方接口 | [SVG](architecture/17-partner-video.svg) | [Excalidraw](architecture/17-partner-video.excalidraw) |

## 推理流程

![MiniMax-H3-Max-Turbo · fal 的高吞吐音视频生成版本的架构图](figures/h3-max-turbo.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    I["已有脚本，或附带首尾帧、参考素材"] --> A["MiniMax V2，选择 H3-Max-Turbo"]
    A --> P["扩写策略，默认 balanced"]
    P --> G["fal Turbo 托管生成引擎"]
    R["480P 或 768P，5–15 秒，音轨选项"] --> G
    G --> V["生成视频并封装结果"]
    A --> T["返回异步 task_id"]
    T --> Q["查询同一任务"]
    V --> Q
    Q --> O["成功后获取视频 URL"]
```

</details>

## MiniMax 接口与 fal 直连的分辨率

| 入口 | 可选条件与输出 |
| --- | --- |
| MiniMax `/v2/video_generation` | 文字必填；可附首尾帧，或以 `reference_image/video/audio` 对应角色传入有序参考。时长 5–15 秒，分辨率 480P、768P。可用 `generate_audio=false` 输出静音视频 |
| fal `minimax/h3-max-turbo/reference-to-video` | 支持参考列表，并有保留跨模态顺序的 `reference_conditions` 形式。提供方提供 480P、768P，以及将原生 768P 结果做 latent refinement 的 1080P 路径。可返回 `video`、`seed`、`reference_tokens` 和提供方可用的 `timings` |

选择分辨率前先确定接入平台。通过 MiniMax V2 提交时，使用 V2 在该模型 ID 下列出的枚举；fal 直连的 1080P 属于其自有服务能力。MiniMax 的三个扩写选项放在 `extra.prompt_expansion_mode`，其中 `balanced` 是默认，`disabled` 跳过扩写，`quality` 偏向扩写质量。[MiniMax 参数表][api] · [fal 参考模式 schema][ref]

例如先检查一个快节奏镜头的方向与动作，可用下面的 V2 请求体。任务成功后由 `GET /v2/query/video_generation/{task_id}` 的 `task.content.url` 取成片。[MiniMax 生成与查询][api] · [结果示例][query]

```json
{
  "model": "MiniMax-H3-Max-Turbo",
  "content": [{"type": "text", "text": "固定机位。一辆黄色自行车从画面左边经过路口，驶向右边。"}],
  "duration": 5,
  "resolution": "480P",
  "ratio": "16:9",
  "extra": {"prompt_expansion_mode": "disabled"},
  "generate_audio": false
}
```

**怎样理解“更快”。** fal 在其 2026 年 9 月测量中，用 5 秒、768P、文生视频比较两档服务，Turbo 的 `timings.inference` 为 1.54 秒，Max 为 2.46 秒。数值反映该批请求的后端去噪时间。MiniMax 的外部请求还要经过队列与传输；该实测不能决定某个请求的完成时间。本页未在本机复测。[fal 测量口径及结果][bench]


<a id="operators"></a>

## 已披露的推理操作

Max-Turbo 的 fal 入口另有从原生 768P 结果做 latent refinement 的 1080P 路径；其内部 latent 形状、放大器卷积核与采样网格未披露。 [提供方参考生成入口][ref]

[返回 H3 模型索引](README.md)

[api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-create
[query]: https://platform.minimax.io/docs/api-reference/video-generation-v2-query
[t2v]: https://fal.ai/models/minimax/h3-max-turbo/text-to-video/api
[ref]: https://fal.ai/models/minimax/h3-max-turbo/reference-to-video/api
[bench]: https://fal.ai/minimax-h3-max
