# H3-Regenerate-2K：利用原始上下文重画 768p 草稿

这一步接收符合 H3 768P 输出规范的成片，将草稿中的构图和运动与原始上下文一起交给 H3，生成 2K 结果。原图上的小字可能在草稿中只剩一小片纹理，重画时原图仍能提供字形依据。这里画的是 MiniMax 官方托管阶段，公开证据到模型用途、条件关系和 API 为止。[官方说明][overview] · [再生成接口][regen-api]

## 服务接口详图

[![视频扩写、高速生成与官方 2K 再生成](architecture/16-video-services.svg)](architecture/16-video-services.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| 视频扩写、高速生成与官方 2K 再生成 | [SVG](architecture/16-video-services.svg) | [Excalidraw](architecture/16-video-services.excalidraw) |

## 架构图

![H3-Regenerate-2K：利用原始上下文重画 768p 草稿的架构图](figures/regenerate-2k.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    B["本地 Base 的合规 768P 草稿"] --> CV["content：base_video"]
    P["扩写提示词与对应原始素材"] --> CV
    ID["既有云端 768P 成功任务"] --> SID["source_task_id"]
    CV --> R["H3-Regenerate-2K：带上下文的高分辨率再生成"]
    SID --> R
    R --> J["返回再生成任务 ID"]
    J --> Q["查询成功 → task.content.url"]
    Q --> O["2K 成片"]
```

</details>

## 两条输入路径如何选择

| 草稿从哪里来 | 请求的关键字段 | 应保留的信息 |
|---|---|---|
| SGLang 本地 Base | `content[]` 内放 `type=video_url`、`role=base_video` 的草稿，连同扩写词及任务对应的素材提交 | 首尾帧任务保留原图，参考任务保留原始图／视频／音频。官方样例可用视频 Data URL 或可访问 URL |
| 已成功的 MiniMax 云端生成任务 | `source_task_id` 指向原 768P 任务，`model=MiniMax-H3`、`resolution=2K` | 该模式要求白名单、本账号、7 天内仍可查询的成功任务。来源 ID 与新返回的再生成 ID 各有用途 |

客户端两种入口择一使用。创建端点为 `POST /v2/video_regeneration`，后续查询同一套云端任务服务。以源任务 ID 调用时，省略 `generate_audio` 会继承来源设定，原任务关闭音轨则再生成仍为静音。查询成功后记录返回 URL、分辨率与时长。[API 规则][regen-api] · [首帧提交样例][regen-script] · [全参考提交样例][ref-regen-script]

## 和本地技术实现的交界

可复核的交接点是**封装后的 768p MP4 与原始上下文**。用于生成草稿的 24 通道 latent、两组 sigma 和 AdaLN cache 都属于 Base 本地运行。官方资料未发布托管 2K 的内部权重、噪声起点、精确步数或音轨重建算法。需要对比两次结果时，先固定同一草稿文件、同一份扩写词和同一组原始素材，再比较 2K 文件的小字、身份、运动与声音。NVlabs 另有公开的[初版](open-regenerate-2k.md)和 [IC 版](open-regenerate-2k-ic.md)，两者提供可检查的本地精炼结构。[官方再生成说明][overview] · [NVlabs 项目][nv]


<a id="operators"></a>

## 已披露的推理操作

托管 2K 接收合规 768P 草稿及上下文，或接收来源任务 ID，输出 2K 成片。内部放大器、DiT 和步数未公开。可逐算子核查的独立 NVlabs 实现见[开放精炼器](open-regenerate-2k.md#operators)。 [官方再生成接口][regen-api]

[返回 H3 模型索引](README.md)

[nv]: https://nvlabs.github.io/Sana/Open-H3-Regenerate-2K/
[overview]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/README.md#full-2k-workflow
[ref-regen-script]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/scripts/readme/full-2k-ref2va-reference-2k-result-by-directly-calling-open-platform-api.sh
[regen-api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-regeneration
[regen-script]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/scripts/readme/full-2k-i2va-h3-regenerate-2k.sh
