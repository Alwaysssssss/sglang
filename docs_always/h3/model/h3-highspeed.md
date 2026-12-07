# MiniMax-H3-Highspeed：托管高速音视频模型

视频 V2 接口用独立 ID `MiniMax-H3-Highspeed` 选择此模型。官方定位是兼顾生成质量与周转速度，提供 480P、768P 两种输出，时长 4–15 秒。公开资料能够确认任务路由和交付规格，网络层数、权重与采样步数没有在接口契约中披露。[模型规格][create-api] · [H3 家族][family]

## 服务接口详图

[![视频扩写、高速生成与官方 2K 再生成](architecture/16-video-services.svg)](architecture/16-video-services.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| 视频扩写、高速生成与官方 2K 再生成 | [SVG](architecture/16-video-services.svg) | [Excalidraw](architecture/16-video-services.excalidraw) |

## 服务架构图

![MiniMax-H3-Highspeed：托管高速音视频模型的架构图](figures/h3-highspeed.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    T["文本：明确画幅"] --> R["创建 V2 生成任务，选择 Highspeed"]
    K["关键帧模式：首帧、尾帧或两者"] --> R
    M["通用参考模式：图、视频或声音"] --> R
    R --> G["托管高速生成，4 至 15 秒，480P 或 768P"]
    G --> J["查询任务状态"]
    J --> O["成功后下载视频，可带声音"]
```

</details>

## 请求与返回

三条输入支路都需要非空文本。纯文本提供具体比例，如 16:9；首尾帧任务用 `first_frame`／`last_frame` 绑定图片；通用参考按 `reference_image`、`reference_video`、`reference_audio` 指向素材。全参考场景允许使用自适应画幅，实际比例看查询结果。上述关键帧和通用参考两组按云端契约分别使用。[视频输入规格][create-api]

例如希望快速检查“铃声响起时人物转头”的镜头，可以保留用于正式视频的主体图和铃声，提交 5 秒、768P 的参考任务。用 `POST /v2/video_generation` 创建，取 `task_id`，轮询 `GET /v2/query/video_generation/{task_id}` 至成功，再从默认嵌套响应中读取 `task.content.url`。可用 `generate_audio` 指定是否输出声音。复现时记录模型 ID、分辨率、原始素材及返回时长；“高速”这个产品名本身无法确定实际前向次数。[生成][create-api] · [查询][query-api]

公开再生成接口的 `model` 枚举为 `MiniMax-H3`。要研究可检查的 50 步本地轨迹，使用[官方 Base 权重](h3-base.md)对应的模型分区；Highspeed 的云端性能和生成轨迹需独立测量。[再生成规格][regen-api] · [Base 分区][flindex]


<a id="operators"></a>

## 已披露的推理操作

Highspeed 公开输入为文字及可选关键帧或多模态参考，输出为 4–15 秒的 480P/768P 视频；生成请求可控制是否带声音。实际去噪步数、数值精度和编解码算子未公开。 [视频生成契约][create-api]

[返回 H3 模型索引](README.md)

[create-api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-create
[family]: https://www.minimax.io/h3-family
[flindex]: https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/model_index.json
[query-api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-query
[regen-api]: https://platform.minimax.io/docs/api-reference/video-generation-v2-regeneration
