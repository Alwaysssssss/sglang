# H3-Image-Context-IR：图像生成与编辑的托管扩写服务

独立入口 `POST /v1/h3_image_context_ir` 接收 `model=MiniMax-H3-Image`，在一次同步响应内返回扩写文本，供人预览和修改。相同的扩写能力也在云端图像生成与编辑中使用。这里的图描述服务公开的数据依赖；本地可用的[图像 PE 权重](minimax-h3-image-pe.md)另有模板和 JSON 输出协议。[官方图像 Context-IR 接口][image-ir]

## 服务接口详图

[![图像扩写、生成和编辑接口](architecture/18-image-services.svg)](architecture/18-image-services.svg)

| 详图 | 图片 | 可编辑源文件 |
|---|---|---|
| 图像扩写、生成和编辑接口 | [SVG](architecture/18-image-services.svg) | [Excalidraw](architecture/18-image-services.excalidraw) |

## 架构图

![H3-Image-Context-IR：图像生成与编辑的托管扩写服务的架构图](figures/image-context-ir.svg)

<details>
<summary>展开 Mermaid 版本</summary>

```mermaid
flowchart TD
    T["prompt"] --> P["根据有无 images 选择扩写任务"]
    I["可选：1 至 16 张有序参考图"] --> P
    P --> G["纯文本：解释主体、构图、光照"]
    P --> E["图片编辑：结合原图与编辑指令"]
    G --> R["同步响应：revised_prompt 与可选 aspect_ratio"]
    E --> R
    R --> D["生成图像，或带原图发起编辑"]
```

</details>

## 和图像生成器的交接

- **文生图。** 提交 prompt，省略 `images`。可以先读取和修改 `revised_prompt`，再传给文生图端点，并设置 `disable_prompt_enhanced=true` 避免重复扩写。响应的比例建议和用户实际选定的输出尺寸分别记录。
- **编辑。** 提交同一条指令及有序原图。`size`、`aspect_ratio` 可为扩写提供编辑画布信息；明确给出宽高时遵循接口对其余尺寸字段的互斥规则。云端图像编辑本身总会执行扩写，独立接口适合查看系统如何理解编辑要求。
- **返回值。** 默认获取 `revised_prompt`，仅在扩写器决定画幅时返回 `aspect_ratio`。响应另有 `request_id` 和用量。该端点只接受标准图像模型 ID，不需要轮询视频任务的状态接口。[字段和分支说明][image-ir]

例如两图编辑“把图一的杯子换成图二的，保留图一的光照”，应检查扩写文本是否分别保留了替换对象和光照来源，再用相同的图片顺序发起编辑。托管接口未说明具体各层权重，不能借由字段名推定与开源 PE 的逐 token 输出一致。[本地图像生成器](minimax-h3-image.md) · [官方扩写契约][image-ir]


<a id="operators"></a>

## 已披露的推理操作

图像扩写接受 prompt 与可选的 1–16 张图，输出 revised_prompt 和可选的 aspect_ratio。该服务的内部模型 ID、算子权重与采样参数未随响应披露。 [图像扩写契约][image-ir]

[返回 H3 模型索引](README.md)

[image-ir]: https://platform.minimax.io/docs/api-reference/image-generation-h3-context-ir
