# SAM3 应用层 HTTP 接口

## 接口概述

SAM3 服务提供图片分割和视频目标跟踪。**图片分割是同步调用**，一次请求即可取得结果。**视频跟踪是异步任务**，客户端提交时指定 `taskId`，受理后用同一个 ID 查询进度、读取产物或取消任务。

| 方法与路径 | 何时调用 | 返回结果 |
|---|---|---|
| `GET /healthz` | 调用前检查服务是否就绪 | HTTP 200 和 JSON 字符串 `"OK"` |
| `POST /imageMask` | 提交图片及目标提示 | SAM2 兼容协议返回单个目标的掩码；SAM3 协议返回目标列表、框、分数及所选格式的结果 |
| `POST /videoMask` | 提交视频、目标提示和客户端生成的 `taskId` | `code=0` 表示已受理，可开始查询；`code=2` 表示服务正忙，本次任务未入队 |
| `GET /videoMask/{taskId}` | 查询已受理的任务 | 读取 `status` 和 `progress`；成功时从 `artifacts` 取文件位置，失败或取消时从 `reason` 取原因 |
| `DELETE /videoMask/{taskId}` | 请求取消视频任务 | 返回当前状态；若为 `cancelling`，继续用 GET 查询终态 |

两个 POST 接口都通过请求体中的 `mode` 选择协议，由同一个 SAM3 服务执行推理。

- **SAM2 兼容协议**省略 `mode`。图片用框或正负点选中一个目标；视频用关键帧掩码跟踪该目标。已有掩码时可直接提交视频，只有框或点时可先调用图片接口取得掩码。[SAM2 参数与示例](#sam2-兼容接口)
- **SAM3 协议**显式传入 `mode`。用 `instance` 和 `objects` 指定一个或多个目标；用 `concept` 和 `prompt` 按文字或示例框查找同类目标。视频可直接使用这两种提示方式。[SAM3 参数与示例](#sam3-接口)

默认地址为 `http://127.0.0.1:30000`。POST 使用 UTF-8 JSON 和 `Content-Type: application/json`。以下命令在仓库根目录执行，服务端需要能读取示例素材。[部署与挂载](docker.md) · [已有 HTTP 实测记录（含完整掩码）](examples/http-results.json)

已受理的图片请求在响应头 `X-Request-Id` 返回本次执行的 `run_id`，成功和执行失败均可用它在本机查账。视频受理成功时记录已提交到数据库。校验失败、忙拒绝和重复拒绝不产生执行记录。[本地查询与重启恢复](docker.md#本地任务库)

## SAM2 兼容接口

### 图片输入与输出

`POST /imageMask` 同步分割一个目标。下列六个请求字段都必填，坐标为原图像素，原点在左上角。

| 输入字段 | 类型 | 含义与填法 |
|---|---|---|
| `kind` | 字符串 | 填 `imageMask`。 |
| `imageBase64` | 字符串 | 对完整图片文件（如 JPEG 或 PNG）的字节做 Base64 编码，直接传编码文本。 |
| `maskType` | 字符串 | 框选填 `bbox`。其他值走点选分支，点选可填 `points`。 |
| `bboxs` | 数组 | 框选时给一个扁平像素框 `[左,上,右,下]`；兼容部分 SAM2 客户端，也接受单个框的嵌套形式 `[[左,上,右,下]]`。点选时填 `[]`。 |
| `pos_points` | 点数组 | 点选时给目标内部的点，每项为 `[x,y]`。框选时填 `[]`。 |
| `neg_points` | 点数组 | 点选时给应排除的背景点，每项为 `[x,y]`。没有背景点或使用框选时填 `[]`。 |

| 输出字段 | 类型 | 含义 |
|---|---|---|
| `code` | 整数 | 0 表示成功，1 表示图片读取或分割失败。两者的 HTTP 状态都可以是 200。 |
| `msg` | 字符串 | 成功时为空串，执行失败时给出原因。请求缺少必填字段时返回 HTTP 422，校验信息在 `detail` 中。 |
| `size` | 两个整数 | 掩码的 `[高,宽]`，与原图相同。执行失败时为 `[0,0]`。 |
| `counts` | 字符串 | 压缩 COCO RLE。成功时与 `size` 配对解码，也可直接用作视频关键帧掩码。执行失败时为空串。 |

### 视频输入

`POST /videoMask` 用一帧或多帧的掩码跟踪同一个目标，输出对象 ID 固定为 0。

| 输入字段 | 类型与要求 | 含义 |
|---|---|---|
| `kind` | 字符串，必填 | 填 `videoMask`。 |
| `taskId` | 字符串，必填 | 客户端指定的任务名，查询和取消时使用同一值。服务空闲时允许复用，查询和取消总是针对最近一次受理的任务。 |
| `videoUrl` | 字符串，必填 | 原视频在对象存储 bucket 中的 key，例如 `inputs/bedroom.mp4`。 |
| `input` | 数组，必填 | 每项描述同一目标在一个关键帧上的掩码，后续关键帧用于修正跟踪。 |
| `input[].frame` | 整数，必填 | 产生该掩码的绝对帧号，从 0 开始。 |
| `input[].size` | 两个整数，必填 | 原始帧的 `[高,宽]`。 |
| `input[].counts` | 字符串，必填 | 该帧完整的压缩 COCO RLE，可直接取自图片响应。 |
| `scenes` | 整数对数组，必填 | 选择互不重叠的帧区间 `[start,end)`，含起点、排除终点，满足 `0 ≤ start < end ≤ 总帧数`。至少一段有关键帧掩码，无提示的区间输出空掩码和零框。 |
| `callbackUrl` | 字符串，可选 | 接收进度和终态的 HTTP(S) 地址。缺省使用服务端 `SGLANG_SAM3_CALLBACK_TEMPLATE`，内置模板为 `http://flowcut.mediacloud.imgo.tv/tasks/{taskId}/callback`。 |
| `storage`、`minioConfig`、`downloadTimeout` | 可选 | 分别指定存储配置、请求级连接参数和网络超时，见下表。 |

#### 对象存储参数

| 字段 | 类型和默认值 | 作用 |
|---|---|---|
| `storage` | 字符串，默认 `mos` | 未传 `minioConfig` 而需要访问存储时，`cos` 选择 `config/cos.json`，其余选择 `config/mos.json`；两者均读取 JSON 中的 `mos` 节。服务端可用 `SGLANG_SAM3_STORAGE_CONFIG_DIR` 指定配置目录。 |
| `minioConfig` | 可选对象 | 请求级 S3 兼容配置，优先于配置文件。提供该对象、使用远端媒体或 `maskUrl` 中任一条件，都会启用存储并将文件产物上传到同一 bucket。 |
| `minioConfig.endpoint` | 必填字符串 | 对象存储端点，可带端口和 http(s) 前缀。 |
| `minioConfig.bucket_name` | 必填字符串 | 下载输入和上传产物的 bucket 名。 |
| `minioConfig.access_key`、`minioConfig.secret_key` | 两个必填字符串 | 访问凭据，由有权限的应用后端提供。 |
| `minioConfig.secure` | 布尔值，默认 false | endpoint 缺省 scheme 时，true 选 HTTPS，false 选 HTTP。显式 scheme 优先。 |
| `minioConfig.region` | 字符串，默认 `us-east-1` | S3 客户端签名区域。 |
| `downloadTimeout` | 正数，默认 60 秒 | S3 客户端的单次连接、读取超时；SDK 重试和模型处理可能使任务总耗时更长。 |

### 视频输出、查询与取消

| 调用 | 输出字段与含义 |
|---|---|
| `POST /videoMask` | `code` 为整数，`msg` 为说明字符串。HTTP 200 且 `code=0`、`msg=""` 表示已受理。忙时返回 `code=2`、`msg="A task is running."`，本次请求未入队。 |
| `GET /videoMask/{taskId}` | 路径参数是提交时的任务名，无请求体。响应包含 `taskId`、状态字符串 `status` 和整数进度百分比 `progress`。运行中为 `running`，取消处理中为 `cancelling`。未知任务返回 HTTP 404。 |
| GET 成功终态 | `status="succeeded"` 时读取 `frames`（实际输出帧数）、`size`（原视频的高、宽）和 `artifacts`（产物名到存储位置的映射）。 |
| GET 失败或取消 | `status` 为 `failed` 或 `cancelled`，`reason` 给出原因。所有终态的 `progress` 均为 100。 |
| `DELETE /videoMask/{taskId}` | 路径参数与 GET 相同，无请求体。返回当前状态，若为 `cancelling`，继续 GET 直到终态。对已结束的任务返回已有状态。 |

成功时，两个文件写回输入视频所在的 bucket，沿用输入 key 的目录和主文件名。

- `artifacts.masks` 指向 `*_mask.json`。顶层为帧数组，每帧含绝对帧号 `frame`、原始尺寸 `size` 和对象数组 `counts`。将对象的 `mask` 压缩字符串与帧级 `size` 配对解码，`object_id` 固定为 0。
- `artifacts.bboxs` 指向 `*_bbox.csv`。每帧一行，`frame` 为帧号，`bboxes` 单元格为整数像素框的 JSON 列表。

回调包含 `status`（状态）、`progress`（整数百分比）、`reason`（正常时为空串）和 `output`（字符串）。运行中 `output` 为空串，成功时对它做一次 JSON 解析即可得到两个文件的 key。成功前还会收到一次进度 99 的 `running` 回调。主动取消时，GET 返回 `cancelled`，兼容回调返回 `failed` 和 `reason="Task cancelled"`。

### SAM2 示例：从图片框选到视频跟踪

旧协议一次跟踪一个目标。下面用卧室视频演示两步操作：先给第 0 帧画框取得这个人的掩码，再用掩码启动视频跟踪。若已有掩码，可直接从第二步开始。

#### 第一步：把框或点转换为关键帧掩码

**输入**　旧 `POST /imageMask` 接收一张完整图片的 Base64。示例从本地 `resources/sam3/assets/videos/bedroom.mp4` 截取首帧，用 `bboxs` 指定左边的小孩。以下命令在宿主机的仓库根目录执行，用容器内的 FFmpeg 读取挂载的视频，再用宿主机的 base64、jq 和 curl 发送请求。示例容器名为 `sam3-dev`，按实际部署替换。

```bash
mkdir -p resources/sam3/outputs
docker exec sam3-dev ffmpeg -v error -i /work/resources/sam3/assets/videos/bedroom.mp4 \
  -frames:v 1 -c:v png -pix_fmt rgb24 -f image2pipe pipe:1 |
  base64 | tr -d '\r\n' |
  jq -Rsc '{
    kind: "imageMask",
    imageBase64: .,
    maskType: "bbox",
    bboxs: [134,124,307,416],
    pos_points: [],
    neg_points: []
  }' |
  curl --noproxy 127.0.0.1 -fsS -X POST http://127.0.0.1:30000/imageMask \
    -H 'Content-Type: application/json' --data-binary @- \
    -o resources/sam3/outputs/bedroom-seed.json

jq '{code, msg, size, counts_length: (.counts | length)}' < resources/sam3/outputs/bedroom-seed.json
```

**终端显示的结果**　接口返回 HTTP 200，`curl` 将完整响应保存到 `bedroom-seed.json`。最后一行用 JSON 命令行工具 `jq` 读取该文件，原样显示 `code`、`msg` 和 `size`，并计算 `counts` 字符串的字符数，命名为 `counts_length`。

```json
{"code":0,"msg":"","size":[540,960],"counts_length":726}
```

本例的 `726` 表示压缩掩码字符串有 726 个字符。将完整字符串按 `size=[540,960]` 解码后，得到 20,328 个前景像素。下一步提交视频时，从保存的原始响应中读取 `size` 和完整的 `counts`。如果改用点选，传 `maskType:"points"`、`bboxs:[]`，把目标内部的点放入 `pos_points`。

#### 第二步：提交视频并查询结果

**输入**　旧 `POST /videoMask` 需要原视频在对象存储里的 key，以及一个关键帧掩码。示例假设部署方已经在服务端配置 `config/mos.json`，并把同一份视频上传为 `inputs/bedroom.mp4`。因此请求里只需填 `storage:"mos"`。本例使用测试 bucket，旧协议默认回调已指向测试接收端；部署时可在请求中传入自己的 `callbackUrl`。

**提交前检查存储配置。** 使用示例的默认配置路径时，可执行 `docker exec sam3-dev test -r /work/config/mos.json && echo '配置可读'`。若任务返回 `No such file or directory: 'config/mos.json'`，说明后台任务在下载视频之前就缺少存储配置。启动脚本仅在创建容器时挂载已存在的仓库 `config/` 目录。可在创建容器前准备配置，或在该请求中传入有效的 `minioConfig`。还需确认对应 bucket 中已有 `inputs/bedroom.mp4`。修正后重新 POST 提交任务。

下例从 `bedroom-seed.json` 取出 `size` 和 `counts`。已有自己的掩码时，可以把同样结构的 JSON 保存到这个路径。若只想单独测试视频接口，也可以先提取随文档附带的真实首帧掩码：

```bash
mkdir -p resources/sam3/outputs
jq '.sam2_compatible.image.response' < docs_always/add_new_mode/add_sam3/examples/http-results.json \
  > resources/sam3/outputs/bedroom-seed.json
```

发送请求。这里的 `frame:0` 对应实际生成掩码的帧号，`scenes:[[0,16]]` 选择第 0 至 15 帧。

```bash
jq '{
  kind: "videoMask",
  taskId: "bedroom-legacy-001",
  videoUrl: "inputs/bedroom.mp4",
  storage: "mos",
  input: [{frame: 0, size: .size, counts: .counts}],
  scenes: [[0,16]]
}' < resources/sam3/outputs/bedroom-seed.json |
  curl --noproxy 127.0.0.1 -sS -X POST http://127.0.0.1:30000/videoMask \
    -H 'Content-Type: application/json' --data-binary @-
```

**实际输出（HTTP 200）**

```json
{"code":0,"msg":""}
```

用同一个任务名取回结果：

```bash
curl --noproxy 127.0.0.1 -sS http://127.0.0.1:30000/videoMask/bedroom-legacy-001
```

**完成后的实际输出（HTTP 200）**

```json
{
  "taskId": "bedroom-legacy-001",
  "status": "succeeded",
  "progress": 100,
  "artifacts": {
    "masks": "inputs/bedroom_mask.json",
    "bboxs": "inputs/bedroom_bbox.csv"
  },
  "frames": 16,
  "size": [540, 960]
}
```

从测试 bucket 下载这两个 key，掩码 JSON 和框 CSV 各有 16 帧，每帧都跟踪 ID 0。下表从掩码文件解码前景面积，从 CSV 读取原图像素框。

| 绝对帧号 | 前景像素数 | 跟踪结果的 XYXY 框 |
|---:|---:|---|
| 0 | 20,323 | `[144,135,293,406]` |
| 7 | 20,160 | `[177,145,307,389]` |
| 15 | 14,905 | `[188,218,312,435]` |

接收端也收到了成功回调。下面是实际回调体，对 `output` 再做一次 JSON 解析即可取出两个 key。旧请求省略 `callbackUrl` 时使用服务端默认模板，见[视频输入](#视频输入)。

```json
{
  "status": "succeeded",
  "progress": 100,
  "reason": "",
  "output": "{\"masks\": \"inputs/bedroom_mask.json\", \"bboxs\": \"inputs/bedroom_bbox.csv\"}"
}
```

## SAM3 接口

图片和视频都支持两种模式。`instance` 按调用方给定的位置和 ID 分割或跟踪实例。`concept` 按文字或视觉示例查找同类目标，结果可为零个、一个或多个实例，由模型分配 ID。

### 图片与视频输入

| 字段 | 类型、默认值和适用范围 | 用法与效果 |
|---|---|---|
| `mode` | 必填字符串，图片和视频 | `concept` 按概念查找匹配实例，由模型分配 ID；`instance` 分割或跟踪调用方指定的对象。省略此键会切换到旧协议。 |
| `imagePath` | 字符串，图片三选一 | 容器内可读图片路径，相对路径从 `/work` 解析。客户端本地路径需要先挂载。 |
| `imageBase64` | 字符串，图片三选一 | 对完整编码图片文件（如 JPEG/PNG）的字节做标准 Base64，直接填写编码文本，省略 data URI 前缀。 |
| `imageUrl` | 字符串，图片三选一 | 输入图片在配置 bucket 内的对象 key，如 `inputs/truck.jpg`。 |
| `videoPath`、`videoUrl` | 字符串，视频二选一 | 前者是容器内路径，后者是 bucket 内的视频 key。示例素材为 MP4，解码器需要有效帧数、尺寸与 FPS。 |
| `taskId` | 视频必填，非空字符串 | 客户端生成并保存，同一实例的数据库中已有该 ID 时，新协议拒绝重复受理，包括重启前的记录。建议用 UUID 作为单个 URL 路径段。 |
| `scenes` | 视频可选，整数对数组，默认全片 | 每对为绝对帧号区间 `[start,end)`，满足 `0 ≤ start < end ≤ 总帧数`；至少一段，各段互不重叠。按帧号顺序输出选中区间，切换区间时重置跟踪。 |
| `callbackUrl` | 视频可选，默认无回调 | 服务可访问的 HTTP(S) 地址。可在路径中放置任务 ID 以关联回调。 |
| `prompt` | concept 必填，对象 | 提供文本、正示例框，或两者组合；可加负框以排除相似目标。 |
| `objects` | instance 必填，非空对象数组 | 每项描述一个 ID 在一帧的提示。多个对象可在同一请求中处理。 |
| `threshold` | 仅 concept，浮点数 0–1，默认 0.5 | 图片按置信度筛选，提高阈值通常保留更少实例。视频将值传给 predictor，但当前固定版本忽略该值，仍按模型内部阈值输出。 |
| `multimask` | instance 可选，布尔值，默认 false | 图片对各对象的候选掩码按预测质量选一个。视频仅在以框或框加点生成初始掩码时应用；纯点或直接输入掩码走 tracker。 |
| `outputs` | 可选，非空字符串数组 | 图片默认 `["rle"]`，支持 rle/png/npz/overlay；视频默认 `["rle","csv"]`，支持 rle/csv/npz/overlay。格式与读取方式见[产物表](#产物格式与文件位置)。 |

### 提示字段与像素坐标

坐标原点在左上角，x 向右，y 向下。点为 `[x,y]`，框为 `[x0,y0,x1,y1]`，满足 `0 ≤ x0 < x1 ≤ 宽`、`0 ≤ y0 < y1 ≤ 高`。可用浮点像素坐标。尺寸字段的顺序为 `[高,宽]`。

| 字段 | 类型、默认值 | 用法与效果 |
|---|---|---|
| `prompt.text` | 可选字符串 | 如 `"person"`。与视觉框共同描述一个概念；无文本时至少给一个正框。 |
| `prompt.boxes` | 数组，默认空 | 图片可给多个示例，视频最多一个，在每个场景起点使用。 |
| `prompt.boxes[].box`、`prompt.boxes[].label` | 必填 XYXY 四元组；标签整数默认 1 | 1 表示要找的同类，0 表示反例。负框须与文本或正框配合。 |
| `objects[].id` | 必填，严格正整数 | 返回结果沿用该 ID。同一帧内 ID 唯一；视频跨帧重复使用同一 ID 可修正该目标。 |
| `objects[].frame` | 非负整数，默认 0 | 视频中的绝对关键帧号，从 0 开始。图片只接受 0。实例视频至少有一个提示落在所选场景；没有提示的场景输出空结果。每段首个提示可向前补齐至段首，后续提示从对应帧更新。 |
| `objects[].box` | 可选 XYXY 四元组 | 指定该实例的位置，可和点组合。视频先在关键帧把框转成掩码，再开始跟踪。 |
| `objects[].points`、`objects[].point_labels` | 点数组、整数数组，均默认空 | 每点一个标签，1 为前景，0 为背景；长度相同。仅用点初始化时至少有一个前景点。 |
| `objects[].mask` | 视频可选对象 | 用 `{"size":[高,宽],"counts":"压缩RLE字符串"}` 精确初始化目标。尺寸必须等于原始帧。 |
| `objects[].mask_path`、`objects[].maskUrl` | 视频可选字符串 | 分别从容器本地路径或 bucket key 读取原尺寸二值 PNG，0 为背景，1 或 255 为前景。每对象每帧在三种 mask 来源中选一种，与点、框互斥。 |

图片和视频均可传入 `storage`、`minioConfig` 和 `downloadTimeout`。连接参数、优先级与超时含义见[对象存储参数](#对象存储参数)。

### 图片输出

`POST /imageMask` 成功时返回 HTTP 200 和以下字段。请求校验失败返回 HTTP 422，媒体读取或推理失败返回 HTTP 400，原因见 `detail`。

| 输出字段 | 类型 | 含义 |
|---|---|---|
| `size` | 两个整数 | 原图的 `[高,宽]`。 |
| `objects` | 数组 | 每项对应一个分割结果，概念检测无匹配时为 `[]`。 |
| `objects[].id` | 整数 | 实例模式沿用请求 ID，概念模式由服务分配。 |
| `objects[].bbox` | 四个数 | 原图像素框 `[左,上,右,下]`，可为小数。 |
| `objects[].score`、`score_kind` | 数值、字符串 | 每个对象有一个分数，其含义由顶层 `score_kind` 给出。`predicted_mask_quality` 是实例掩码的预测质量，`concept_confidence` 是概念匹配置信度。 |
| `objects[].mask` | 对象 | 默认或选择 `rle` 时返回。子字段 `size` 为掩码的高、宽，`counts` 为压缩 COCO RLE 字符串。 |
| `artifacts` | 字典 | 按所选格式给出文件位置，仅返回内联 RLE 时为 `{}`。 |

### 视频输出

`POST /videoMask` 返回整数 `code` 和字符串 `msg`。受理时为 `0` 和空串，服务忙时为 `2` 和 `"A task is running."`。服务空闲时重复使用已受理的 SAM3 任务名会返回 HTTP 409。

用 `GET /videoMask/{taskId}` 查询，或用 `DELETE /videoMask/{taskId}` 取消。两者均只需路径中的任务名，返回 `taskId`、`status` 和 `progress`。成功时读 `frames`（输出帧数）、`size`（原帧高宽）和 `artifacts`（下表所选文件），失败或取消时读 `reason`。状态值与 [SAM2 视频查询](#视频输出查询与取消)相同。两套协议的任务记录均保存在接单实例的 SQLite 库中。重启后可继续查询，多实例部署时将查询和取消发往接单实例。

指定 `callbackUrl` 后，服务发送 `status`、`progress`、`reason` 和 `output`。取消终态回调为 `cancelled`。运行中 `output` 为空串，成功时对它做一次 JSON 解析可得到本次请求的产物字典。两套协议在失败或取消时，该字符串默认解码为 `{"masks":"","bboxs":""}`。

### 产物格式与文件位置

以下 `outputs` 选项适用于新协议。

| outputs 值 | 图片返回 | 视频返回 |
|---|---|---|
| `rle` | 每个对象的 `mask` 内联压缩 COCO RLE | `artifacts.masks` 指向 JSON 数组。每帧有绝对 `frame`、`size`、`counts` 数组；每项含 `object_id`、`mask`（压缩字符串）、`bbox`、`score`。用帧的 size 配对应的 mask 解码。 |
| `png` | 每个对象有 `artifacts.mask_<id>`，原尺寸灰度 PNG，前景 255 | 不支持 |
| `csv` | 不支持 | `artifacts.bboxs` 指向 UTF-8 BOM CSV，列为 `frame,object_id,bbox,score`，每对象每帧一行；bbox 单元格用 JSON 解析。 |
| `npz` | `artifacts.npz` 指向单个 `masks.npz` | 同名键指向 `frames.zip`，每帧为八位绝对帧号的 NPZ，如 `00000015.npz`。两类 NPZ 均含 `masks[K,H,W]`、`ids[K]`、`boxes_xyxy_pixels[K,4]`、`scores[K]`，按索引对应。 |
| `overlay` | `artifacts.overlay` 指向带颜色、框和 ID 的 PNG | 同名键指向按原 FPS 串联所选帧的 MP4 预览。 |

本地模式下 `artifacts` 的值是容器文件路径，例如 `/results/jobs/<目录>/overlay.png`，宿主机从部署时挂载到 `/results` 的目录进入 `jobs/<目录>/overlay.png` 即可打开。新协议存储模式下返回 `sam3/<目录>/<文件名>` 形式的 key，应用使用同一 bucket 下载。图片请求包含 `rle` 时，原始响应内含各对象的完整掩码。例如，双车轮响应的 `objects[0].mask` 包含原始 `size` 和完整 `counts`，可直接交给 COCO RLE 解码器。

### SAM3 调用示例

#### SAM3 图片分割

##### 用框和点选中两个车轮

**输入**　图片是 1800 × 1200 像素的 `truck.jpg`。对每个车轮给一个框和一个前景点，分别设为 ID 1 和 2。坐标均以原图左上角为原点。如果在等比缩小到 900 像素宽的预览图上点选，请把 x、y 各乘 2 再提交。`outputs` 要求服务返回掩码，并保存单独的 PNG、数值文件和叠加预览图。

```bash
curl --noproxy 127.0.0.1 -sS -X POST http://127.0.0.1:30000/imageMask \
  -H 'Content-Type: application/json' \
  --data-binary '{
  "mode": "instance",
  "imagePath": "resources/sam3/assets/images/truck.jpg",
  "objects": [
    {
      "id": 1,
      "box": [396, 528, 720, 864],
      "points": [[558, 732]],
      "point_labels": [1]
    },
    {
      "id": 2,
      "box": [1368, 516, 1656, 804],
      "points": [[1530, 672]],
      "point_labels": [1]
    }
  ],
  "multimask": true,
  "outputs": ["png", "overlay", "npz", "rle"]
}'
```

**实际输出（HTTP 200，节选）**　`size` 按高、宽排列。以下保留了两个目标的 ID、像素框和分数，完整响应中每个目标还有一段较长的 `mask.counts`。

```json
{
  "size": [1200, 1800],
  "score_kind": "predicted_mask_quality",
  "objects": [
    {"id": 1, "bbox": [384, 557, 710, 850], "score": 0.8984375},
    {"id": 2, "bbox": [1371, 520, 1680, 777], "score": 0.94140625}
  ]
}
```

ID 1 的掩码覆盖 67,441 个像素，ID 2 覆盖 48,987 个像素。分别打开响应中的 `artifacts.mask_1` 和 `artifacts.mask_2` 即可取得二值图。下图左侧是提交的框和点，右侧是 `artifacts.overlay` 的效果。

![双车轮的输入框和点击位置与实际分割结果](figures/truck-wheels.jpg)

##### 用文字查找整辆卡车

**输入**　同一张图片，这次只给文字 `truck`，由模型寻找匹配的目标。

```bash
curl --noproxy 127.0.0.1 -sS -X POST http://127.0.0.1:30000/imageMask \
  -H 'Content-Type: application/json' \
  --data-binary '{
  "mode": "concept",
  "imagePath": "resources/sam3/assets/images/truck.jpg",
  "prompt": {
    "text": "truck"
  }
}'
```

**实际输出（HTTP 200，节选）**　返回一个目标，检测置信度为 0.86328125。掩码覆盖 636,276 个像素。这个请求使用默认输出格式，完整掩码在 `objects[0].mask`，`artifacts` 为空。

```json
{"size":[1200,1800],"score_kind":"concept_confidence","objects":[{"id":1,"score":0.86328125}],"artifacts":{}}
```

#### SAM3 视频跟踪

**输入**　在卧室视频的第 0 帧，用 `[134,124,307,416]` 框住左边的小孩，把这个人编号为 1。从第 0 帧跟踪到第 15 帧，共 16 帧。这里有两个不同的 ID：`taskId` 是整项任务的名字，`objects[0].id` 是画面里这个人的编号。

```bash
curl --noproxy 127.0.0.1 -sS -X POST http://127.0.0.1:30000/videoMask \
  -H 'Content-Type: application/json' \
  --data-binary '{
  "mode": "instance",
  "taskId": "bedroom-track-001",
  "videoPath": "resources/sam3/assets/videos/bedroom.mp4",
  "scenes": [[0, 16]],
  "objects": [
    {
      "id": 1,
      "frame": 0,
      "box": [134, 124, 307, 416]
    }
  ],
  "outputs": ["rle", "csv", "npz", "overlay"]
}'
```

**实际输出（HTTP 200）**

```json
{"code":0,"msg":""}
```

`code=0` 表示已受理。请保存请求中自己填写的任务名 `bedroom-track-001`，下一节用它查询状态和文件。如果收到 `code=2`，表示服务正忙，本次请求没有进入队列。

##### 查询任务结果

**输入**　把任务名直接写在 URL 末尾。下面查询刚才提交的 `bedroom-track-001`。GET 没有请求体，可以在新终端执行。

```bash
curl --noproxy 127.0.0.1 -sS http://127.0.0.1:30000/videoMask/bedroom-track-001
```

**运行中的实际输出（HTTP 200）**

```json
{"taskId":"bedroom-track-001","status":"running","progress":0}
```

**完成后的实际输出（HTTP 200）**　间隔约一秒再执行同一条 curl。看到 `succeeded` 就可以读取 `artifacts`。`failed` 或 `cancelled` 也表示任务已结束，原因在 `reason` 中。

```json
{
  "taskId": "bedroom-track-001",
  "status": "succeeded",
  "progress": 100,
  "artifacts": {
    "masks": "/results/jobs/tmp7fvlg10g/masks.json",
    "bboxs": "/results/jobs/tmp7fvlg10g/bbox.csv",
    "npz": "/results/jobs/tmp7fvlg10g/frames.zip",
    "overlay": "/results/jobs/tmp7fvlg10g/overlay.mp4"
  },
  "frames": 16,
  "size": [540, 960]
}
```

本次返回 16 帧，原始帧高 540、宽 960。掩码 JSON 包含第 0–15 帧；CSV 有 16 行数据，第 0 帧是目标 1，框为 `[144,135,292,405]`；NPZ 压缩包中有 16 项。下图取自返回的 `overlay.mp4`，三个时刻都跟踪同一个人。

![卧室视频第0、7、15帧的实际跟踪结果](figures/bedroom-tracking.jpg)

##### 用文字跟踪视频中的人

**输入**　同一段视频，改用文字 `person` 查找所有人，仅输出框和分数的 CSV。使用新的任务名，以便与上例区分。

```bash
curl --noproxy 127.0.0.1 -sS -X POST http://127.0.0.1:30000/videoMask \
  -H 'Content-Type: application/json' \
  --data-binary '{
  "mode": "concept",
  "taskId": "bedroom-person-001",
  "videoPath": "resources/sam3/assets/videos/bedroom.mp4",
  "scenes": [[0, 16]],
  "prompt": {
    "text": "person"
  },
  "outputs": ["csv"]
}'
```

**实际输出（HTTP 200）**

```json
{"code":0,"msg":""}
```

查询这项任务：

```bash
curl --noproxy 127.0.0.1 -sS http://127.0.0.1:30000/videoMask/bedroom-person-001
```

完成后返回 `status="succeeded"`、`frames=16`。打开 `artifacts.bboxs` 对应的 CSV，共有 32 行数据，第 0 帧检测到两个人，模型分配的 ID 为 0 和 1。

#### 取消运行中的视频

**输入**　只需一个正在执行的任务名，无请求体。下面取消 `bedroom-cancel-001`。要取消自己的任务，把 URL 末尾的名字换成提交时的 `taskId`。

<details>
<summary>手头没有运行中的任务？先用这条 curl 创建一项取消测试任务</summary>

```bash
curl --noproxy 127.0.0.1 -sS -X POST http://127.0.0.1:30000/videoMask \
  -H 'Content-Type: application/json' \
  --data-binary '{
  "mode": "instance",
  "taskId": "bedroom-cancel-001",
  "videoPath": "resources/sam3/assets/videos/bedroom.mp4",
  "scenes": [[0, 16]],
  "objects": [
    {
      "id": 1,
      "frame": 0,
      "box": [134, 124, 307, 416]
    }
  ],
  "outputs": ["rle", "csv", "npz", "overlay"]
}'
```

返回 `{"code":0,"msg":""}` 后立即执行下方 DELETE。

</details>

```bash
curl --noproxy 127.0.0.1 -sS -X DELETE http://127.0.0.1:30000/videoMask/bedroom-cancel-001
```

**实际输出（HTTP 200）**　服务已收到取消请求，正在清理任务。

```json
{"taskId":"bedroom-cancel-001","status":"cancelling","progress":0}
```

用同一个名字确认最终状态：

```bash
curl --noproxy 127.0.0.1 -sS http://127.0.0.1:30000/videoMask/bedroom-cancel-001
```

**最终输出（HTTP 200）**

```json
{"taskId":"bedroom-cancel-001","status":"cancelled","progress":100,"reason":"Task cancelled"}
```

若任务已经完成，DELETE 会返回已有终态。判断取消成功请看 `status="cancelled"`。

## 附录：视频掩码与框文件对照

新旧协议在默认输出下都返回 `artifacts.masks` 和 `artifacts.bboxs`。应用下载文件后，需要按各自格式解析。下表对应同一段卧室视频的第 0 帧。

| 文件内容 | 旧 SAM2 视频 | 新 SAM3 视频 |
|---|---|---|
| 掩码 JSON 的顶层和每帧 | 顶层为帧数组。每帧的 `frame` 为绝对帧号（从 0 开始），`size` 为原始高宽，`counts` 为该帧的对象数组 | 同样的帧结构。示例首帧两边都是 `frame=0`、`size=[540,960]` |
| `counts[]` 中的每个对象 | `object_id` 为整数 0；`mask` 是压缩 RLE 字符串 | `object_id`、`mask` 含义相同，另有 `bbox`（浮点像素 XYXY 框）、`score`（视频 predictor 的对象分数）。示例中沿用请求 ID 1 |
| CSV 行和列 | 每个输出帧一行。列为 `frame,bboxes`。`bboxes` 单元格是整数框的 JSON 列表 | 每帧每个对象一行。列为 `frame,object_id,bbox,score`。`bbox` 单元格是单个像素框的 JSON 数组 |
| 没有目标的输出帧 | 保留 ID 0、空掩码和零框 | 帧级 JSON 保留帧号、尺寸和 `counts:[]`；该帧在 CSV 中没有对象行 |
| 文件位置 | 同一 bucket，沿用输入 key 前缀，后缀为 `_mask.json` 和 `_bbox.csv` | 本地输出为容器绝对路径；对象存储输出的 key 为 `sam3/<任务目录>/<文件名>`。仅生成所选 `outputs` 对应的文件 |

**首帧的实际 CSV** 如下，先旧后新：

```csv
frame,bboxes
0,"[[144, 135, 293, 406]]"
```

```csv
frame,object_id,bbox,score
0,1,"[144.0, 135.0, 292.0, 405.0]",1.0
```

这个案例中，两份视频文件首帧的 RLE 字符串逐字符相同。框坐标有一像素差异：旧 CSV 从二值掩码计算整数外接框，再由宽高得到右、下边界；新 CSV 写入模型输出的像素框。解析视频掩码时，把帧级 `size` 与 `counts[i].mask` 配对。这里的 `counts` 是数组，图片 RLE 中的 `counts` 才是编码字符串。[两份完整首帧 JSON 与 CSV 样本，见 video_artifact_samples](examples/http-results.json)

## 错误与重试

**同样的图片输入错误，两套客户端需要读不同字段。** 在其他必填项有效时，传入 `imageBase64:"bad"`。旧协议返回 HTTP 200，业务码为 1：

```json
{"code":1,"msg":"Incorrect padding","size":[0,0],"counts":""}
```

新协议返回 HTTP 400，原因放在 `detail` 中：

```json
{"detail":"Incorrect padding"}
```

缺少必填字段时，两种协议都可能返回 HTTP 422。此时 `detail` 是数组，每项的 `loc` 是字段路径（数组索引从 0 开始），`msg` 是说明，`type` 是校验错误类型。例如旧图缺少媒体时，`loc=["imageBase64"]`；新图第一个对象缺少 ID 时，`loc=["objects",0,"id"]`。以上错误通过 CPU 路由测试复现。[完整错误及回调记录，见 router_contract_checks](examples/http-results.json)

| 现象 | 原因及处理 |
|---|---|
| HTTP 422，`detail` 为校验错误数组 | 修正缺失字段、模式组合、点与标签数量、重复的同帧 ID 或不支持的输出类型后提交。 |
| 新图片 HTTP 400，`detail` 为错误文本 | 媒体读取、存储或实际推理失败，例如像素框超出原图。旧图片执行阶段通过 HTTP 200、code=1 表示失败。 |
| 视频 HTTP 200，code=2 | 忙时优先返回，等待已有视频结束后提交。若提交响应丢失，可先按原 ID 查询。 |
| 视频 HTTP 409，`Duplicate taskId` | 空闲时新协议拒绝复用已受理 ID；旧协议允许复用任务名，历史执行仍保存在本地库中。新任务使用新的 ID。 |
| GET/DELETE HTTP 404，`Unknown taskId` | 核对 ID、接单实例、是否受理成功，以及重建时是否挂载了原数据库。 |
| 提交 code=0，随后查询 failed | 结构校验通过后，文件、帧范围、mask 尺寸和实际推理在后台处理，检查 reason。 |

本次还验证了三个异常分支：已有视频占用服务时再次 POST，得到 HTTP 200 和 `{"code":2,"msg":"A task is running."}`；任务结束后以相同 SAM3 任务 ID 再次提交，得到 HTTP 409 和 `{"detail":"Duplicate taskId"}`；查询 `GET /videoMask/absent-example` 得到 HTTP 404 和 `{"detail":"Unknown taskId"}`。

维护接口时可从[请求模型](../../../python/sglang/multimodal_gen/runtime/sam3/inputs.py)、[路由与回调](../../../python/sglang/multimodal_gen/runtime/sam3/api.py)和[输出编码](../../../python/sglang/multimodal_gen/runtime/sam3/outputs.py)核对契约。
