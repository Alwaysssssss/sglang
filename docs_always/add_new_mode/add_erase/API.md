# SGLang 视频擦除 API（V3）

本文面向接入 `VideoErasePipeline` 的业务服务。Wan2.2、LTX-Video-0.9.5 和 [Wan DMD](DMD.md) 使用同一套 HTTP 接口，模型由服务实例决定。调用方提交三个对象存储键，服务异步生成视频，再把结果对象键发到调用方的回调地址。

[部署与启动](README.md) · [OpenAPI 3.1 文件](openapi.yaml) · [验收记录](RESULTS.md)

[快速接入](#快速接入) · [受理响应](#受理响应) · [请求字段](#请求字段) · [输入文件](#输入文件) · [存储与场景描述配置](#存储与场景描述配置) · [任务回调](#任务回调) · [实例管理](#实例管理) · [联调与排错](#联调与排错)

| 方法与路径 | 调用方 | 用途 | 正常响应 |
| --- | --- | --- | --- |
| `GET /healthz` | 调用方或运维 | 检查 HTTP 服务是否可达 | JSON 字符串 `"OK"` |
| `POST /generate` | 业务服务 | 提交单条异步任务 | JSON 对象 `{"code":0,"msg":""}` |
| `POST <callbackUrl>` | 擦除服务 | 向业务服务发送进度或终态 | 接收方返回 HTTP 2xx |
| `GET /kill` | 运维 | 停止当前实例的模型组 | JSON 整数 `1` |
| `GET /start` | 运维 | 启动当前实例的模型组 | JSON 整数 `1` |
| `GET /restart` | 运维 | 重启当前实例的模型组 | JSON 整数 `1` |

**一个实例同时只受理一条任务，不排队。** `code=0` 仅确认受理。以回调中的 `status` 判断成败。当前擦除接口不提供按 `taskId` 查询、取消或下载结果的路由。

## 快速接入

1. 根据 [README](README.md) 以 `serve` 模式启动实例。默认基地址为 `http://127.0.0.1:7785`。若用 `PORT=7786` 启动 LTX，请将请求发往该端口。路径直接拼接到基地址，无 `/v1` 前缀。
2. 在同一个桶准备视频、逐帧掩码 JSON 和边界框 CSV。下例以 121 帧视频为例，假定服务端已配置 `mos.json`。也可以在请求中提供 [`minioConfig`](#存储与场景描述配置)。
3. 在业务端先登记唯一的任务 ID 并开通 [回调](#任务回调)。将下例中的对象键和 `callbackUrl` 换成真实值。回调地址需要从**擦除容器内部**可达，容器中的 `127.0.0.1` 指向容器自身。

```bash
base=http://127.0.0.1:7785
curl -fsS "$base/healthz"

curl -sS -i "$base/generate" \
  -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{
  "taskId": "erase-demo-001",
  "videoUrl": "task/input.mp4",
  "masks": "task/masks.json",
  "bboxs": "task/bbox.csv",
  "scenes": [[0, 121]],
  "prompts": ["A quiet sandy landscape with distant hills and a clear sky."],
  "callbackUrl": "https://callback.example.com/erase/erase-demo-001"
}
JSON
```

**联调请显式指定 `callbackUrl`。** 在线模式下省略或清空它会使用业务默认回调地址。传入非空 `prompts` 可避免调用外部场景描述服务。默认启动脚本绑定宿主机回环地址，未配置 API 密钥。对外提供服务时，在入口限制访问，单独保护有副作用的控制接口，限制可用的存储端点和回调目标。

## 受理响应

`POST /generate` 接受单个 `application/json` 对象，不接收文件上传或请求数组。先判断 HTTP 状态，再读取 `code`。

| HTTP | `code` | 含义 | 调用方处理 |
| --- | --- | --- | --- |
| 200 | `0` | 存储客户端和输入预签名链接已准备好，任务已提交到后台 | 等待回调。对象下载、推理和上传仍可能失败 |
| 200 | `1` | 准备存储失败，或离线回放未匹配到归档 | 检查 `msg`。在线服务在返回前还会尝试发送一次 `failed` 回调 |
| 200 | `2` | 实例正在处理任务、已停用或正在执行控制操作 | 这次提交未进入队列，也不会收到本次提交的回调。可退避重试或选其他同模型实例 |
| 422 | 无 | 缺必填字段、字段类型无法解析或请求体不合法 | 查看 `detail[].loc` 和 `detail[].msg`，修正请求后再提交。不会触发回调 |
| 503 | 无 | 调度客户端已报告推理后端不可用，HTTP 层在受理前拒绝提交 | 响应为 `{"error":"Inference backend unavailable"}`。检查调度器日志或切换到其他同模型实例 |

典型响应如下。`msg`、`reason` 为诊断文本，业务逻辑请使用 `code` 或 `status` 分支。

```json
{"code":0,"msg":""}
```

```json
{"code":1,"msg":"'bucket_name'"}
```

```json
{"code":2,"msg":"Task erase-demo-001 is already running."}
```

下面是缺少 `scenes` 时 422 响应的关键字段。验证器还可能返回原始输入，记录日志时请移除存储凭据。

```json
{"detail":[{"type":"missing","loc":["body","scenes"],"msg":"Field required"}]}
```

- 同一个 `taskId` 在前一任务结束后可以再次提交，服务不会按 ID 去重。若连接中断、提交超时或代理报错，受理结果可能未知。先根据业务记录和回调查证，避免重复生成。
- 实例停用时，`code=2` 的 `msg` 也可能显示上一次任务的 ID 或 `None`。不要从文案推断当前任务状态。
- 擦除实例会拒绝通过通用媒体接口提交的 POST，请使用 `/generate`。误用 `/v1/videos` 时可能收到 HTTP 400 和 `"Submit erase requests at /generate"`。

## 请求字段

[GenerateRequest](../../../python/sglang/multimodal_gen/runtime/erase/protocol.py) 定义 5 个必填字段和 31 个可选字段。区分大小写，保留 `bboxs`、`guss_dialate_iter` 和 `ori_mask_dialate_iter` 的原有拼写。未声明的字段会被忽略。`model`、`num_inference_steps`、`negative_prompt` 等通用生成参数无法在这里覆盖实例配置。

可选字段在请求模型中都允许 `null`，**省略字段才会使用声明的默认值**。显式传 `null` 可能让推理阶段的算术或比较失败。除下表明确说明的用法外，建议省略无需修改的字段。数值范围、场景、文件内容等业务条件大多在受理后才会检查。

### 必填字段

| 字段 | JSON 类型 | 含义与约束 |
| --- | --- | --- |
| `taskId` | string | 业务任务 ID。建议每次提交唯一，适合作为回调路径的一段。回调体不携带此字段 |
| `videoUrl` | string | 输入视频的对象键，含扩展名。例如 `task/input.mp4` |
| `masks` | string | 逐帧 COCO RLE 掩码 JSON 的对象键 |
| `bboxs` | string | 按帧排列的 CSV 对象键，即使服务会重算外接框也要提供 |
| `scenes` | integer[][] | 原视频的场景列表，每项为 `[start, end]`。帧号从 0 起，含 `start`、不含 `end` |

### 输入、交付与计时

| 字段 | JSON 类型 | 默认值 | 实际行为 |
| --- | --- | --- | --- |
| `prompts` | string[] | `[]` | 每个场景一条描述，按 `scenes` 顺序排列。空列表或 `null` 启用自动描述，回放时读取归档文本 |
| `callbackUrl` | string | `""` | 完整 HTTP(S) 回调地址。在线模式下空值会根据 `ENVIRONMENT` 和 `taskId` 拼接默认地址 |
| `storage` | string | `"mos"` | 选择服务端存储配置，常用值为 `mos`、`cos` |
| `minioConfig` | object | `null` | 非 `null` 时直接使用请求内的连接参数，字段见[存储配置](#存储与场景描述配置) |
| `downloadTimeout` | number | `100` | 每个对象每次下载的超时秒数。`0` 或 `null` 回退到 100 秒 |
| `timeout` | integer | `0` | 任务处理预算，单位秒。`0` 或 `null` 不设总预算。建议正整数或 `0` |
| `seed` | integer | `-1` | 兼容字段，回放记录为 `request_seed`。当前推理使用服务启动时的 `SEED`，DMD 默认 `24`，其他模型默认 `42` |
| `videoName` | string | `""` | 服务用临时输入文件名覆盖 |
| `videoObjectKey` | string | `""` | 服务用 `videoUrl` 覆盖 |
| `final_video_save_path` | string | `""` | 服务生成内部临时路径。客户端不能用它指定输出对象键或服务端文件路径 |

**任务计时从后台处理开始。** 服务按视频、掩码、CSV 的顺序下载。每个对象遇到下载错误最多尝试 3 次，每次还受剩余任务预算限制。模型准备、推理和混流也会检查剩余预算。存储初始化、结果上传和回调投递没有共用这一截止时间。`timeout` 无法保证调用方在指定秒数内收到终态。

### 掩码、裁剪与合成

| 字段 | JSON 类型 | 默认值 | 实际行为 |
| --- | --- | --- | --- |
| `mask_union` | boolean | `false` | `true` 时先对所有帧的掩码做空间并集，每帧使用同一掩码，影响所有场景和双向片段 |
| `stabilize_mask_union` | boolean | `false` | 合并当前推理窗口内所有有效帧的掩码，将并集应用于每个有效帧。适合位置固定但有漏标的目标。与 `stabilize_mask_shape` 同时开启时优先使用本项 |
| `stabilize_mask_shape` | boolean | `false` | 每帧取自身与前后各 2 帧的掩码并集，减轻逐帧轮廓抖动。窗口边缘只使用本窗口内的有效帧 |
| `dilate` | integer | `1` | 预处理膨胀开关。`0` 关闭，非零使用 7 次膨胀 |
| `scale_area_ratio` | number | `2.5` | 裁剪框宽高的目标放大倍率，实际范围还受图像边缘、模型对齐和像素预算限制 |
| `min_pixels` | integer | `409600` | 裁剪区域目标最小像素数，默认 `640 × 640`。原图较小时受图像尺寸限制 |
| `max_pixels` | integer | `2088960` | 裁剪区域像素上限，默认 `1920 × 1088`。基础框或对齐后的框过大可能失败。`≤ 0` 取消此处上限，可能增加显存占用 |
| `direct_out` | integer | `1` | 非零时将生成的裁剪区域直接贴回。`0` 时按掩码与原图融合，并应用颜色校正和融合掩码的配置 |
| `enable_colorfix` | integer | `1` | `direct_out=0` 时，非零启用颜色校正 |
| `guss_dialate_iter` | integer | `1` | `direct_out=0` 时的开关，非零给融合掩码膨胀次数加 4 |
| `ori_mask_dialate_iter` | integer | `1` | `direct_out=0` 时的开关，非零给融合掩码膨胀次数加 20。两项同时开启时合计 24 次 |

**掩码稳定只作用于当前推理窗口。** 服务在裁剪、膨胀和补帧后处理本次新增的有效帧，跳过相邻窗口的重叠帧和尾部补帧，保留已计算的裁剪框。Wan2.2 和 DMD 的窗口上限为 81 帧，LTX 为 121 帧。两个 `stabilize_mask_*` 开关传 `null` 等同于关闭。若另设 `mask_union=true`，服务会先合并全片掩码，再计算裁剪框。

例如，首个窗口有 81 个有效帧，其中某个像素仅在第 10 帧标记为需要擦除。开启 `stabilize_mask_shape` 后，第 8–12 帧都会标记该像素。开启 `stabilize_mask_union` 后，全部 81 帧都会标记该像素。目标移动或只短暂出现时，整窗并集可能擦除过多背景。

超过 `1920 × 1088` 像素的视频会按横竖方向进行高分辨率分块准备。这个触发阈值独立于请求中的 `max_pixels`。更改裁剪和融合参数会影响结果，请先在相同素材上对照。

### 时间窗口与参考帧

| 字段 | JSON 类型 | 默认值 | 实际行为 |
| --- | --- | --- | --- |
| `overlap_frames` | integer | `null` | 相邻推理窗口的重叠帧数。`null` 使用模型默认值 9，`0` 关闭窗口重叠。Wan2.2 和 DMD 允许 0–80，LTX 允许 0–120 |
| `ref_frame_idx` | integer | `0` | `0` 走常规顺序推理。对 N 帧视频，`1 ≤ ref_frame_idx < N` 启用参考帧模式，输入原视频的零基帧号 |
| `ref_overlap_frames` | integer | `9` | 双向片段交接时复用的上下文帧数，最多取较长片段的长度。请传正整数，`0` 或 `null` 回退到 9 |

以 `N=121`、`ref_frame_idx=50` 为例，左段为 `[0, 50)`，右段为 `[50, 121)`。服务先正向处理更长的右段，再用其靠近边界的已生成帧作为上下文，倒序处理左段。拼接前移除额外上下文并恢复时间顺序。两段等长时先处理左段。参考帧恰为最后一帧时，整段倒序处理后再复原。`scenes`、掩码和提示词始终按原视频顺序提交。

### 去噪、引导与缓存

下表说明 Wan2.2 和 LTX 的采样行为。**DMD 实例原样接收下列字段**，按蒸馏配方固定运行 4 步，使用完整去噪区间和单次正向条件预测（CFG 为 1）。`strength`、引导和 TeaCache 参数不改变 DMD 计算。

| 字段 | JSON 类型 | 默认值 | 实际行为 |
| --- | --- | --- | --- |
| `strength` | number | `1.0` | 去噪强度，决定起始时间步。建议 `0 < strength ≤ 1`，并确保至少保留一个采样步 |
| `guidance_scale` | number | `5.0` | 分类器自由引导（CFG）强度。动态引导建议保持大于 1。要关闭引导可同时设置 `dynamic_cfg=false`、`guidance_scale=1.0` |
| `dynamic_cfg` | boolean | `true` | 动态调整引导强度。关闭时使用固定的 `guidance_scale` |
| `cfg_step` | integer | `12` | 动态引导生效的前几步，之后回到 1。非正数使用当前实际去噪步数 |
| `enable_dynamic_cfg_space` | number | `false` | V3 声明为浮点数，兼容布尔输入，默认值保留布尔 `false`。建议传 `0.0` 或 `1.0`，启用动态 CFG 时非零开启空间调节 |
| `teacache_threshold` | number | `0.04` | TeaCache 残差复用阈值。`≤ 0.00001` 时关闭缓存复用，可显式传 `0.0` |
| `max_teacache_consecutive_skip` | integer | `2` | 连续复用缓存的最大步数，`0` 表示每步都执行计算 |

Wan2.2 和 LTX 的采样步数由启动参数 `NUM_INFERENCE_STEPS` 设置，默认 50。修改引导、缓存或采样配置可能改变输出和速度。

## 输入文件

### 视频与场景

三个路径都相对同一个桶，填写裸对象键，例如 `task/input.mp4`。不要填本地绝对路径、`s3://` 地址、带桶名的 URI 或预签名 URL。原始视频需要能被服务端 OpenCV 和 FFmpeg 读取，保留正确扩展名。已验收 MP4、MOV、无音轨视频，以及含 AAC、PCM 音频的素材。结果会复制原视频中的可选音轨。

用解码帧数 N 来准备所有输入。场景应按时间升序、连续、无重叠地覆盖 `[0, N)`，每个区间满足 `0 ≤ start < end ≤ N`。121 帧视频有两个场景时，可将快速接入示例里的 `scenes` 和 `prompts` 一起替换为下面的值。

```json
{
  "scenes": [[0, 60], [60, 121]],
  "prompts": [
    "A wooden desk near a window.",
    "A close-up of the wooden surface in soft daylight."
  ]
}
```

第一段含第 0–59 帧，第二段含第 60–120 帧。提示词描述期望保留的画面内容。提交非空列表时，每个场景都给一条提示词。`[""]` 会被当作已提供提示词。

### 掩码 JSON

顶层为长度 N 的数组，按解码顺序逐帧排列。`size` 为 `[高度, 宽度]`，匹配原始画面。每帧读取 `counts[0].mask`，其值为 **COCO 压缩 RLE 字符串**。二值掩码中 1 表示擦除，0 表示保留。无目标的帧也要编码全零掩码，不能省略帧或提供空 `counts`。

同一帧有多个目标时，先将它们合为一张二值图，再编码一次。服务只读取第一个 `counts` 元素。`mask_union` 合并的是不同时间帧，不能代替同帧多目标合并。`frame`、`object_id` 和 `area` 可以作为附加信息，读取顺序以数组位置为准。

以下是可解码的两帧格式示例，尺寸仅用于展示编码。第一帧中心为 2 × 2 的擦除区，第二帧为全零。

```json
[
  {"frame":0,"size":[4,6],"counts":[{"mask":"92207"}]},
  {"frame":1,"size":[4,6],"counts":[{"mask":"h0"}]}
]
```

### 边界框 CSV

建议 UTF-8 编码，列名为 `frame,bboxes`。每帧一行，`frame` 从 0 连续递增。`bboxes` 的单元格放二维数组，坐标为 `[[x1, y1, x2, y2]]`，右下角取 `x+w, y+h`。下面的两行数据对应上述两帧。

```csv
frame,bboxes
0,"[[2, 1, 4, 3]]"
1,"[[0, 0, 0, 0]]"
```

服务从掩码重算并覆盖 `bboxes` 列，传入的框不会额外限制擦除区域。常规模式也可上传仅有 `frame` 列且行数正确的 CSV。双向模式会为每个片段重建 CSV，但在线服务仍会下载请求中的 `bboxs` 对象。

### 从二值图生成两个输入文件

下例使用 Python、NumPy 和 `pycocotools`。`frames` 依次提供每帧单通道二值图，调用前须确认图像尺寸与视频一致。把产出的两个文件上传到请求指定的对象键。

```python
import csv
import json
import numpy as np
from pycocotools import mask as coco


def write_inputs(frames):
    masks = []
    with open("bbox.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "bboxes"])
        for i, frame in enumerate(frames):
            binary = np.asfortranarray(np.asarray(frame) > 0, dtype=np.uint8)
            if binary.ndim != 2:
                raise ValueError("Expected one H x W mask per frame")
            rle = coco.encode(binary)
            x, y, w, h = map(int, coco.toBbox(rle))
            masks.append({
                "frame": i,
                "size": rle["size"],
                "counts": [{"mask": rle["counts"].decode("ascii")}],
            })
            writer.writerow([i, json.dumps([[x, y, x + w, y + h]])])
    if not masks:
        raise ValueError("Empty mask sequence")
    with open("masks.json", "w", encoding="utf-8") as f:
        json.dump(masks, f)
```

## 存储与场景描述配置

### 对象存储

服务使用 MinIO SDK 访问 S3 兼容存储，用同一组配置为三个输入生成有效期 7 天的 GET 预签名链接，处理后将结果上传至同一桶。请授予读取输入和写入结果前缀的权限。未指定 `region` 时，SDK 还可能在受理阶段查询桶所在区域。

按以下顺序选择配置。

1. `minioConfig` 非 `null` 时直接使用该对象。空对象 `{}` 也会覆盖服务端配置，缺键会导致 `code=1`。
2. 否则，`storage="cos"` 读取 `cos.json`，其余值读取 `mos.json`。文件内先取名为 `storage` 值的配置项，找不到或该项为空时回退到 `mos` 项。建议只用 `mos` 和 `cos`。
3. 默认容器配置目录为 `/etc/sglang/erase`，可通过宿主机 `ERASE_CONFIG_DIR` 只读挂载。凭据应保存在受控配置中。以下示例均为占位值。

| `minioConfig` 子字段 | 类型 | 必需 | 说明 |
| --- | --- | --- | --- |
| `endpoint` | string | 是 | 主机名或 `host:port`，不带协议、桶名和路径 |
| `bucket_name` | string | 是 | 已存在的桶名 |
| `access_key` | string | 是 | 访问密钥 ID |
| `secret_key` | string | 是 | 访问密钥，避免写入日志或版本库 |
| `secure` | boolean | 否 | 默认 `false` 使用 HTTP，支持 TLS 的端点请显式设为 `true` |
| `region` | string | 否 | 桶所在区域，省略时由 SDK 处理 |

服务端 `mos.json` 的示例结构如下。使用 `cos.json` 时可将顶层键换为 `cos`。请求内的 `minioConfig` 只放内层对象。

```json
{
  "mos": {
    "endpoint": "storage.example.com:443",
    "bucket_name": "erase-demo",
    "access_key": "REPLACE_ACCESS_KEY",
    "secret_key": "REPLACE_SECRET_KEY",
    "secure": true,
    "region": "us-east-1"
  }
}
```

以下是完整的双向推理请求，指定了存储、提示词和回调，无需挂载配置目录。该例同时启用跨帧掩码并集，适合希望每帧处理同一区域的素材。

```json
{
  "taskId": "erase-demo-002",
  "videoUrl": "task/input.mp4",
  "masks": "task/masks.json",
  "bboxs": "task/bbox.csv",
  "scenes": [[0, 121]],
  "prompts": ["A quiet sandy landscape with distant hills and a clear sky."],
  "ref_frame_idx": 50,
  "ref_overlap_frames": 5,
  "overlap_frames": 7,
  "mask_union": true,
  "direct_out": 0,
  "enable_colorfix": 1,
  "downloadTimeout": 100,
  "timeout": 1800,
  "callbackUrl": "https://callback.example.com/erase/erase-demo-002",
  "minioConfig": {
    "endpoint": "storage.example.com:443",
    "bucket_name": "erase-demo",
    "access_key": "REPLACE_ACCESS_KEY",
    "secret_key": "REPLACE_SECRET_KEY",
    "secure": true,
    "region": "us-east-1"
  }
}
```

### 自动场景描述

在线模式中，`prompts` 缺省、为 `[]` 或为 `null` 时，模型进程会读取 `openai.json`，取各场景起始帧的 **原始画面** 和外接框生成描述。高于 480 像素的帧会按比例缩小到高 480，再以 JPEG 发送。双向模式按切分后片段的播放顺序取帧。若素材不能发往描述服务，请显式传入每个场景的提示词。

```json
{
  "openai": {
    "base_url": "https://caption.example.com/v1",
    "api_key": "REPLACE_API_KEY",
    "model": "vision-model"
  }
}
```

- 先后尝试 `openai`、`openai_bak`、`huoshan4o`，再按文件顺序尝试其他配置，跳过无 `api_key` 的配置。外层最多 3 轮，单次 SDK 调用传入 60 秒超时。
- OpenAI 兼容端点读取 `base_url` 或 `endpoint`，默认 `model` 为 `gpt-4o-2024-11-20`。若配置了 `azure_endpoint`，优先走 Azure，`api_version` 默认 `2024-12-01-preview`，依次采用 `deployment`、`model` 或默认 `gpt-4o`。
- 缺少文件或未取得有效描述时任务失败。传入非空 `prompts` 可跳过这一步。

## 任务回调

### 地址与关联

在线模式下，擦除服务向下表选中的地址发送 `POST`，请求头为 `Content-Type: application/json`。`callbackUrl` 优先级最高。默认地址直接拼接 `taskId`，请使用适合 URL 路径的标识。

| 条件 | 目标地址 |
| --- | --- |
| 非空 `callbackUrl` | 请求提供的完整地址 |
| 未指定地址且 `ENVIRONMENT=dev` | `http://flowcut.test.mediacloud.imgo.tv/tasks/{taskId}/callback` |
| 未指定地址且 `ENVIRONMENT` 为其他值或未设置 | `http://flowcut.mediacloud.imgo.tv/tasks/{taskId}/callback` |
| 离线归档回放 | 不发送回调，通过本地 `run.json` 获取状态 |

**回调体只有四个字段，没有 `taskId`。** 推荐每个任务使用独立的回调路径，例如 `/erase/erase-demo-001`。服务不会在自定义 URL 末尾自动附加 ID，也不会替换其中的模板变量。调用方需要在提交前构造完整 URL。

### 事件与结果

| 字段 | 类型 | 取值 |
| --- | --- | --- |
| `status` | string | `running`、`succeeded` 或 `failed` |
| `progress` | integer | 运行中为 0–99，成功和失败均为 100 |
| `reason` | string | 失败时为异常信息，其他情况为空字符串 |
| `output` | string | 成功时是序列化后的 JSON 字符串，其他情况为空字符串 |

运行中可能收到相同的进度值，也可能跳过部分进度。

```json
{"status":"running","progress":51,"reason":"","output":""}
```

服务将视频上传完成后发送成功事件。

```json
{
  "status": "succeeded",
  "progress": 100,
  "reason": "",
  "output": "{\"gen_video_url\": \"task/input_result_1798446756989.mp4\"}"
}
```

解析外层请求体后，还需反序列化一次 `output`。Python 取值为 `json.loads(event["output"])["gen_video_url"]`，JavaScript 取值为 `JSON.parse(event.output).gen_video_url`。拿到的是**原桶中的对象键**，需通过对象存储 SDK 下载或由业务端生成签名链接。服务保留输入键的目录和扩展名，在文件主名后插入 `_result_<毫秒时间戳>`。

失败事件也会带 `progress=100`。只有 `status="succeeded"` 时才解析 `output`。

```json
{"status":"failed","progress":100,"reason":"Failed to download mask.json","output":""}
```

### 投递与重试

| 事件 | 时机 | 接收方未返回 2xx 时 |
| --- | --- | --- |
| `running` | 输入下载后开始，进入调度时即尝试一次，此后每次投递结束约 10 秒后再发，推理和混流结束后停止 | 单次失败不补发，后续继续按周期发送 |
| `failed` | 初始化存储失败，或受理后下载、处理、上传等环节出错 | 只尝试一次 |
| `succeeded` | 结果对象已写入 | 进程存活期间持续重试，间隔 2、4、6、8、10 秒，之后每次等待 10 秒 |

回调客户端超时参数为 10 秒，只检查响应的 HTTP 状态码，不要求响应体。返回 `200`、`202` 或 `204` 都能确认接收。跳转响应不能确认接收。**成功回调未获得 2xx 时，当前实例仍被该任务占用，新提交会得到 `code=2`。** 短任务可能没有可见的进度回调。上传及终态重试期间不会继续发送进度。

建议先持久化事件并尽快确认，再异步下载结果。以任务 ID 去重，避免重复执行下游逻辑，终态不要被迟到的 `running` 覆盖。回调没有内置持久化投递队列，服务进程退出可能丢失通知。接收方应设置超时告警，并限制回调来源。

### Python 回调接收示例

这个联调示例使用 FastAPI 和 SQLite。保存为 `receiver.py`，在装有 `fastapi` 和 `uvicorn` 的环境运行 `uvicorn receiver:app --host 127.0.0.1 --port 9000`。将擦除容器可达的测试域名转发到该服务。生产环境还应校验回调来源、核对已登记的任务并保护结果记录。

```python
import json
import sqlite3

from fastapi import FastAPI, HTTPException, Response

app = FastAPI()


@app.post("/erase/{task_id}")
def receive(task_id: str, event: dict):
    status = event.get("status")
    if status not in ("running", "succeeded", "failed"):
        raise HTTPException(400, "Unknown status")
    key = ""
    if status == "succeeded":
        try:
            key = json.loads(event["output"])["gen_video_url"]
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(400, "Invalid output") from exc

    db = sqlite3.connect("callbacks.db")
    try:
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY, status TEXT, progress INTEGER,
                reason TEXT, object_key TEXT
            )""")
            db.execute("""
                INSERT INTO tasks VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status, progress = excluded.progress,
                    reason = excluded.reason, object_key = excluded.object_key
                WHERE tasks.status = 'running' AND excluded.progress >= tasks.progress
            """, (task_id, status, event["progress"], event["reason"], key))
    finally:
        db.close()
    return Response(status_code=204)
```

## 实例管理

这四个 GET 接口均不需要请求体或查询参数。`GET /healthz` 只返回 JSON 字符串 `"OK"`，模型停用时也会返回它。单看探活结果无法判断实例是否空闲或模型是否就绪。

| 管理操作 | 模型组行为 | 对当前任务的影响 |
| --- | --- | --- |
| `GET /kill` | 停止模型进程，HTTP 服务继续运行，后续提交返回 `code=2` | 有活动任务时请求中断 |
| `GET /start` | 启动模型组，已正常运行时保持原状 | 有任务时返回 `2`，不抢占 |
| `GET /restart` | 关闭并重新加载模型组，成功后允许提交 | 有活动任务时请求中断 |

控制操作直接返回 JSON 整数，含义与 `/generate` 的 `code` 不同。

| 返回值 | 含义 |
| --- | --- |
| `1` | 操作完成 |
| `0` | 操作执行失败，请查看服务日志 |
| `2` | 已有控制操作进行中、任务正在初始化存储，或当前有任务时调用了 `/start` |

启动和重启会等待加载模型，客户端应给出足够的等待时间。下面以启动为例，按需将 `action` 改为 `kill` 或 `restart`。

```bash
base=http://127.0.0.1:7785
action=start
curl -fsS "$base/$action"
```

控制操作作用于整个实例，不接收 `taskId`。中断在推理阶段生效时，任务会走失败流程。已经进入上传或成功回调重试阶段的任务可能继续完成，不能依赖 `/kill` 撤销已写入的对象或释放回调占用。请勿把控制接口用于定时探活、预取或自动重试。

## 联调与排错

| 现象 | 优先检查 |
| --- | --- |
| HTTP 422 | 确认 JSON 请求头、5 个必填项和数组类型，尤其是 `bboxs` 与 `scenes` 的拼写和嵌套层级 |
| `code=1` | 核对 `ERASE_CONFIG_DIR` 挂载、配置项名称、`minioConfig` 必填键、端点和桶区域 |
| `code=2` 持续出现 | 检查任务耗时、成功回调的响应码及可达性、实例是否停用。不要只看 `/healthz` |
| 已受理但没有进度 | 下载阶段没有进度事件。检查三个对象是否可读、网络超时、回调路径与业务端日志 |
| `Failed to download …` | 检查对象键、凭据、桶权限和容器到存储的网络。`mask.json` 等报错名可能是服务临时文件名 |
| `Expected one prompt for each scene` 或描述失败 | 让提示词数量与场景数量相等。需要自动描述时检查 `openai.json` 及服务可达性 |
| 掩码长度、参考帧或窗口报错 | 核对解码帧数、掩码数量及尺寸、CSV 行数、场景覆盖范围和模型对应的重叠帧上限 |
| 回调显示成功但访问结果失败 | 先解码 `output`，再用原桶与 `gen_video_url` 读取对象。不要把对象键直接当 HTTP 地址 |
| `progress=100` 却没有结果 | 先检查 `status`。若为 `failed`，读取 `reason` 并结合容器日志排查 |

在含 `sglang/` 和 `data_online/` 的工作区根目录，可使用以下两种验证方式。

- **接口联调**。DMD 使用单卡执行 `GPU=6 bash sglang/benchmark/erase/run.sh smoke dmd`。在 GPU 6、7 空闲且镜像与权重已就绪时运行 `GPU=6,7 bash sglang/benchmark/erase/run.sh smoke ltx`。[smoke.py](../../../benchmark/erase/smoke.py) 在断网容器内模拟对象存储和回调，用 LTX 跑 3 步，验证 422、并发拒绝、双向推理、上传、回调、帧数、音频和模型启停。
- **断网回放**。按 [回放说明](README.md#断网回放与比对) 执行 `replay`。服务按 `taskId`、`videoUrl`、`masks`、`bboxs` 匹配归档，不访问线上存储或回调地址。结果写入样本目录中的 `result.<扩展名>` 和 `run.json`，回放无法验证真实网络交付。

### 实现索引

[HTTP 路由与回调](../../../python/sglang/multimodal_gen/runtime/entrypoints/openai/erase_api.py) · [存储与回放](../../../python/sglang/multimodal_gen/runtime/erase/media.py) · [输入处理与推理参数](../../../python/sglang/multimodal_gen/runtime/erase/worker.py) · [双向处理](../../../python/sglang/multimodal_gen/runtime/erase/bidirectional.py) · [接口单测](../../../python/sglang/multimodal_gen/test/unit/test_erase_pipeline.py)
