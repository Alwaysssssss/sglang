# FaceSwap 应用层 HTTP 接口

## 接口概述

向 `POST /v1/videos/faceswaps` 提交一段源视频和一张参考头像，服务异步生成一段换脸视频。**只有 `code=0` 才表示已受理。** 保存返回的 `id`，查询到 `status="completed"` 后再下载。

常驻实例 `faceswap-b2` 的内网地址是 `http://10.4.4.7:30000`。宿主机和能访问该内网的客户端都使用这个地址，浏览器可直接打开[健康检查](http://10.4.4.7:30000/health)。该实例使用 [B2 基础配置](cli/cli_requirement.md)。两张 L40S 共同处理一个任务，DiT 采用 TP=2、SP=1。默认 `fast` 每段执行 **15 次模型前向、29 次调度更新**。客户端只需提供素材。

| 方法与路径 | 何时调用 | 返回结果 |
|---|---|---|
| `GET /health` | 提交前检查就绪状态 | HTTP 200 且 `status="ok"` 表示服务就绪。正忙时仍可就绪。 |
| `POST /v1/videos/faceswaps` | 提交换脸任务 | JSON 中的 `code`、`message`、`id` 分别表示受理结果、说明和任务 ID。 |
| `GET /v1/videos/{id}` | 查询单个任务 | 通用视频对象，含状态、进度、成片信息或失败原因。 |
| `GET /v1/videos/{id}/progress` | 轮询任务或确认采样档位 | 返回任务详情，还能读取 `denoise_profile`、`faster_steps` 及按需出现的取消、存储和回调字段。 |
| `GET /v1/videos/{id}/content` | 下载已完成的本地任务 | 视频文件字节流，默认 `video/mp4`。 |
| `DELETE /v1/videos/{id}` | 取消自己的活动任务 | 返回任务当前详情，保留历史记录和已完成的文件。 |
| `GET /v1/videos` | 翻页查看历史 | 返回 `data`、`first_id`、`last_id` 和 `has_more`。 |
| `GET /admin/queue` | 排查占用和任务分布 | 返回全库计数 `counts` 和任务列表 `tasks`，限管理端使用。 |

一个实例同时只受理一个任务，**没有等待队列**。所有查询、下载和取消请求都发往接单实例。POST 使用 UTF-8 JSON 和 `Content-Type: application/json`。当前实例使用服务端本地文件作为输入和输出，远程素材、对象存储和回调均未开启。

## 用 90 帧视频跑通一次请求

在可访问服务的同一个 Bash 终端依次执行。示例使用 `curl` 和 Python 3，视频及头像已挂载在服务端。每次生成新的 `taskId`，文中的实测 ID 仅供对照。可在 [HTTP 实测记录](examples/http-results.json)中查看请求、响应和下载校验信息。记录中的 `<OUT_ROOT>` 和 `<MODEL_PATH>` 分别代替宿主机输出目录和模型目录。

### 检查服务

根路径 `GET /` 没有首页，直接访问会返回 HTTP 404。请用 `GET /health` 判断服务是否就绪。

```bash
BASE=http://10.4.4.7:30000
curl --noproxy '*' -fsS "$BASE/health"
```

首次就绪时的响应如下。`dispatching`、`running`、`cancelling` 都为 0 时可以尝试提交，最终以 POST 响应为准。

```json
{
  "status": "ok",
  "backends": {
    "faceswap": true
  },
  "queue": {
    "dispatching": 0,
    "running": 0,
    "cancelling": 0,
    "completed": 0,
    "failed": 0,
    "cancelled": 0,
    "queued": 0
  }
}
```

### 提交视频和头像

源视频为 1280 × 720、25 fps，共 90 帧。请求只指定任务名和两个素材路径，沿用 B2 默认采样、完整帧长和 MP4 输出。

```bash
id="b2-090-$(python3 -c 'import uuid; print(uuid.uuid4().hex[:12])')"
curl --noproxy '*' -fsS "$BASE/v1/videos/faceswaps" \
  -H 'Content-Type: application/json' --data-binary @- <<EOF
{
  "taskId": "$id",
  "video_input_path": "case2_090f/input/input.mp4",
  "head_image_path": "case2_090f/input/2.png"
}
EOF
```

**实际响应（HTTP 200）**

```json
{"code":0,"message":"Task submitted","id":"b2-090-27f497778e3c"}
```

只有收到 `code=0` 才执行下一步。若返回 `code=1` 或 `code=2`，按[错误与重试](#错误与重试)处理。若由服务生成 ID，请把返回的 `id` 赋给 shell 变量 `id`。

### 查询进度和下载成片

```bash
curl --noproxy '*' -fsS "$BASE/v1/videos/$id/progress"
```

**运行中（HTTP 200，节选）**

```json
{
  "id": "b2-090-27f497778e3c",
  "status": "in_progress",
  "progress": 10,
  "denoise_profile": "fast",
  "faster_steps": null,
  "error": null
}
```

进度按处理阶段更新，首个请求读取权重时可能较长时间停在 10%。请按 `status` 判断终态，避免因进度暂时不变而重复提交。

以下命令每 3 秒查询一次。成功后下载到当前目录的 `<id>.mp4`，失败时打印错误。若只需要查询一次，可单独请求 `GET /v1/videos/{id}`。

```bash
(
  set -eu
  while true; do
    job=$(curl --noproxy '*' -fsS "$BASE/v1/videos/$id")
    state=$(python3 -c 'import json,sys; j=json.load(sys.stdin); print(j["status"], j["progress"])' <<< "$job")
    echo "$id $state"
    case "$state" in
      completed*) break ;;
      failed*) echo "$job" >&2; exit 1 ;;
    esac
    sleep 3
  done
  curl --noproxy '*' -fsS "$BASE/v1/videos/$id/content" -o "$id.mp4"
)
```

**完成时 `GET /v1/videos/{id}` 的实际响应（HTTP 200，节选）**

```json
{
  "id": "b2-090-27f497778e3c",
  "status": "completed",
  "progress": 100,
  "size": "1024x576",
  "seconds": "3.6",
  "file_path": "<OUT_ROOT>/b2-090-27f497778e3c/result.mp4",
  "url": null,
  "error": null
}
```

**本次实测（2026-12-23）**

- `ffprobe` 解码得到 90 帧 H.264 视频，分辨率 1024 × 576，25 fps，时长 3.6 秒。源片没有音轨。下载文件与服务端 `result.mp4` 及[历史 B2 同样例成片](cli/RESULTS.md)逐字节一致。
- 本实例首个完整任务的接口计时 `inference_time_s` 为 333.77 秒。按下表的整片口径，`metrics.json` 记录的 `total_excluding_load_s` 为 **333.75 秒**，相对原版 A0 加速 **1.80×**。本次使用 TP=2、SP=1，`fast` 实际执行了 15 次模型前向和 29 次调度更新。
- 在宿主机打开 `outputs/faceswap/faceswap-b2/<id>/preview.jpg` 可对比参考头像、源视频和换脸效果。`/content` 下载的是成片，预览图只保存在服务端。

## B2 与原始算法的性能对比

在历史基准测试中，**B2 双卡快速采样**比独立运行的 **FaceSwap 原版 A0** 处理 90 帧节省约 **6 分 43 秒**，处理 362 帧节省约 **61 分钟**。A0 使用单张 L40S，执行 29 次模型前向。B2 使用两张 L40S（TP=2、SP=1），采用 `fast` 采样，执行 15 次前向。两者都执行 29 次调度更新。

| 帧数 | A0 整片耗时 | B2 整片耗时 | 加速比 | 耗时减少 | GPU 秒减少 |
|---:|---:|---:|---:|---:|---:|
| 90 | 601.61 秒 | 198.41 秒 | **3.03×** | 67.0% | 34.0% |
| 362 | 4937.53 秒 | 1278.93 秒 | **3.86×** | 74.1% | 48.2% |

整片耗时包含预处理、编码、去噪、解码、保存和后处理，扣除模型加载时间，不含服务启动和下载。GPU 秒按整片耗时乘以卡数计算。加速比反映双卡并行、快速采样和缓存策略的共同影响。

**画质对照**以 A0 成片为参考。B2 的两段视频均通过[画质验收](cli/cli_requirement.md)，与原版逐帧比较仍有像素差异。

| 帧数 | 平均 Y-SSIM | 全片 Y-PSNR | 最差帧 Y-SSIM | 最差帧 Y-PSNR |
|---:|---:|---:|---:|---:|
| 90 | 0.991040 | 48.29 dB | 0.989701 | 47.22 dB |
| 362 | 0.990958 | 48.13 dB | 0.989982 | 47.42 dB |

在同一服务框架下，**SGLang 单卡原始采样 A1**（`--reference`，29 次前向）生成的两段 MP4 均与 A0 逐字节一致。A1 分别用时 557.86 秒和 4629.71 秒，B2 相对 A1 分别加速 2.81× 和 3.62×。

[基准测试报告](cli/RESULTS.md)记录了 2026-12-15 的 A0 测试和 2026-12-17 的 A1、B2 测试。每组用 `case2_090f` 和 `case2_362f` 各测一次，种子为 42，输出为 1024 × 576、25 fps。历史单次计时仅供估算，12 月 23 日常驻实例的实测结果单独列在上文。

## 请求字段

### 素材和任务参数

服务严格检查 JSON 类型和字段名。表中并列的两个名字任选一个。整数直接写数字，布尔值用 `true`、`false`。客户端通过 JSON 提供素材位置，接口不接收表单上传或 Base64 图片。

| 输入字段 | 类型与默认值 | 含义 |
|---|---|---|
| `taskId` / `task_id` | 可选字符串，默认自动生成 | 1–128 个 ASCII 字母、数字、下划线或短横线。建议客户端生成并保存，便于提交响应丢失后查询。 |
| `video_input_path` | 当前实例必填，字符串 | 待换脸的源视频，支持 MP4、MOV、M4V、MKV、AVI、WebM。视频流至少 16 × 16，须有有效平均帧率。 |
| `head_image_path` | 当前实例必填，字符串 | 要换入的参考头像，支持 PNG、JPG、JPEG、WebP。 |
| `num_frames` | `"auto"` 或正整数，默认 `"auto"` | 默认处理全片，`truncate` 时按下表对齐。整数表示从开头取多少帧，不能超过源视频实际帧数。 |
| `frame_strategy` | 字符串，默认 `"pad_reflect"` | 控制补帧、分段或截断。超过 362 帧且需保留全片时，传 `"chunk_pad_reflect"`。 |
| `seed` | 整数，默认 42 | 范围为 0–4294967295。 |
| `denoise_profile` / `denoiseProfile` | 字符串，B2 默认 `"fast"` | 单次请求可选 `exact`、`fast`、`faster`，后续请求仍使用部署默认值。 |
| `faster_steps` / `fasterSteps` | 可选整数 | 仅 `faster` 接受 7 或 9。使用 B2 默认 `fast` 时省略此字段。 |
| `preserveAudio` / `preserve_audio` | 布尔值，默认 `true` | 复制源音轨，源片无声时不添加音轨。`false` 输出静音视频。 |
| `outputFormat` / `output_format` | 字符串，本机默认 `"mp4"` | `mp4` 按模型画布输出 H.264。`source` 恢复源显示尺寸，沿用源封装并重新编码，裁剪区域外保留原画面。 |
| `timeout` | 整数秒，默认 `-1` | `-1` 关闭任务超时，正整数范围 1–2147483647。覆盖输入准备、推理和上传，和客户端 HTTP 超时独立。 |

本地路径始终指向服务端文件。宿主机上的 `DATA_DIR` 是仓库旁的 `../faceswap/datas/frame_lengths`。传相对此目录的路径，或服务端可读的目录内绝对路径。符号链接解析后也必须在该目录内。使用自己的素材时，先在宿主机将文件放入此目录，如 `my_clip/video.mp4` 和 `my_clip/head.jpg`，再替换示例中的两个路径。

### 帧数和采样

H3 每段的计算帧数从 22、39、56、…、362 中选取，间隔 17 帧。`num_frames` 表示要保留的源帧数，补出的帧在交付前被移除。输出按源帧率编码。

| `frame_strategy` | 处理规则 | 例子 |
|---|---|---|
| `pad_reflect` | 1–362 帧，尾部镜像补齐到不小于请求帧数的最小可用长度。 | `num_frames=17` 时计算 22 帧，交付前 17 帧。 |
| `chunk_pad_reflect` | 每 362 帧分一段，仅补齐末段，按原顺序拼接。 | 400 帧分成 362 和 38 帧，末段计算 39 帧，合计交付 400 帧。 |
| `truncate` | `auto` 向下对齐至 `17k+5`，对齐后须在 22–362 范围内。显式整数须已对齐。 | 100 帧源片用 `auto` 交付 90 帧，显式传 100 会被拒绝。 |

三种采样都保留每段 29 次调度更新。`exact` 每段做 29 次模型前向，`fast` 做 15 次，`faster` 默认对 22、39 个计算帧做 7 次，其余做 9 次。两段视频用 `fast` 共做 30 次前向。并行度和预加载由部署决定，向请求添加 `dit_tp`、`dit_sp` 或 `num_inference_steps` 会被拒绝。

## 查询、取消与任务历史

### 读懂响应

提交返回 `{"code":0,"message":"Task submitted","id":"…"}`。`code` 为整数，`message` 为说明字符串，`id` 为任务名。校验失败时 `id` 可能为 `null`，收到非零 `code` 时即使带有 `id` 也没有新任务入库。

| 查询字段 | 类型 | 客户端用法 |
|---|---|---|
| `id`、`object`、`model` | 字符串 | 用 `id` 关联请求，`object` 为 `video`，`model` 为部署的模型标识。 |
| `status`、`progress` | 字符串、整数 | `queued` 表示已占用执行名额，`in_progress` 表示处理中。`completed` 和 `failed` 是终态。`progress` 是 0–100 的整数百分比，只有交付成功才报告 100。 |
| `error` | 对象或 `null` | 失败时读取 `error.message`，包括取消、超时、输入、推理和上传错误。 |
| `created_at`、`completed_at` | Unix 时间戳，秒 | 创建和结束时间。尚未结束时 `completed_at` 可为空或缺省。 |
| `size`、`seconds` | 字符串 | 成片的 `宽x高` 和视频时长（秒）。例如 `"3.6"` 表示 3.6 秒视频。 |
| `inference_time_s`、`peak_memory_mb` | 可选数值 | 引擎上报的推理耗时和峰值显存。客户端计算端到端耗时可从提交开始计时，直至文件下载结束。 |
| `file_path`、`url` | 字符串或 `null` | 本地成功时 `file_path` 是服务端文件路径，调用方通过 `/content` 下载。云端成功时 `url` 是对象地址，私有对象需要另行授权。 |
| `num_outputs`、`file_paths`、`urls` | 整数、数组 | 成功只生成一份视频，对应数组中未使用的交付方式为 `[null]`。 |
| `denoise_profile`、`faster_steps` | 字符串、整数或 `null` | 从 `/progress` 确认实际采样档位。`fast` 下 `faster_steps=null` 正常。 |
| `cancel_requested` | 布尔值 | 取消请求已登记时，`/progress` 或 DELETE 响应中可见 `true`。仍需轮询终态。 |
| `object_key`、`output_bucket`、`callback_status` | 可选字符串 | 在 `/progress` 查看云端交付的最终键、桶名和终态回调投递状态。 |

### 取消活动任务

在任务运行中执行以下命令，`id` 取自要取消的那次提交。DELETE 无需请求体。服务等当前网络或 GPU 操作结束并完成清理后才会释放名额。若中断了去噪，下一项任务可能需要重新加载模型。

```bash
curl --noproxy '*' -fsS -X DELETE "$BASE/v1/videos/$id"
curl --noproxy '*' -fsS "$BASE/v1/videos/$id/progress"
```

**实际 DELETE 响应（HTTP 200，节选）**　这里单独提交了一项取消测试，保留上一例的成片。

```json
{
  "id": "b2-cancel-27f497778e3c",
  "status": "in_progress",
  "progress": 1,
  "cancel_requested": true,
  "error": null
}
```

**取消后的查询结果（HTTP 200，节选）**

```json
{
  "id": "b2-cancel-27f497778e3c",
  "status": "failed",
  "progress": 1,
  "cancel_requested": true,
  "error": {
    "message": "Request cancelled."
  }
}
```

若任务在取消前已经结束，DELETE 返回已有终态。业务超时同样进入 `failed`，此时 `error.message` 为 `"Request timed out."`。

### 查看历史和队列

```bash
curl --noproxy '*' -fsS "$BASE/v1/videos?order=desc&limit=10"
curl --noproxy '*' -fsS "$BASE/admin/queue?status=running&limit=1"
```

- `GET /v1/videos` 按创建时间排序，`order` 可取 `desc`（默认）或 `asc`。`limit` 默认 20，范围 1–100。`has_more=true` 时，在相同排序下附加 `after=<last_id>` 取下一页。
- `GET /admin/queue` 以最早创建的任务为先，`limit` 默认 100，范围 1–1000。`status` 只筛选 `tasks`，`counts` 仍统计全库。`dispatching`、`running`、`cancelling` 分别表示准备、执行和取消中。`tasks[].backend_response` 包含对应任务的查询详情。
- 已受理的请求写入 `<OUT_ROOT>/queue.sqlite3`。复用该目录重启后仍可查询，已用 ID 不能再次受理。意外中断的活动任务会标为 `failed`，需要用新 ID 重新提交。拒绝、校验失败和忙时返回不会新增记录。

## 远程输入、对象存储和回调

**仅适用于已开通远程访问的实例。** 当前 B2 使用 [serve.sh](cli/serve.sh)，脚本会清空远程来源白名单和全局 S3 配置。远程接入时，参考[服务部署与存储配置](SERVICE.md)设置 `FACESWAP_ALLOWED_ORIGINS` 和存储参数。HTTP(S) 素材、存储端点和回调地址均须按协议、主机、端口匹配白名单。直接下载和回调不跟随重定向。

| 输入字段 | 类型与默认值 | 用法 |
|---|---|---|
| `videoUrl` / `video_url`、`headImageUrl` / `head_image_url` | 可选字符串 | 每项可用 HTTP(S) 地址、对象键或 `s3://桶/键`。非空时优先于对应本地路径，可混用两种来源。每个远程输入默认上限 2 GiB。 |
| `minioConfig` / `minio_config` | 可选对象 | 支持 S3 兼容存储和 COS。对象键及 S3 URI 输入需要请求级配置，同端点的 HTTP(S) 地址按对象键读取。 |
| `output_storage` | `local`（默认）或 `s3` | 配置请求级或全局存储后即执行上传，`local` 不能覆盖已有存储配置。请求级配置优先。未配置存储时不能指定 `s3`、输出桶或输出键。 |
| `output_bucket` | 可选字符串 | 覆盖默认输出桶。 |
| `outputObjectKey` / `output_object_key` | 可选字符串 | 自定义输出键，后缀随成片修正。缺省时按服务端本地时间生成 `YYYY/MM/DD/HHMMSS_<id>.<扩展名>`。 |
| `callbackUrl` / `callback_url` | 可选 HTTP(S) 地址 | 接收进度和终态 POST。回调体不含 ID，建议在回调路径中包含任务 ID。 |

有远程输入或云端输出时默认 `outputFormat="source"`，可显式改为 `"mp4"`。`minioConfig` 的字段如下。

| 配置字段 | 类型与要求 | 用法 |
|---|---|---|
| `endpoint` | 必填字符串 | 存储服务的主机，可带协议和端口，不含路径。 |
| `bucketName` / `bucket_name` / `bucket` | 必填字符串 | 默认桶名，读取输入对象键和上传成片时使用。 |
| `accessKey` / `access_key` / `rootUser` | 必填字符串 | 访问密钥 ID。 |
| `secretKey` / `secret_key` / `rootPass` | 必填字符串 | 访问密钥。 |
| `useSSL` / `secure` | 布尔值，默认 `false` | `endpoint` 未写协议时，`true` 使用 HTTPS，`false` 使用 HTTP。 |
| `region` | 字符串，默认 `us-east-1` | COS 填写存储桶实际地域。 |
| `provider`、`prefix` | 可选字符串 | `provider="cos"` 或省略且命中 COS 域名时，仅为输出键补一次 `prefix`，不修改输入键。 |

**远程请求格式示例**　以下凭据为占位符，实际调用从受控配置读取。

```json
{
  "taskId": "swap-cloud-001",
  "videoUrl": "inputs/clip.mov",
  "headImageUrl": "inputs/head.png",
  "frame_strategy": "chunk_pad_reflect",
  "denoise_profile": "fast",
  "outputFormat": "source",
  "minioConfig": {
    "endpoint": "https://storage.example.com",
    "bucketName": "assets",
    "accessKey": "<ACCESS_KEY>",
    "secretKey": "<SECRET_KEY>"
  },
  "output_storage": "s3",
  "outputObjectKey": "results/swap-cloud-001.mov",
  "callbackUrl": "https://app.example.com/tasks/swap-cloud-001"
}
```

**成功回调格式示例**

```json
{
  "status": "succeeded",
  "progress": 100,
  "reason": "",
  "output": "{\"gen_video_url\": \"results/swap-cloud-001.mov\", \"duration\": 50.174}"
}
```

- 回调状态为 `running`、`succeeded` 或 `failed`。成功回调的 `succeeded` 对应查询的 `completed`。对 `output` 字符串再做一次 JSON 解析，`gen_video_url` 是对象键或本地文件路径，`duration` 是任务用时（秒）。运行和失败回调的 `output` 是空字符串，失败原因放在 `reason`。
- 运行中每 5 秒检查一次，仅在进度增加时发送，单次超时 5 秒。终态回调超时 10 秒，最多尝试 3 次，接收方返回 HTTP 2xx 表示成功。`callback_status` 从 `pending` 变为 `delivered` 或 `failed`，投递失败不改变生成结果。

## 错误与重试

先区分 HTTP 失败、提交被拒和任务执行失败。`curl -f` 无法识别 HTTP 200 内的业务错误，应用须检查 `code` 和终态。

| 现象 | 建议处理 |
|---|---|
| `/health` 连接失败或 HTTP 503 | 等待模型预加载。若持续失败，查看容器日志和重启次数。 |
| POST HTTP 200，`code=1` | 查看 `message`。检查素材路径、JSON 字段、采样参数及帧数。修改无效请求后可用未受理的原 ID 重试。 |
| `code=1`，`taskId already exists` | 该 ID 已入库或输出目录中存在同名项。若上次提交响应丢失，先按原 ID 查询。确需新任务时换 ID。 |
| POST HTTP 200，`code=2` | 另一任务占用实例，本次没有入队。等待一段时间并逐渐增加重试间隔，可保留这次未受理的 ID。 |
| GET 或 DELETE HTTP 404，`Video not found` | 确认提交成功、ID 正确，且访问的是接单实例。 |
| `/content` HTTP 404 或 400 | 404 时检查是否已完成及文件是否还在。云端交付返回 400，改用 `url` 或桶和对象键下载。 |
| 列表查询 HTTP 422 | 检查 `limit` 的范围和 `order` 取值，详细原因见 `detail`。 |
| `code=0` 后 `status="failed"` | 查看 `error.message`。有声可变帧率视频可先转恒定帧率或传 `preserveAudio=false`。源编码不受支持时改用 `outputFormat="mp4"`。修复后用新 ID 提交。 |

**实测拒绝响应**　下面每行来自一次独立的 HTTP 200 响应，依次为 `fast` 请求误传 `faster_steps=15`、实例忙、重复提交已完成的 ID。

```jsonl
{"code":1,"message":"faster_steps requires denoise_profile=faster and 7 or 9","id":"b2-invalid"}
{"code":2,"message":"A task is running.","id":"b2-busy-27f497778e3c"}
{"code":1,"message":"taskId already exists","id":"b2-090-27f497778e3c"}
```

## 常驻实例与文件位置

本次使用 `faceswap-b2` 容器、物理 GPU 4 和 5，Docker 端口映射为 `10.4.4.7:30000->30000/tcp`，重启策略为 `unless-stopped`。此实例没有发布宿主机的 `127.0.0.1:30000`。接口未配置访问令牌，请仅向受信任的客户端开放。在 `sglang/` 根目录执行以下命令查看实例和日志。

```bash
docker ps --filter name=faceswap-b2
docker logs --tail 30 faceswap-b2
```

维护时先等任务结束，再用 `docker stop faceswap-b2` 停止，`docker start faceswap-b2` 恢复。仅在容器尚未创建且选定的 GPU、端口空闲时，使用以下命令创建同配置服务。首次准备镜像和控制器见[部署手册](cli/DEPLOY.md)。

```bash
FACESWAP_PUBLISH_IP=10.4.4.7 GPU=4,5 PORT=30000 SERVER_CONTAINER=faceswap-b2 \
  bash docs_always/add_new_mode/add_faceswap/cli/serve.sh B2
```

默认输出目录 `<OUT_ROOT>` 为 `outputs/faceswap/faceswap-b2`。本地成功任务的 `<id>/result.mp4` 是下载内容，`source` 模式使用源文件扩展名。`<id>/preview.jpg` 可在宿主机对比输入和输出。`<id>/metrics.json` 中的 `execution.dit_tp`、`execution.dit_sp` 和 `denoise.model_evaluations` 可核对并行度与实际前向次数。多段任务的 `denoise` 统计整片，逐段结果见 `chunk_metrics`。

维护接口时可查阅[提交和取消路由](../../../python/sglang/multimodal_gen/runtime/entrypoints/openai/faceswap_api.py)、[查询和下载路由](../../../python/sglang/multimodal_gen/runtime/entrypoints/openai/video_api.py)、[请求校验和任务执行](../../../python/sglang/multimodal_gen/runtime/faceswap/service.py)及[帧数规则](../../../python/sglang/multimodal_gen/runtime/faceswap/frames.py)。
