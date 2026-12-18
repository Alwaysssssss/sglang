# VideoEdit 视频编辑服务需求与验收清单

依据 SGLang 仓库 `origin/cos_l40s_opt` 的提交 `764cf6a680`（2026-12-01）。以 L40S 容器对外的双模型网关为准，直连后端的差异单独说明。第 1–4 节描述参考分支，末尾单列当前 FaceSwap 的复用建议。

**交付目标**　调用方提交视频、遮罩、参考图和提示词，拿到任务 ID 后可查询进度或接收回调。成片应保留所选视频帧的顺序、原帧率和可兼容的源格式，默认保留原声。云端交付时，调用方能根据结果找到并下载对应对象。

| 业务环节 | 对接时要确认的结果 |
|---|---|
| 音视频 | 每个选中源帧恰好输出一次。默认复制全部原音轨，短音轨不能截短画面。 |
| 对象存储 | 输出扩展名跟随源视频，只有 COS 自动添加配置的前缀。视频对象的 `Content-Type` 统一为 `application/octet-stream`。 |
| 用户请求 | `POST /v1/videos/repairs` 异步受理。一个网关同一时刻只接收一个活动任务，繁忙时返回 `code=2`，不排队。 |
| 容器 | 一个容器对外发布一个网关端口。normal 和 DMD 共享所选 GPU，DMD 不可用时仍能处理 normal 请求。 |

## 1. 音视频编解码

以下约定适用于默认的整帧贴回模式，关闭插帧和超分。音视频处理指输入文件到交付文件的处理，模型内部的 VAE 参数由推理服务管理。

### 1.1 读取与帧对齐

1. 读取第一个视频流，用 `ffprobe` 获取宽高、实际帧数、平均帧率、编码、像素格式、码率、色彩信息、宽高比和场序。缺少帧数或时长时使用 `-count_frames` 计数。无视频流、无有效帧率、宽或高小于 16 像素时应报错。
2. 默认 `decode_mode="stream"`。FFmpeg 按绝对帧号解码为 8 位 RGB。正向读取复用解码器并缓存重叠帧，反向按帧区间读取，避免按时间近似定位造成视频与遮罩错位。`eager` 可一次读入全量帧，使用同一套分窗与合并逻辑。
3. 先校验**完整视频与完整遮罩的帧数相同**，再按 `num_frames` 同步截取前 N 帧。默认 `-1` 或 `null` 取全片，正整数取请求值与源帧数的较小值。截取不能掩盖原始长度不一致。
4. 视频遮罩必须与源视频同尺寸。另支持 NumPy 的 `.npy`、`.npz` 和逐帧 COCO RLE JSON。数组推荐 `[T,H,W]`，多目标取并集。白色表示编辑区，黑色表示保留区。所选范围内所有帧都没有编辑区时任务失败。
5. 参考图由服务端转为 RGB 并缩放至源尺寸。以 `ref_frame_idx` 指定的源帧为起点向两侧处理。参考图、跨段衔接帧和尾部补帧只参与计算。最终按原时间顺序写出，任何源帧重复或缺失都应报错。例如 105 帧素材设置 `ref_frame_idx=52` 后双向处理，全片输出仍为 105 帧。

### 1.2 编码与封装

| 项目 | 要求与边界 |
|---|---|
| 容器 | 识别 `.mp4`、`.mov`、`.m4v`、`.avi`、`.mkv`、`.webm`，输出优先沿用源后缀。源后缀未识别时可沿用显式指定的有效本地输出后缀，否则默认 `.mp4`。实际支持范围还取决于镜像内 FFmpeg 的编码器和封装兼容性。 |
| 图像 | 默认贴回源画面，保持源宽高和平均帧率。以源编码、像素格式、码率目标、色彩矩阵、传递特性、色域原色、像素宽高比和场序配置编码器。ProRes 使用 `prores_ks` 并匹配 profile。H.264/HEVC 遇奇数宽高用 `yuv444p` 保持几何尺寸。 |
| 保真范围 | 编辑画面需要重新编码。码率是目标值，文件体积会变化。内部为 `rgb24`，高位深输出可沿用源像素格式，原始 10/12 位精度无法保证。 |
| 合并与发布 | 单段正向结果直接重封装。需要逆序合并时，中间片段采用 H.264 CRF 0 和 4:4:4，分块恢复帧序后按源参数编码。临时文件写完并完成音轨处理后才原子替换主文件。失败或取消时不得发布半成品。 |

### 1.3 原声保留与同步

- `preserve_audio`（别名 `preserveAudio`）默认 `true`。成片排序完成后，将编辑后的视频流和**源视频的全部音轨**用 FFmpeg 流复制合并，保留各音轨相对源视频起点的时间偏移。无音轨或显式关闭时输出无声视频。额外的裁剪文件不附带音轨。
- 合并时长上限按 `输出有效帧数 / 源平均帧率` 计算。例如 25 fps 取前 100 帧，对应 4 秒。长音轨按此上限裁切，短音轨自然结束，视频仍输出 100 帧。
- 仅在需要保留且存在音轨时校验源视频时间戳。任一帧与 `首帧时间 + 帧序号 / 平均帧率` 偏差超过 1 毫秒时拒绝合并，提示先将可变帧率视频转为恒定帧率。音轨与目标容器不兼容或封装失败时报告失败，不能静默丢音。

## 2. 对象存储格式

### 2.1 存储配置和输入定位

请求级 `minioConfig`（或 `minio_config`）适用于 MinIO、S3 兼容存储和腾讯云 COS。按请求创建客户端，优先于服务端全局配置。

| 字段 | 可用别名 | 规则 |
|---|---|---|
| `endpoint` | — | 必填。可传主机和端口，也可传带协议的地址。已有协议时沿用。 |
| `bucket_name` | `bucket`、`bucketName` | 必填。默认读写桶。 |
| `access_key` | `accessKey`、`rootUser` | 必填。示例只使用占位符。 |
| `secret_key` | `secretKey`、`rootPass` | 必填。由调用方运行时提供。 |
| `secure` | `useSSL` | 默认 `false`。无显式协议时，`true` 补 HTTPS，`false` 补 HTTP。 |
| `region` | — | 默认 `us-east-1`。COS 应填写目标桶所在地域。 |
| `provider`、`prefix` | — | 可选。`provider=cos` 启用 COS 输出前缀。明确指定其他 provider 时不加前缀。省略 provider 时按 `cos.<地域>.myqcloud.com` 或 `<桶>.cos.<地域>.myqcloud.com` 识别。 |

视频、遮罩、参考图分别指定来源。使用本地路径字段时，文件须在后端容器内可读。使用 URL 字段时按下表解析。

| 输入值 | 读取方式 |
|---|---|
| 已存在的本地文件 | 复制到输入目录。使用请求级存储时，本地命中优先于同名对象键。 |
| `input/clip.mov` 或 `s3://other-bucket/input/clip.mov` | 需要请求级配置。裸键从默认桶读取，S3 URI 可指定其他桶。 |
| 与 endpoint 同主机和端口的 HTTP(S) 地址 | 有请求级配置时，从路径解析对象键，去掉匹配的默认桶名，使用 SDK 下载。跨桶请用明确的 S3 URI。 |
| 其他 HTTP(S) 地址 | 直接 GET，允许重定向，默认超时 60 秒。未提供请求级配置时也可读取普通 HTTP(S) 地址。 |

### 2.2 输出位置与返回值

1. **决定是否上传。** 传入 `minioConfig` 或启用全局 S3 都会触发上传，即使 `output_storage` 仍为默认的 `local`。两者均未配置时使用本地输出。此时显式传 `output_storage="s3"` 或 `outputObjectKey` 会校验失败。全局 S3 使用 `SGLANG_CLOUD_STORAGE_TYPE=s3` 和 `SGLANG_S3_BUCKET_NAME` 等环境变量，仅配置全局上传不能让裸键输入自动下载。
2. **确定桶和键。** `output_bucket` 优先于客户端默认桶。`outputObjectKey` 未传或为空字符串时，按服务端本地时间生成 `YYYY/MM/DD/HHMMSS_<taskId>.<实际输出扩展名>`。传入自定义键时，按最终视频扩展名补齐或替换后缀。对象键去首尾空白和前导斜杠，规范化后不得为空或含路径段 `..`。COS 仅给输出键加一次规范化后的 `prefix`。
3. **交付结果。** 请求级上传成功后，任务查询返回 `url=<endpoint>/<bucket>/<key>` 和 `file_path=null`。此 URL 未签名，私有桶仍需授权读取。成功回调优先交付最终对象键。本地持久化输出通过 `file_path` 定位。
4. **设置下载类型。** 六种视频后缀上传均设置 `Content-Type: application/octet-stream`，便于浏览器下载。文件后缀和实际媒体封装仍保留。该要求针对对象元数据，直连后端的本地 `/content` 响应仍使用 `video/mp4`。
5. **清理和失败。** 默认只上传主视频，上传成功后尝试删除本地主文件。持久目录下的 `*.videoedit.json`、`*.progress.json`、可选 `*_crop_only.<ext>` 和下载输入需独立管理。请求级上传失败会使任务失败。全局 S3 上传失败可能回退到本地并标记完成，回调仍可能包含预生成的键。需要确保云端交付时，应核对实际对象可读性。

## 3. 用户请求与任务生命周期

### 3.1 提交字段

向 `POST /v1/videos/repairs` 提交 `application/json` 对象。三类素材各提供一个来源，若同时提供 URL 字段和本地路径，优先使用 URL 字段。仅部分参数支持驼峰别名，建议同一字段只写一种形式。

| 字段 | 必填与默认值 | 语义 |
|---|---|---|
| `task_id` / `taskId` | 网关可省，直连必填 | 建议由调用方提供唯一字符串。网关省略时生成 `videoedit-<uuid十六进制>`。 |
| `prompt` | 必填字符串 | 描述编辑目标。可选 `negative_prompt`。 |
| `video_input_path` 或 `video_url` / `videoUrl` | 必填其一 | 源视频，也是编码参数和原声的来源。 |
| `mask_input_path` 或 `mask_url` / `maskUrl` | 必填其一 | 与视频逐帧对应的编辑遮罩。 |
| `reference_image_path` / `referenceImagePath` 或 `reference_image_url` / `referenceImageUrl` | 必填其一 | 参考图独立提交。调用方无需将其插入视频或修改遮罩。 |
| `model` | 默认 normal | `videoedit`、`videoedit-normal`、`normal` 走普通模型。`videoedit-dmd`、`dmd` 走加速模型。 |
| `timeout` | 默认 `-1` | 正整数表示秒，`-1` 关闭业务超时。后端取得执行名额后开始计时，包含素材准备耗时。 |
| `callback_url` / `callbackUrl` | 可省 | 后端可访问的 HTTP(S) 回调地址。建议每个任务使用独立地址，回调体不含任务 ID。 |
| `num_frames`、`ref_frame_idx` / `refFrameIdx` | `-1`、`0` | 参考位置是从 0 开始的源帧下标，必须小于实际选取帧数。 |
| `infer_len`、`overlap`、`bridge_overlap` / `bridgeOverlap` | `49`、`5`、`5` | 窗长和跨段衔接长度均为正整数且满足 `4k+1`。窗口重叠满足 `0 ≤ overlap < infer_len`。 |
| `decode_mode` / `decodeMode`、`preserve_audio` / `preserveAudio` | `stream`、`true` | 解码方式和原声开关，详见第 1 节。 |
| `enable_paste_back`、`save_crop_only` | `true`、`false` | 默认将编辑区域贴回整帧。开启后者会额外生成裁剪文件。 |
| `minio_config` / `minioConfig`、`output_storage`、`output_bucket`、`output_object_key` / `outputObjectKey` | 可省 | 选择云端交付方式，按第 2 节确定最终桶和对象键。 |
| `output_path` | 默认用后端输出目录 | 指定本地目录或文件。目录模式下默认文件名为 `<taskId>.<源扩展名>`。 |

- **模型参数**　normal 默认 `num_inference_steps=40`、`guidance_scale=5.0`、`dynamic_cfg=true`、`seed=42`、`dtype=bf16`。网关对 DMD 强制改为 4 步、引导系数 1.0、关闭动态 CFG，并清空请求里的负向提示词。
- **可选编辑参数**　`chunk_bbox_mode` 默认 `tight`，另可选 `fixed_size`、`global`。`dilate_px` 和 `feather_px` 默认均为 8。`stabilize_mask_union` 和 `stabilize_mask_shape` 默认关闭，最多启用一个。
- **兼容性**　已移除的 `chunks`、`strength`、`drop_reference_frame`、`use_repaired_context` 等字段会被拒绝。旧版说明中的可选参考图、默认 81 帧窗口和等待队列均不适用于该提交。

### 3.2 两种请求示例

本地素材的最小网关请求如下。路径均指容器内的文件，示例假设全局 S3 关闭。

```json
{
  "prompt": "移除遮罩区域内的标牌，保留原有墙面纹理",
  "video_input_path": "/data/clip.mp4",
  "mask_input_path": "/data/mask.npy",
  "reference_image_path": "/data/reference.png"
}
```

下面的请求从 COS 默认桶读取素材，并指定自定义输出键。域名、桶名、凭据及回调地址均为示例。

```json
{
  "taskId": "ve-002",
  "model": "videoedit-normal",
  "prompt": "移除遮罩区域内的标牌，保留原有墙面纹理",
  "videoUrl": "input/clip.mov",
  "maskUrl": "input/mask.npy",
  "referenceImageUrl": "input/reference.png",
  "callbackUrl": "https://app.example.com/tasks/ve-002/callback",
  "timeout": -1,
  "preserveAudio": true,
  "minioConfig": {
    "provider": "cos",
    "endpoint": "cos.ap-guangzhou.myqcloud.com",
    "bucket_name": "demo-1250000000",
    "access_key": "<ACCESS_KEY>",
    "secret_key": "<SECRET_KEY>",
    "secure": true,
    "region": "ap-guangzhou",
    "prefix": "/flowcut/"
  },
  "outputObjectKey": "edits/ve-002.mp4"
}
```

输入是 MOV，服务将自定义键的后缀改为 `.mov`，再加一次 `flowcut/` 前缀。若省略 `outputObjectKey`，假设服务端时间为 2026 年 12 月 17 日 09 时 30 分 15 秒，则键为 `flowcut/2026/12/17/093015_ve-002.mov`。

### 3.3 受理、查询和取消

| 场景 | 对外网关 | 直连后端 |
|---|---|---|
| 已受理 | HTTP 200，`{"code":0,"message":"accepted","task_id":"ve-002","status":"dispatching","variant":"normal"}` | HTTP 200，`{"code":0,"message":"ok"}` |
| 有活动任务，新 ID 提交 | HTTP 200，`{"code":2,"message":"A task is running."}`，不存新任务，调用方稍后再试 | 默认容量为 1，繁忙时也返回 `code=2` |
| 缺必填素材字段或模型名非法 | HTTP 400，读取 `detail` | 参数校验或准备失败通常返回 HTTP 200、`code=1`、`message` 与 `reason`。模型路由由网关负责。 |
| 任务 ID 已存在 | 目标后端健康时返回 HTTP 409，终态 ID 也不能复用 | 未提供网关同等的去重保证 |
| 目标后端不可用 | HTTP 503，不自动换模型 | — |

调用方应先检查 HTTP 状态，再看业务码。**网关受理成功只表示开始调度**，下载失败、帧数不匹配、推理或上传失败仍可能发生。网关提交响应中的任务标识为 `task_id`，查询响应中为 `id`。

| 方法与路径 | 用途 |
|---|---|
| `GET /v1/videos/{id}` | 查询完整任务。网关一般从 `dispatching` 进入 `running`，以 `completed` 或 `failed` 结束。未知 ID 返回 404。 |
| `GET /v1/videos/{id}/progress` | 查询状态、进度、结果位置和错误。计算进度为 1–99，完成后才是 100。刚受理时进度字段可能尚未出现。 |
| `DELETE /v1/videos/{id}` | 请求取消活动任务。取消中仍占用执行名额。后端以超时机制检查取消标记，可能返回 `failed` 和 `Request timed out.`。已完成任务保持原状态。 |
| `GET /v1/videos/{id}/content` | 仅直连后端提供本地文件下载。云端结果使用对象存储，网关没有该下载路由。 |
| `GET /health`、`GET /admin/queue` | 网关健康状态、各后端可用性、任务计数与历史。查询历史不代表支持等待队列。 |

### 3.4 结果与回调

上例成功后，任务查询的关键字段如下。

```json
{
  "id": "ve-002",
  "status": "completed",
  "progress": 100,
  "url": "https://cos.ap-guangzhou.myqcloud.com/demo-1250000000/flowcut/edits/ve-002.mov",
  "file_path": null
}
```

设置 `callbackUrl` 后，后端以 POST 发送 JSON。运行期默认每 5 秒检查一次，有进度变化才推送，单次超时 5 秒。终态回调每次超时 10 秒，最多尝试 3 次。回调发送失败单独记录，调用方仍可轮询任务。

```json
{
  "status": "succeeded",
  "progress": 100,
  "reason": "",
  "output": "{\"gen_video_url\": \"flowcut/edits/ve-002.mov\", \"duration\": 37.5}"
}
```

成功回调状态为 `succeeded`，将 **`output` 字符串再解析一次 JSON**。其中 `gen_video_url` 依次优先取对象键、完整 URL、本地文件路径。`duration` 可省，表示推理耗时或任务经过时间，单位为秒。运行中和失败时 `output` 均为空字符串，状态分别为 `running` 和 `failed`。失败时读取 `reason` 和最后进度。

## 4. 容器化与运维

### 4.1 镜像和启动

| 环节 | 参考分支的部署要求 |
|---|---|
| 构建 | 使用 `.devcontainer/Dockerfile`，基础镜像为固定摘要的 SGLang CUDA 13 版本。包含 FFmpeg、ffprobe、curl、flock、进程工具及 `ftfy==6.3.1`、`boto3==1.43.102`、`minio==7.2.20`。L40S 专用启动脚本使用 `sglang-videoedit-dev-v2:l40s` 并校验镜像 ID。 |
| 入口 | `scripts/start_videoedit_container.sh` 启动双模型网关。将宿主项目根目录同路径挂入容器，仓库另挂载至 `/sgl-workspace/sglang`。源码、配置和模型由宿主提供，单独分发镜像不足以启动完整服务。`scripts/rebuild_image_create_videoedit_container.sh` 对应单后端。 |
| 配置 | 显式选择 `scripts/videoedit_dual_service/config.*.env`，确保 `DUAL_SERVICE_CONFIG_HOST` 和 `DUAL_SERVICE_CONFIG_CONTAINER` 指向同一配置。按部署环境设置模型路径、normal/DMD 权重、端口、GPU、并行度和运行目录。仓库提供 `config.env.example`，没有默认的 `config.env`。 |
| 资源 | Docker 通过 `--gpus` 选择宿主物理卡，容器内按可见序号设置 `CUDA_DEVICES`。使用 `--ipc=host`，可配置内存与 swap 上限。两个后端共享 GPU，网关通过 SQLite 事务只允许一个活动任务。 |
| 挂载与隔离 | 每个实例独立保存输入、输出、运行日志、PID、启动锁、SQLite 数据库及缓存。区分 normal 和 DMD 的输入输出目录。S3 的 `AWS_REQUEST_CHECKSUM_CALCULATION` 和 `AWS_RESPONSE_CHECKSUM_VALIDATION` 默认均为 `WHEN_REQUIRED`。 |

以下是分支内的 L40S 示例，不限定部署机器的卡号或外部端口。所有示例的容器网关端口为 `30000`，后端只监听容器回环地址的 `31100`（normal）和 `32100`（DMD）。

| 启动脚本（相对 `scripts/`） | 宿主 GPU → 容器 GPU | SP / Ulysses / Ring | 宿主端口 |
|---|---|---|---|
| `start_videoedit_l40s_45_u2.sh` | 4,5 → 0,1 | 2 / 2 / 1 | 5402，预检不一致，见下文 |
| `start_videoedit_l40s_67_u2_5403.sh` | 6,7 → 0,1 | 2 / 2 / 1 | 5403 |
| `start_videoedit_l40s_0123_u4_5404.sh` | 0,1,2,3 → 0,1,2,3 | 4 / 4 / 1 | 5404 |

### 4.2 就绪、降级和停止

- **启动前**检查镜像、同名容器、端口、GPU 占用、基础模型和权重。L40S 专用脚本拒绝覆盖同名实例。通用脚本默认会移除同名容器，部署新实例时应使用独立容器名和 `REFUSE_EXISTING_CONTAINER=1`。
- **启动中**先启动 normal，等待健康稳定后按配置和资源余量尝试 DMD，最后启动网关。DMD 被关闭、权重缺失、资源检查未通过或进程退出时保留 normal。normal 或网关退出时停止服务栈，容器使用 `unless-stopped` 重启策略。
- **就绪判断**需读取 `GET /health` 的 JSON。`ok` 表示两后端都可用，`degraded_normal_only` 表示只能接 normal，`unavailable` 表示 normal 不可用。结合 `backends` 和 `queue` 分辨模型可用性和当前繁忙状态。
- **运行和停止**通过 `docker logs` 查看网关和两后端日志，通过容器内 `scripts/videoedit_dual_service/status.sh` 检查进程、资源和任务状态。停止时 `stop.sh` 依次关闭网关、DMD、normal。SQLite 可保留任务记录，不能据此保证中断的 GPU 任务能断点续跑。

## 5. 验收用例

下表给出上线验收条件。多次提交需更换任务 ID，专门验证重复 ID 的用例除外。本次离线复核范围见文末。

| 编号 | 输入或操作 | 通过条件 |
|---|---|---|
| A1 | 105 帧恒定帧率素材，参考下标分别为 0、52、104 | 三次均输出 105 帧。首尾可辨认，跨窗无重帧、漏帧或条件帧。使用 `ffprobe` 核对源与成片的宽高、帧率、编码、像素格式和色彩标签。 |
| A2 | 分别输入无声、短音轨、双音轨、带起始偏移的素材，再关闭原声 | 无声输入不生成人工音轨，短音轨不截断视频。全片复制时逐轨比较音频包哈希和相对起点。关闭原声后音轨数为 0。 |
| A3 | 带音轨的可变帧率视频，时间戳偏差超过 1 毫秒 | 开启原声时明确失败，不能上传或回调成功。 |
| A4 | 视频 105 帧、遮罩 104 帧，请求前 50 帧。另模拟第二个窗口失败 | 前者报告原始长度不匹配。后者不留下可交付的半成品。 |
| S1 | 分别提交第 3.2 节 COS 请求和已带 `flowcut/` 前缀的请求，再用普通 MinIO 配置对照 | COS 键只有一层前缀，MinIO 不自动加前缀。通过对象元数据核对 `application/octet-stream`，下载后可解码，查询 URL 与回调键指向同一对象。 |
| S2 | 换用 `s3://桶/键`、同端点 URL、外部 HTTPS URL，再模拟请求级上传失败 | 三类来源按第 2 节定位。上传失败时任务为 `failed`，不发送成功回调。 |
| R1 | normal 运行中提交同 ID，再用新 ID 提交 DMD | 同 ID 返回 409，新 ID 返回 `code=2` 且无新记录。原任务结束后新 ID 可重新提交。 |
| R2 | 分别测试成功、超时、取消、回调接收方不可达 | 进度在计算阶段不超过 99。成功查询为 `completed`，成功回调为 `succeeded`。超时或取消后确认终态和名额释放，回调失败仍能查询最终结果。 |
| D1 | 双模型启动，随后使 DMD 不可用 | 健康状态由 `ok` 变为 `degraded_normal_only`，normal 可用，DMD 提交返回 503。 |
| D2 | 两个独立实例运行，停止并重启其中一个 | 映射端口、设备和目录彼此独立，另一实例不受影响。重启后可查询历史任务，检查是否有异常占用执行名额的记录。 |

### 参考分支中需要单独处理的问题

| 已确认的现状 | 建议的交付标准 |
|---|---|
| 网关将 `minioConfig` 规范化的逻辑放在参数异常处理之外。误传字符串时模拟请求返回 HTTP 500。 | 非对象的存储配置也应返回可读的 HTTP 400，且不占用执行名额。 |
| 全局 S3 上传异常时允许本地回退，预生成的对象键可能仍出现在成功回调中。 | 若业务要求云端交付，上传未成功就应判失败，避免调用方拿到不可读的键。 |
| GPU 4、5 的脚本设置 `HOST_PORT=5402`，但端口预检绑定 5403，旧交接文档也写 5403。 | 将预检、发布、健康检查和交接说明统一到实际配置的宿主端口。 |
| 网关 SQLite 保存完整请求，可能含存储凭据。容器创建审计目录，但双后端启动命令未传 `--videoedit-request-log-dir`。 | 限制数据库和备份访问，明确清理周期。需要审计时显式开启、脱敏并验证日志内容。 |

## 6. 当前 FaceSwap 的复用建议

下表保留开发前的对照。当前分支已实现单模型 FaceSwap 的媒体交付、对象存储、任务接口和部署。两个服务入口均支持 [SQLite 任务记录、队列查询和脱敏请求导出](add_new_mode/add_faceswap/SERVICE.md#查看队列和用户请求)。调用示例、与参考分支的差异及测试范围见[换脸服务接入与验收](add_new_mode/add_faceswap/SERVICE.md)。

| 环节 | 开发前的工作区 | 建议复用的要求 |
|---|---|---|
| 音视频 | 换脸并行后处理固定输出 H.264、`result.mp4`，显式移除音频。 | 保留 H3 的帧策略和内部静音条件。去补帧、合并分段、恢复帧率后，从原始上传视频复制音轨。若跟随源封装，需要同步调整结果文件名、下载接口和校验逻辑。 |
| 存储 | 原生换脸提交接口要求本地输出，启用全局云存储时会拒绝提交。 | 复用请求级存储、对象命名、COS 前缀和二进制下载类型。远程素材放在独立的可写任务目录，保留现有本地路径边界检查。 |
| 请求 | `POST /v1/videos/faceswaps` 接收视频、头像、帧数、帧策略、种子与任务 ID，已有单任务限制。 | 保持现有本地请求、返回的 `id` 和业务码兼容。按需扩展远程视频和头像、超时、回调、原声与输出配置。遮罩、提示词、DMD 路由及 VideoEdit 窗口参数仅属于修复服务。 |
| 容器 | `benchmark/faceswap/run.sh serve` 已提供 GPU 选择、只读模型和数据挂载、可写输出及本机端口映射。 | 沿用 H3 镜像与调度器，补齐存储依赖、实例隔离、端口预检、健康检查和重启策略。双后端部署只在确有多个模型共享设备时考虑。 |

## 依据与复核

在 `sglang/` 下用 `git show 764cf6a680:<仓库相对路径>` 查看参考版本。下表的 `runtime/` 与 `test/unit/` 均相对 `python/sglang/multimodal_gen/`。

| 范围 | 实现与测试 |
|---|---|
| 媒体 | `runtime/pipelines/wan_videoedit_pipeline.py` 的 `forward`，`runtime/videoedit/` 下的 `preprocess.py`、`mask_io.py`、`streaming.py`、`stream_io.py`、`ffmpeg_io.py`。对应 `test_videoedit_source_audio.py`、`test_videoedit_ffmpeg_io.py`、`test_videoedit_streaming_output.py`、`test_videoedit_num_frames.py`、`test_videoedit_mask_sources.py`。 |
| 存储和 API | `runtime/entrypoints/openai/` 下的 `protocol.py`、`storage.py`、`video_api.py`，以及 `test/unit/test_storage.py`。 |
| 调度和进度 | `runtime/videoedit/` 下的 `dual_service_gateway.py`、`dual_service_store.py`、`progress.py`，以及 `runtime/request_timeout.py`、`test/unit/test_videoedit_dual_service.py`。 |
| 容器 | `.devcontainer/Dockerfile`、`scripts/start_videoedit_container.sh`、`scripts/start_videoedit_l40s_*.sh`、`scripts/videoedit_dual_service/` 内的配置及启停脚本。 |
| 当前 FaceSwap | [提交接口](../python/sglang/multimodal_gen/runtime/entrypoints/openai/faceswap_api.py)、[并行媒体处理](../python/sglang/multimodal_gen/runtime/faceswap/media.py)、[容器入口](../benchmark/faceswap/run.sh)。 |

**离线复核范围**　从参考提交单独提取相关模块。媒体、遮罩、帧序与存储测试通过 58 项，另有 1 项依赖 Moto 和 boto3 的 S3 模拟集成测试跳过。隔离推理依赖后，网关、SQLite 与取消相关测试通过 11 项。另用模拟后端校验了两份请求示例，并核对了对象键、查询 URL 和回调体。使用本机 FFmpeg 验证 105 帧双音轨 MOV，合并前后两条音轨的音频包哈希及相对起点一致。未连接真实对象存储，未启动 GPU 容器或运行模型推理。
