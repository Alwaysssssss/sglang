# FaceSwap 服务接入与验收

`POST /v1/videos/faceswaps` 接收源视频和头像。SGLang 原生服务与 `direct` 共用请求校验、下载、媒体交付、对象上传、超时和回调。仍使用 MiniMax-H3 和换脸 LoRA，保留 H3 的补帧及分段规则。[参考分支](../../videoedit-service-requirements.md)中的遮罩、修复提示词、normal/DMD 路由和双模型网关不在本接口范围内。

## 1. 启动一个实例

以下命令在 `sglang/` 目录下运行。需要 NVIDIA 容器运行时、`uv`、`flock`、宿主机上的 H3 基础镜像 `faceswap-l40s:vsr-zy-v1`、同级 `faceswap` 仓库、模型和权重。可用 `FACESWAP_ROOT`、`DATA_DIR`、`MODEL_PATH`、`QWEN_PATH`、`LORA` 指定路径。启动器将源码、脚本、权重和数据只读挂载，任务写入 `OUT_ROOT`。

```bash
# 首次构建。已有当前版本的控制器时可以复用。
bash benchmark/faceswap/build_service.sh
export SGLANG_CONTROLLER_ROOT="$HOME/.cache/sglang/faceswap-controller-py312"
bash benchmark/faceswap/prepare_controller.sh "$SGLANG_CONTROLLER_ROOT"

# 按实际部署选空闲卡、端口、实例名和独立的可写目录。
export GPU=4 PORT=35471 SERVER_CONTAINER=faceswap-a
export OUT_ROOT="$PWD/outputs/faceswap/$SERVER_CONTAINER"
export FACESWAP_CPU_THREADS=8
export FACESWAP_ALLOWED_ORIGINS="https://cos.ap-guangzhou.myqcloud.com,https://app.example.com"

bash benchmark/faceswap/run.sh service --runtime sglang
docker logs --tail 30 "$SERVER_CONTAINER"
curl --noproxy '*' -fsS "http://127.0.0.1:$PORT/health"
```

- `service` 后台运行，使用 `faceswap-l40s:service`、`unless-stopped` 和 Docker 健康检查。等待 `/health` 返回 HTTP 200 且 `status` 为 `ok` 后再提交。默认预加载模型。`--no-preload` 会把加载开销移至首次请求。
- `serve` 保留前台模式及基础镜像。使用对象存储时设置 `FACESWAP_IMAGE=faceswap-l40s:service`。`--runtime direct` 使用镜像内解释器，无需额外控制器。基础镜像和目标镜像可通过 `BASE_IMAGE`、`FACESWAP_IMAGE` 覆盖。
- 后台启动前检查容器名、输出目录、宿主回环端口、GPU 占用、模型分片和参数。选择的物理卡数应等于 `--dit-sp` 与 `--dit-tp` 的乘积。已有计算进程或其他服务预留的卡均不可用。空闲卡的显存用量阈值 `FACESWAP_MAX_USED_MIB` 默认为 1024 MiB。
- 只发布 `127.0.0.1:$PORT` 到容器 `30000`。通过受控入口接入，限制谁可以提交本地路径、存储配置和回调地址。`FACESWAP_ALLOWED_ORIGINS` 为空时只接受本地素材及管理员设置的全局上传。请求中的 HTTP(S) 素材、回调、存储端点都需要精确匹配配置的协议、主机和端口。直接下载和回调不跟随重定向。每个远程输入默认最多 2 GiB，可用 `FACESWAP_MAX_INPUT_BYTES` 调整。
- 用 `docker stop "$SERVER_CONTAINER"` 停止，`docker start "$SERVER_CONTAINER"` 重新启动。变更启动参数时需重新创建容器。复用同一 `OUT_ROOT` 时，重启、重建容器或切换服务入口后均可查询历史任务。旧版仅驻内存的请求无法补录。

## 2. 提交与查询

本地请求示例使用工作区已有的 22 帧样本，选取前 17 帧。

```bash
base="http://127.0.0.1:$PORT"
id="example-$(date +%s)"
curl --noproxy '*' -fsS "$base/v1/videos/faceswaps" \
  -H 'Content-Type: application/json' \
  -d "{\"taskId\":\"$id\",\"video_input_path\":\"case1_022f/input/input.mp4\",\"head_image_path\":\"case1_022f/input/1.png\",\"num_frames\":17,\"denoise_profile\":\"fast\"}"

curl --noproxy '*' -fsS "$base/v1/videos/$id/progress"
# 本地任务完成后下载
curl --noproxy '*' -fsS "$base/v1/videos/$id/content" -o "$id.mp4"
```

云端请求示例中的配置和凭据均为占位符。实际调用由业务端在内存中构建请求，避免在命令行、日志和代码中保存凭据。

```json
{
  "taskId": "swap-002",
  "videoUrl": "s3://assets-1250000000/input/clip.mov",
  "headImageUrl": "input/head.png",
  "frame_strategy": "chunk_pad_reflect",
  "denoise_profile": "faster",
  "faster_steps": 9,
  "outputFormat": "source",
  "preserveAudio": true,
  "timeout": 1800,
  "callbackUrl": "https://app.example.com/tasks/swap-002",
  "minioConfig": {
    "provider": "cos",
    "endpoint": "https://cos.ap-guangzhou.myqcloud.com",
    "region": "ap-guangzhou",
    "bucketName": "assets-1250000000",
    "accessKey": "<ACCESS_KEY>",
    "secretKey": "<SECRET_KEY>",
    "prefix": "/flowcut/"
  },
  "outputObjectKey": "edits/swap-002.mp4"
}
```

| 参数 | 约定 |
|---|---|
| `taskId` / `task_id` | 可省，自动生成。显式 ID 长度 1 到 128，只允许字母、数字、下划线和短横线。 |
| `video_input_path`、`head_image_path` | 解析符号链接后必须仍在 `DATA_DIR` 内。可传绝对路径或相对路径。 |
| `videoUrl` / `video_url`、`headImageUrl` / `head_image_url` | 视频、头像各指定一种来源。非空 URL 优先于同类本地路径，可混合本地与远程。支持 HTTP(S)、默认桶对象键、`s3://桶/键`。对象键和 S3 URI 需要请求级存储配置。同端点 URL 解析为对象键，其他地址直接 GET。建议保留扩展名，无扩展名时分别按 MP4、PNG 暂存。 |
| `num_frames`、`frame_strategy`、`seed` | 默认 `auto`、`pad_reflect`、42。指定正整数不得超过实际帧数。`pad_reflect` 最多 362 帧，长片使用 `chunk_pad_reflect`。`truncate` 保持原有 22–362 帧且满足 `17k+5` 的限制。 |
| `denoise_profile` / `denoiseProfile` | 每个任务选 `exact`、`fast`、`faster`。省略时沿用服务 `--denoise-profile`，默认 `exact`。 |
| `faster_steps` / `fasterSteps` | 仅 `faster` 可指定整数 7 或 9。默认用启动时的 `--faster-steps`，如未设置则每段按计算帧数自动决定。 |
| `preserveAudio` / `preserve_audio` | 默认 `true`。无音轨时不添加音轨，设为 `false` 可静音。 |
| `outputFormat` / `output_format` | 全部素材在本地且本地交付时默认 `mp4`，保留模型画布和 H.264。使用远程素材或云端交付时默认 `source`，还原源显示尺寸并跟随源封装。两种模式均可显式指定。 |
| `minioConfig` / `minio_config`、`output_storage`、`output_bucket`、`outputObjectKey` / `output_object_key` | 配置请求级或全局存储即上传。`output_storage` 取 `local` 或 `s3`。无存储配置时指定 `s3`、目标桶或输出键会拒绝提交。 |
| `timeout`、`callbackUrl` / `callback_url` | 默认 `-1` 关闭业务超时，正整数按秒计算，覆盖素材准备、推理和上传。回调可省略。 |

提交返回 HTTP 200 和 `{"code":0,"message":"Task submitted","id":"swap-002"}`。`code=1` 表示请求无效或 ID 已使用，`code=2` 表示当前实例正忙，本次不入队。默认由一份任务独占执行名额直到处理和清理结束。多条任务可开启[跨请求流水线](#跨请求流水线与多实例路由)。受理后下载、校验、推理或上传仍可能失败。

| 路由 | 使用方式 |
|---|---|
| `GET /v1/videos/{id}` | 查询 `queued`、`in_progress`、`completed`、`failed` 和结果。只有交付成功才报告 100。 |
| `GET /v1/videos/{id}/progress` | 还可查看 `object_key`、`output_bucket`、`callback_status` 和取消标记。未知任务返回 404。 |
| `GET /v1/videos/{id}/content` | 仅完成的本地任务可下载，按实际容器返回 MIME 类型。云端结果使用 `url`，私有对象需要调用方授权读取。 |
| `DELETE /v1/videos/{id}` | 请求取消，保留任务记录和已有终态。取消与超时均进入 `failed`，原因分别为 `Request cancelled.` 和 `Request timed out.`。正在执行的网络调用、模型加载或 GPU 步骤可能延迟释放名额。中断去噪后模型进程可能需要重载。 |

运行回调每 5 秒检查一次，只发送新进度，超时 5 秒。终态回调单次超时 10 秒，最多 3 次。回调体没有任务 ID，建议使用独立回调地址。`callback_status` 从 `pending` 变为 `delivered` 或 `failed`，回调失败不改变生成结果。

```json
{
  "status": "succeeded",
  "progress": 100,
  "reason": "",
  "output": "{\"gen_video_url\":\"flowcut/edits/swap-002.mov\",\"duration\":50.174}"
}
```

成功时对 `output` 再做一次 JSON 解析。`gen_video_url` 优先给出最终对象键，本地交付填写文件路径。`duration` 是任务经过的秒数，视频时长见查询结果的 `seconds`。`running` 和 `failed` 的 `output` 是空字符串，失败原因见 `reason`。

### 按请求切换采样策略

在同一实例上依次提交以下任务即可切换策略。请求只需补齐素材和新的任务 ID。切换无需重新加载模型，每段均保留 29 次调度更新。

| 请求中的采样字段 | 每段模型前向次数 |
|---|---|
| `{"denoise_profile":"exact"}` | 29 |
| `{"denoise_profile":"fast"}` | 15 |
| `{"denoise_profile":"faster"}` | 若未设固定次数，22 或 39 个计算帧用 7 次，56–362 个计算帧用 9 次 |
| `{"denoise_profile":"faster","faster_steps":9}` | 每段固定 9 次 |

请求覆盖只对本次任务生效。`exact`、`fast` 不继承启动时设置的 `--faster-steps`，在这两种请求里手动传入步数会被拒绝。`--exact-only`、`--reference`、`--no-cache` 或 `--no-optimize` 实例只允许 `exact`。无效模式或步数返回 `code=1`，不占用任务 ID。

`GET /v1/videos/{id}/progress` 和导出的用户请求中可看实际生效的 `denoise_profile` 和 `faster_steps`。`faster` 下 `faster_steps=null` 表示按段自动选取。实际模型前向次数见 `OUT_ROOT/<id>/metrics.json` 的 `denoise.model_evaluations`，多段任务还可查看 `chunk_metrics`。

**旧配置迁移**　启动参数和请求都已移除 `full`。原单卡 `full` 使用 `--denoise-profile exact --optimize --fused-norm --target-only-last-block` 复现。多卡使用 `--denoise-profile exact`。`--fused-norm` 和 `--target-only-last-block` 分别控制 RMSNorm 融合和末层目标行计算，默认关闭。单卡 `fast` 和 `faster` 若需原有末层优化也要显式指定 `--target-only-last-block`。`--operator-fusion` 会开启其依赖的 `--fused-norm`。`--fp8-projections`、`--sage-attention` 仍由各自的启动参数决定。所有这些算子和精度设置都不能通过请求更改。

### 查看队列和用户请求

两个入口都在宿主机 `OUT_ROOT/queue.sqlite3` 的 `tasks` 表保存已受理的请求、时间、进度、结果、错误和回调状态。**默认每个库最多有 1 个活动任务，等待位为 0。** 开启流水线后，输入、模型、交付各有一个名额。被拒绝的请求不新增记录。即使清理了成片，数据库中已有的任务 ID 也不能复用。

沿用上文的 `base`、`id` 和实例环境变量。可先从 `tasks[].task_id` 取得任务 ID，再由有权读取数据库的运维人员导出请求。

```bash
curl --noproxy '*' -fsS "$base/health"
curl --noproxy '*' -fsS "$base/admin/queue?limit=10"
curl --noproxy '*' -fsS "$base/admin/queue?status=running&limit=1"

# 宿主机只读查询，容器停止后也可使用
python3 benchmark/faceswap/get_request.py "$id" --db "$OUT_ROOT/queue.sqlite3"

# 通过运行中的容器读取，在宿主机新建权限为 0600 的 JSON 文件
python3 benchmark/faceswap/get_request.py "$id" --container "$SERVER_CONTAINER" -o "$id.json"
```

- `/health` 中的 `queue` 和 `/admin/queue` 中的 `counts` 都是全库计数。`dispatching`、`running`、`cancelling` 分别表示准备、执行和取消中。`queued` 计数为 0。单任务接口短暂返回的 `queued` 表示该任务已占用执行名额。
- `/admin/queue` 按创建时间从早到晚返回任务，`status` 只筛选 `tasks`，`limit` 默认 100，范围 1–1000。`backend_response` 包含任务状态和结果。接口不返回 `request_json`。如需从最新记录开始翻页，原生入口可用 `GET /v1/videos?order=desc&limit=10`，下一页传 `after=<last_id>`。
- [get_request.py](../../../benchmark/faceswap/get_request.py) 输出校验后的请求，包含默认字段和最终 `task_id`，字段名统一为下划线形式。入库前将存储访问密钥替换成 `***`，去掉素材和回调 URL 的查询参数与片段。无法从库中还原原始 HTTP 报文或凭据。`-o` 不覆盖已有文件。
- 原进程异常退出后，再启动时将遗留的活动任务标为 `failed`，不会自动续跑。数据库不自动清理。每个独立实例使用自己的输出目录，运行期间保留数据库、WAL 文件及 `queue.sqlite3.lock`。数据库文件权限为 `0600`，管理接口仍包含路径和错误信息，限受控入口访问。

### 跨请求流水线与多实例路由

在启动服务时设置 `FACESWAP_PIPELINE=1`。关闭时取消该环境变量并重建容器。此开关独立于模型内的 VL、VAE 并行和采样策略。目标是减少连续请求之间 GPU 等待下载或交付的时间。单条任务的 GPU 推理仍由一个模型进程独占执行。

| 同时运行的任务 | `--runtime direct` | `--runtime sglang` |
|---|---|---|
| 下一条，输入阶段 | 远程视频、头像并发下载，暂存和校验素材 | 同左 |
| 当前条，模型阶段 | 头像描述、视频准备、条件编码、去噪、解码、保存模型视频 | 相同流程，另含模型进程内的最终转码、预览和结果检查 |
| 上一条，交付阶段 | 最终转码、预览、结果检查、可选上传 | 可选上传 |

各阶段最多占用一个名额。任务等到下个阶段可用才交还当前名额。输入名额被占用时立即返回 `code=2`。请求 `timeout` 包括已受理后的等待时间。取消与超时会等待正在使用文件或模型的代码退出，结束时清理独立暂存目录。上传期间取消不会发布成功 URL，已经写入的云端对象仍可能存在。任务需要使用独立的输出对象键。

`/health` 增加 `pipeline.accepting` 和 `input`、`model`、`delivery` 三个占用标记。数据库的 `running` 可以同时统计模型和交付中的任务。首次开启时自动为原队列表增加阶段字段，仍由一个进程持有执行锁。每实例的启动指标位于 `OUT_ROOT/launch-*/startup.json`，完成的模型指标位于 `OUT_ROOT/<id>/metrics.json`。两种服务的路由都只需访问 `/health`。HTTP 请求耗时还包括模型计时以外的下载、排队和上传，用提交到终态的时间比较吞吐与尾延迟。

以下示例在四张空闲卡上启动两个独立的双卡实例。入口使用 `direct`，每段固定 29 次模型前向。使用原生服务时先准备控制器，将 `--runtime direct` 替换成 `--runtime sglang`。其他卡数的模型配置见[整条流水线的部署](cli/PIPELINE.md)。

```bash
start_faceswap_pair() {
  local name="fs-pair-$2"
  GPU="$1" PORT="$2" SERVER_CONTAINER="$name" OUT_ROOT="$PWD/outputs/faceswap/$name" \
    FACESWAP_PIPELINE=1 FACESWAP_CPU_THREADS=8 bash benchmark/faceswap/run.sh service \
      --runtime direct --preload --exact-only --denoise-profile exact \
      --dit-sp 2 --dit-sp-transport torch --vae-parallel-size 2 \
      --pin-before-merge --stage-conditioner --adaln --cache-guide \
      --parallel-prepare --gpu-guide --overlap-encoders \
      --fused-vae-encoder --fused-vae-decoder --parallel-post
}
start_faceswap_pair 0,1 35481
start_faceswap_pair 2,3 35482
# 模型加载完成后分别检查服务
curl --noproxy '*' -fsS http://127.0.0.1:35481/health
curl --noproxy '*' -fsS http://127.0.0.1:35482/health
```

等两个实例都就绪后，在安装了 Python `requests` 的宿主机运行[提交工具](../../../benchmark/faceswap/route_jobs.py)。输入为 JSONL，每行一个普通请求体。也可以把标准输入替换成文件路径。带凭据的请求应由可信程序通过管道传入，避免落盘。

```bash
python3 benchmark/faceswap/route_jobs.py \
  --worker http://127.0.0.1:35481 --worker http://127.0.0.1:35482 --wait 1200 - <<'JSONL'
{"video_input_path":"case1_022f/input/input.mp4","head_image_path":"case1_022f/input/1.png"}
{"video_input_path":"case2_090f/input/input.mp4","head_image_path":"case2_090f/input/2.png"}
{"video_input_path":"case2_362f/input/input.mp4","head_image_path":"case2_362f/input/2.png"}
JSONL
```

- 每个实例使用相同输入文件布局、模型和请求选项。工具优先选择模型空闲的实例，其次考虑该进程上一次向各实例提交的头像地址和种子，再比较交付占用。路由偏好不代表缓存命中，模型仍校验实际缓存键。
- `--wait` 指每条任务在客户端等待可用实例的秒数，默认 0。输出只包含 `code`、`message`、`worker`、`id`。成功提交后，使用返回的 `worker` 地址与任务 ID 查询、下载和取消。客户端不会一直等到视频生成完成。
- 只有明确的繁忙响应才会改投另一个实例。提交结果不确定时请先到原实例查询。提交工具的去重和亲和记录仅在本次运行中有效，跨进程使用唯一的任务 ID，保留 ID 与实例的对应关系。

## 3. 媒体交付及存储

- H3 内部仍使用静音条件。按原顺序拼接有效帧，剔除尾部补帧，再按源帧率编码。`source` 模式将编辑画面缩放回引导视频的裁剪区域，外侧边缘取自原片。支持 MP4、MOV、M4V、AVI、MKV、WebM。按源编码选择可用编码器，尽量匹配像素格式、目标码率、色彩和像素宽高比。画面重新编码，恢复显示尺寸不能恢复模型缩放损失的细节。
- 有原声且要求保留时，先校验视频时间戳。相对平均帧率偏差超过 1 毫秒会提示转换为恒定帧率或关闭原声。编码后复制全部音轨，按源视频起点修正偏移，最长取 `有效帧数 / 帧率`，裁切精度受音频包边界限制。短音轨不截短视频。音轨与输出容器不兼容会导致任务失败。校验帧数、帧率、尺寸和预览后原子发布。
- `endpoint` 可含协议。无协议时用 `secure` / `useSSL` 决定 HTTP 或 HTTPS，默认 HTTP。桶名支持 `bucket_name`、`bucketName`、`bucket`。访问凭据分别支持 `access_key`、`accessKey`、`rootUser` 和 `secret_key`、`secretKey`、`rootPass`。`region` 默认 `us-east-1`。COS 应填写实际地域。
- `provider=cos` 或省略 provider 且命中 COS 域名时，输出键只加一次 `prefix`。输入键保持原样。`output_bucket` 覆盖默认桶。自定义输出键按成片后缀修正。缺省键为 `YYYY/MM/DD/HHMMSS_<id>.<ext>`，使用服务端本地时间。上例上传 `flowcut/edits/swap-002.mov`。视频对象元数据为 `application/octet-stream` 和 `private, no-store`。
- 全局上传使用 `SGLANG_CLOUD_STORAGE_TYPE=s3`、`SGLANG_S3_BUCKET_NAME`、`SGLANG_S3_ACCESS_KEY_ID`、`SGLANG_S3_SECRET_ACCESS_KEY`，可选 `SGLANG_S3_ENDPOINT_URL`、`SGLANG_S3_REGION_NAME`。请求级配置优先。两类上传失败都会标记任务失败，不报告虚假的成功键。
- 凭据和签名 URL 留在 HTTP 控制器，调度器只接收本地相对路径和推理参数。每个任务单独暂存远程输入，结束时清理。只上传主视频，成功后尝试移除本地主文件。`OUT_ROOT/<id>/` 下的输入副本、头像、预览、模型中间视频、元数据和失败时的文件需按业务留存策略另行清理，目录不应公开。

## 4. 回归与验收

2026-12-19 的服务回归在 CPU 上运行，33 项通过。新增的 11 项覆盖本机 HTTP 并发与占满拒绝、双下载、上传与推理重叠、排队取消及超时、回调、服务关闭与持久化、旧库兼容、路由选择、提交结果脱敏以及终态提交期间的取消与超时。测试使用模拟模型验证阶段交接，真实 GPU 服务结果见[端到端流水线](cli/PIPELINE_FLOW.md)。

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/python:/sglang/python:ro" \
  -v "$PWD/benchmark/faceswap:/sglang/benchmark/faceswap:ro" \
  -e HOME=/tmp -e PYTHONPATH=/sglang/python/sglang/multimodal_gen:/opt/faceswap-storage \
  -w /sglang/benchmark/faceswap --entrypoint /opt/conda/bin/python faceswap-l40s:service \
  -B -m unittest -v test_server test_queue_store test_service test_pipeline_service
```

如需运行完整模型相关测试，下面的命令需要可用的 GPU。

```bash
export FACESWAP_IMAGE=faceswap-l40s:service
GPU=4 bash benchmark/faceswap/run.sh test
GPU=4 bash benchmark/faceswap/run.sh test-native
GPU=4,5,6,7 FACESWAP_TEST_LONG=1 bash benchmark/faceswap/run.sh test-parallel
```

2026-12-17 在 L40S 环境验证。下列套件存在重叠，不合计为独立用例数。

| 检查 | 结果 |
|---|---|
| 单卡套件 | 执行的 214 项测试全部通过，另有 1 个多卡测试类因仅单卡可见跳过。包括跨进程单任务限制、异常退出恢复、请求脱敏、媒体、离线输出一致性和帧序测试。 |
| 原生接口 | 1 项集成测试通过。覆盖 SGLang 三阶段、本地和远程输入、查询、下载、取消与长视频。 |
| 按请求切换采样 | 3 个实例完成 10 次 22 帧 H3 实跑。单卡 SGLang 在固定融合设置下依次执行 7、15、29、9 次前向，双卡 direct 实例依次执行 7、9、15、29 次。另一个单卡实例固定 `--fp8-projections ffn --sage-attention fp8`，分别执行 7 和 15 次前向。各实例共用各自的预加载模型，每次均完成 29 次调度更新。已核对队列、运行指标及成片帧数，未评估低精度画质。 |
| 队列与持久化 | L40S 实跑 22 帧任务 `swap_queue_022`。重复和忙时拒绝均未新增记录，宿主机与容器导出的请求一致。切换到 `direct` 后再次重启容器，任务查询、ID 去重和下载仍然有效，三次下载的 SHA-256 一致。 |
| 四卡并行 | 45 项中 38 通过，7 项要求 8 张可见 GPU，未运行。包含长序列及双卡、四卡通信。 |
| FFmpeg | 宿主与镜像均通过 5 组媒体测试，包括 105 帧双音轨、100 帧截取、6 种封装、分数帧率、奇数宽高和 VFR 拒绝。 |
| 真实 H3 与本机 Moto S3 | SGLang 单卡 `faster`，22 帧 MOV 输入，读对象、换脸、上传、下载和回调共约 50 秒。输出 1280×720、25 fps，两条 PCM 音轨内容哈希一致，起点分别为 0 和 0.12 秒。校验了繁忙拒绝、对象键、上传类型与下载文件。 |
| 真实本地调用 | 原生入口保留 1024×576 的默认 MP4。超时与主动取消后可重新提交，`source` 输出恢复为 1280×720。`direct` 单卡 `exact` 取前 17 帧，计算 22 帧，交付 17 帧。 |
| 容器 | 验证实例名、目录、端口、GPU 冲突、错误参数和卡数预检。两个实例分别运行，重启一个时另一个保持健康。 |

本次未连接真实腾讯云 COS、生产 MinIO 或外部业务回调地址。模拟 S3 可验证对象读写、命名和元数据，真实地域、鉴权、桶权限与出口连通性仍需在目标环境联调。
