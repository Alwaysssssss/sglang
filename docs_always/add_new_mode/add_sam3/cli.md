# 启动服务并跑通图片和视频

在仓库根目录执行。已用 Docker 启动的开发者直接从「等待服务就绪」开始。请求在宿主机发起，客户端只需 Bash、curl 和 Python 3 标准库。

## 原生环境启动

先完成 [Python 环境自检](env.md#安装和自检)。在终端 A 前台运行下列命令，保留日志。在同一仓库打开终端 B 发送请求。

```bash
export CUDA_VISIBLE_DEVICES=${SAM3_GPU:-0}
export SAM3_PORT=${SAM3_PORT:-30000}
export SGLANG_SAM3_OUTPUT_DIR="$PWD/resources/sam3/outputs/native/jobs"
sglang serve --model-path "$PWD/resources/sam3/checkpoints/sam3.pt" \
  --num-gpus 1 --host 127.0.0.1 --port "$SAM3_PORT"
```

## 等待服务就绪

默认端口为 30000。若改过端口，在客户端终端也设置 `SAM3_PORT`。以下步骤复用同一客户端终端，响应保存在本次新建的目录。

```bash
export SAM3_URL="http://127.0.0.1:${SAM3_PORT:-30000}"
mkdir -p resources/sam3/outputs
export SAM3_RUN=$(mktemp -d "$PWD/resources/sam3/outputs/client-XXXXXXXX")
python3 - <<'PY'
import json, os, time
from urllib.error import URLError
from urllib.request import urlopen

url = os.environ["SAM3_URL"] + "/healthz"
for _ in range(120):
    try:
        with urlopen(url, timeout=2) as r:
            if json.load(r) == "OK":
                print("SAM3 ready", url)
                break
    except (URLError, TimeoutError, ConnectionError):
        pass
    time.sleep(2)
else:
    raise SystemExit("健康检查超时，请检查服务启动日志和端口")
PY
```

## 图片分割

请求以文本 `truck` 寻找卡车，同步返回像素坐标框、分数，以及 NPZ 和预览图的路径。`imagePath` 和下文的 `videoPath` 均相对于**服务进程**的工作目录。

```bash
curl -fsS "$SAM3_URL/imageMask" -H 'Content-Type: application/json' -d '{
  "mode": "concept", "imagePath": "resources/sam3/assets/images/truck.jpg",
  "prompt": {"text": "truck"}, "outputs": ["npz", "overlay"]
}' -o "$SAM3_RUN/image.json" &&
python3 - "$SAM3_RUN/image.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r["size"] == [1200, 1800] and r["objects"], r
print("检测到", len(r["objects"]), "个对象，首个框", r["objects"][0]["bbox"])
print("预览图", r["artifacts"]["overlay"])
PY
```

## 视频分割

跟踪首帧框中的对象 1。`[0, 16)` 表示从第 0 帧到第 15 帧。每次执行都会生成新的任务 ID。客户端先检查提交返回的业务码，再轮询到终态。

```bash
export TASK_ID="bedroom-$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
curl -fsS "$SAM3_URL/videoMask" -H 'Content-Type: application/json' -d "{
  \"taskId\": \"$TASK_ID\", \"mode\": \"instance\",
  \"videoPath\": \"resources/sam3/assets/videos/bedroom.mp4\",
  \"scenes\": [[0, 16]],
  \"objects\": [{\"id\": 1, \"frame\": 0, \"box\": [134, 124, 307, 416]}],
  \"outputs\": [\"csv\", \"npz\"]
}" -o "$SAM3_RUN/submit.json" &&
python3 - <<'PY'
import json, os, time
from pathlib import Path
from urllib.request import urlopen

run = Path(os.environ["SAM3_RUN"])
submit = json.loads((run / "submit.json").read_text())
if submit["code"] != 0:
    raise SystemExit(f"提交未受理 {submit}")
url = os.environ["SAM3_URL"] + "/videoMask/" + os.environ["TASK_ID"]
for _ in range(120):
    with urlopen(url, timeout=10) as response:
        job = json.load(response)
    if job["status"] in ("succeeded", "failed", "cancelled"):
        (run / "video.json").write_text(json.dumps(job, indent=2))
        if job["status"] != "succeeded":
            raise SystemExit(job)
        assert job["frames"] == 16, job
        print("已完成", job["frames"], "帧", job["artifacts"])
        break
    time.sleep(2)
else:
    raise SystemExit(f"等待超时，继续查询 {url}")
PY
```

### 打开产物

直接运行服务时，响应中的绝对路径就在宿主机上。使用本指南的 Docker 命令时，容器中的 `/results` 对应宿主机 `$SAM3_OUTPUT`。下面检查预览 PNG、框 CSV 和 ZIP 内的 16 个绝对帧号，并打印可在宿主机打开的路径。若换过终端，请恢复启动时的 `SAM3_OUTPUT` 和请求时的 `SAM3_RUN`。

```bash
python3 - <<'PY'
import json, os, zipfile
from pathlib import Path

run = Path(os.environ["SAM3_RUN"])
def artifact(response, key):
    path = Path(json.loads((run / response).read_text())["artifacts"][key])
    if path.is_relative_to("/results"):
        path = Path(os.environ["SAM3_OUTPUT"]) / path.relative_to("/results")
    assert path.is_file() and path.stat().st_size, path
    print(path)
    return path

artifact("image.json", "overlay")
artifact("image.json", "npz")
artifact("video.json", "bboxs")
with zipfile.ZipFile(artifact("video.json", "npz")) as frames:
    assert sorted(frames.namelist()) == [f"{i:08}.npz" for i in range(16)]
    print("16 帧产物完整")
PY
```

### 查询或取消运行中的任务

`GET /videoMask/$TASK_ID` 查询单个任务。`DELETE /videoMask/$TASK_ID` 用于仍在处理的任务，随后查询可看到 `cancelled`。返回 `code=2` 表示当前有视频正在运行，等待其结束后重新提交。SAM2 兼容请求省略 `mode`。更多提示、对象存储和回调字段见[接口说明](sam3-serving.md#接口)。

## 与原始 SAM3 做 GPU 对齐

Docker 用户执行 [容器内对齐命令](docker.md#对齐与停止)。原生用户在服务运行期间、已激活的服务环境中执行以下命令。基准和客户端必须能打开服务端的媒体路径及产物路径。

```bash
python scripts/sam3_alignment.py --url "$SAM3_URL" \
  --assets resources/sam3/assets --reference resources/sam3/reference/gpu \
  --output "$SAM3_RUN/alignment"
```

成功时脚本退出码为 0，报告 `alignment.json` 中 7 个用例均为 `passed: true`。L40S 验收覆盖 39 帧、60 个逐帧实例，最低 IoU 为 1.0，框和分数的最大偏差均为 0。原生服务用终端 A 的 Ctrl+C 停止。[逐例验证记录](sam3-serving.md#gpu-验证记录)
