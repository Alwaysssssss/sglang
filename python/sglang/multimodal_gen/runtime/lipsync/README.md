# X-Dub 唇形同步推理

在 Linux CUDA 环境中，从仓库根目录执行 `pip install -e 'python[lipsync]'`，并将 FFmpeg 加入 PATH。

将以下权重放在同一目录，启动参数指向其中的 DiT 文件。

```text
checkpoints/
├── X-Dub_model.safetensors
├── Wan2.2_VAE.safetensors
├── models_t5_umt5-xxl-enc-bf16.safetensors
├── umt5-xxl/
├── wav2vec2-base-960h/
├── whisper/large-v2.pt
└── talknet/sfd_face.pth
```

```bash
sglang serve --model-type diffusion \
  --model-path /absolute/path/checkpoints/X-Dub_model.safetensors \
  --pipeline-class-name XDubPipeline --num-gpus 1 \
  --output-path ./outputs --host 127.0.0.1 --port 30000
```

三卡模式使用 `--num-gpus 3`，三个 worker 分别计算无条件、参考画面、参考画面加音频的 CFG 分支。可通过 `CUDA_VISIBLE_DEVICES` 选择 GPU。DiT、VAE 和文本编码器默认按阶段调入显存，`LIP_VRAM_OFFLOAD=0` 可使权重常驻 GPU。

```bash
curl http://127.0.0.1:30000/health
curl -X POST http://127.0.0.1:30000/xdub/sync \
  -H 'Content-Type: application/json' \
  -d '{"video":"/absolute/path/input.mp4","audio":"/absolute/path/voice.wav","frames":77,"steps":30,"seed":42}'
```

视频和可选的音频使用服务端可读的绝对路径。省略 `audio` 时使用视频音轨。每次处理开头最多 `frames` 帧，取值 1–282，默认 282。自动模式跟踪首帧最大人脸，也可以传入固定的 `bbox`，顺序为左、上、右、下。自动检测从 `LIP_TALKNET_DIR` 或权重旁的 `talknet/` 读取 S3FD 权重，缺失时尝试下载。

返回的 `output_path` 指向包含音轨的 MP4，保留输入帧的显示时间。设置 `trace: true` 可通过 `trace_path` 取得逐窗口张量和输出帧的校验摘要。

## 多人讲话检测

`POST /xdub/detect` 在同一个服务上执行全视频 S3FD 人脸跟踪和 TalkNet 活跃讲话人评分。将 `pretrain_TalkSet.model` 与 `sfd_face.pth` 放在同一权重目录。可传 `audio` 指定与画面对齐的原始讲话音频；默认使用视频音轨。可选的 `clips` 使用秒数，包含起点、排除终点。

```bash
curl -X POST http://127.0.0.1:30000/xdub/detect \
  -H 'Content-Type: application/json' \
  -d '{"video":"/absolute/path/input.mp4","clips":[{"startTime":0,"endTime":2.5}]}'
```

检测结果直接随 HTTP 响应返回。每个 `faces[i]` 包含 PNG 预览图（`preview`，data URL）和逐帧轨迹（`track`）。轨迹包含视频路径、时间轴签名、从 0 开始的起始帧和连续的裁剪框。每个片段的 `scores` 按 `faces` 下标排列，`faceNumber` 为分数最高的人脸下标，-1 表示该片段无人脸覆盖。

同步时，将选中的 `faces[i].track` 原样作为 `track` 传入。以下示例使用第一个片段推荐的人脸；无人脸覆盖时跳过同步。

```python
import requests

base = "http://127.0.0.1:30000/xdub"
video = "/absolute/path/input.mp4"
response = requests.post(f"{base}/detect", json={
    "video": video, "clips": [{"startTime": 0, "endTime": 2.5}],
})
response.raise_for_status()
detection = response.json()
face = detection["clips"][0]["faceNumber"]
if face >= 0:
    response = requests.post(f"{base}/sync", json={
        "video": video, "audio": "/absolute/path/voice.wav",
        "track": detection["faces"][face]["track"],
    })
    response.raise_for_status()
    print(response.json()["output_path"])
```

同步会校验视频路径和时间轴，轨迹两端以最近的框延伸。省略 `track` 时仍可使用固定 `bbox` 或自动跟踪。跨服务实例调用时，两个实例须能读取相同路径的视频。
