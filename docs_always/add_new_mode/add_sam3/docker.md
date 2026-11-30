# 用 Docker 启动 SAM3

## 在项目 GPU 机器上启动

以下命令在宿主机的 Bash 中执行。需要 Docker、NVIDIA Container Toolkit、一张空闲 GPU，以及项目验收用的镜像和四个 Python 依赖目录。共享工作区已经备齐这些文件。第一次运行请先按 [README 的资源检查](README.md#1-准备源码和资源) 核对模型与素材。

```bash
cd "$(git rev-parse --show-toplevel)"
export SAM3_IMAGE=vsr3:20261117
export SAM3_GPU=${SAM3_GPU:-0}
export SAM3_PORT=${SAM3_PORT:-30000}
export SAM3_CONTAINER=${SAM3_CONTAINER:-sam3-dev}
export SAM3_OUTPUT="$PWD/resources/sam3/outputs/$SAM3_CONTAINER"
(
  set -eu
  docker image inspect "$SAM3_IMAGE" >/dev/null
  for dir in .local/sam3-gpu/{torch29,compat,deps} .local/sam3-test/deps; do
    test -d "$dir" || { echo "缺少验收依赖目录 $dir" >&2; exit 1; }
  done
  docker run --rm --gpus "device=$SAM3_GPU" "$SAM3_IMAGE" nvidia-smi -L
  mkdir -p "$SAM3_OUTPUT"
  docker run -d --name "$SAM3_CONTAINER" --gpus "device=$SAM3_GPU" --shm-size=12g \
    -p "127.0.0.1:$SAM3_PORT:30000" -w /work --user "$(id -u):$(id -g)" \
    -v "$PWD:/work:ro" -v "$SAM3_OUTPUT:/results" \
    -e USER=sam3 -e LOGNAME=sam3 -e HOME=/results -e XDG_CACHE_HOME=/results/.cache -e PYTHONDONTWRITEBYTECODE=1 \
    -e SGLANG_SAM3_OUTPUT_DIR=/results/jobs \
    -e PYTHONPATH=/work/.local/sam3-gpu/torch29:/work/.local/sam3-gpu/compat:/work/.local/sam3-gpu/deps:/work/python:/work/.local/sam3-test/deps \
    --entrypoint bash "$SAM3_IMAGE" -ec '
      for dir in /opt/conda/lib/python3.11/site-packages/nvidia/*/lib; do
        LD_LIBRARY_PATH="$dir:${LD_LIBRARY_PATH:-}"
      done
      export LD_LIBRARY_PATH="/usr/local/ffmpeg7.1/lib:$LD_LIBRARY_PATH"
      exec python -u -c "from sglang.cli.main import main; main()" serve \
        --model-path resources/sam3/checkpoints/sam3.pt --num-gpus 1 \
        --host 0.0.0.0 --port 30000'
)
```

该命令通过本分支的 Python 入口调用 `sglang serve`。容器从 `/work` 读取源码、权重和媒体，在 `/results` 写入缓存和任务产物。保持当前终端，继续执行 [等待服务就绪、图片与视频请求](cli.md#等待服务就绪)。若服务提前退出，运行 `docker logs --tail 100 "$SAM3_CONTAINER"` 查看第一条异常。

## 在另一台机器复用验收环境

验收底图和四个依赖目录需要一起交付。接收机应具备相同的 Linux x86_64 平台、可运行 CUDA 12.8 工作负载的 NVIDIA 驱动和 Docker GPU 支持。可在源机器用 `docker save vsr3:20261117 -o /交付目录/vsr3.tar` 导出镜像，在目标机器用 `docker load -i /交付目录/vsr3.tar` 导入。该底图体积较大，传输前检查可用空间。

将含 SAM3 迁移的源码放到目标机，在仓库根目录执行下例。`SAM3_SOURCE_REPO` 指向可读取的源工作区，可使用本地绝对路径或 rsync 的 `用户@主机:/仓库路径` 形式。

```bash
: "${SAM3_SOURCE_REPO:?请设置含验收依赖和资源的源仓库路径}"
for dir in .local/sam3-gpu/{torch29,compat,deps} .local/sam3-test/deps \
           resources/sam3/{checkpoints,assets,reference/gpu}; do
  mkdir -p "$dir"
  rsync -a "$SAM3_SOURCE_REPO/$dir/" "$dir/"
done
```

复制完成后执行上面的资源检查和 Docker 启动命令。若使用原生 Python 环境，按 [env.md](env.md) 安装本分支。

## 对齐与停止

以下命令在启动容器的宿主机终端运行。比较脚本在容器内执行，以便用服务返回的绝对路径打开两端产物。

```bash
docker exec "$SAM3_CONTAINER" python scripts/sam3_alignment.py \
  --url http://127.0.0.1:30000 --assets resources/sam3/assets \
  --reference resources/sam3/reference/gpu --output /results/alignment
cat "$SAM3_OUTPUT/alignment/alignment.json"
```

完成图片、视频和对齐验证后释放 GPU。输入和结果在宿主机磁盘上。

```bash
docker stop "$SAM3_CONTAINER" && docker rm "$SAM3_CONTAINER"
```

## 可选：把本分支打入已有部署镜像

已有 **Python 3.11、完整 SGLang diffusion 依赖、配套 GPU 内核和 FFmpeg 共享库** 的基础镜像时，可以构建独立的 `sglang-sam3:local`。这里的基础镜像要能在自己的 Python 环境中导入 `torchcodec.decoders.VideoDecoder`。项目的裸 `vsr3:20261117` 还需要上文四个依赖目录。以下命令创建只包含源码、许可证和对齐脚本的构建上下文，避免把模型权重和历史输出发送给 Docker。

```bash
: "${SAM3_BASE_IMAGE:?请设置已配好 diffusion 和 FFmpeg 的基础镜像}"
mkdir -p .local
SAM3_BUILD=$(mktemp -d "$PWD/.local/sam3-build-XXXXXXXX")
mkdir -p "$SAM3_BUILD/python" "$SAM3_BUILD/scripts"
cp python/pyproject.toml LICENSE README.md "$SAM3_BUILD/python/"
cp -R python/sglang "$SAM3_BUILD/python/"
cp scripts/sam3_alignment.py "$SAM3_BUILD/scripts/"
docker build --build-arg SAM3_BASE_IMAGE="$SAM3_BASE_IMAGE" \
  -t sglang-sam3:local -f - "$SAM3_BUILD" <<'DOCKERFILE'
ARG SAM3_BASE_IMAGE
FROM ${SAM3_BASE_IMAGE}
WORKDIR /work
COPY python/ ./python/
COPY scripts/ ./scripts/
RUN python -m pip install iopath pycocotools \
 && python -m pip install --no-deps --force-reinstall ./python \
 && python -c 'from torchcodec.decoders import VideoDecoder; from sglang.multimodal_gen.runtime.sam3 import api'
ENTRYPOINT ["sglang", "serve"]
DOCKERFILE
```

用构建出的镜像启动时，权重和素材仍由宿主机提供。以下命令是上方开发容器的另一种启动方式。启动后使用相同的健康检查、图片、视频、对齐和停止步骤。

```bash
export SAM3_CONTAINER=${SAM3_CONTAINER:-sam3-dev}
export SAM3_OUTPUT="$PWD/resources/sam3/outputs/$SAM3_CONTAINER"
mkdir -p "$SAM3_OUTPUT"
docker run -d --name "$SAM3_CONTAINER" --gpus "device=${SAM3_GPU:-0}" --shm-size=12g \
  -p "127.0.0.1:${SAM3_PORT:-30000}:30000" --user "$(id -u):$(id -g)" \
  -e HOME=/results -e USER=sam3 -e LOGNAME=sam3 -e SGLANG_SAM3_OUTPUT_DIR=/results/jobs \
  -v "$PWD/resources/sam3:/work/resources/sam3:ro" -v "$SAM3_OUTPUT:/results" \
  sglang-sam3:local --model-path resources/sam3/checkpoints/sam3.pt \
  --num-gpus 1 --host 0.0.0.0 --port 30000
```
