# SAM3 容器部署与启动

一个容器运行一个 HTTP 服务、一个 scheduler 和一个 GPU worker。图片同步返回，视频在后台执行。部署前准备 Linux x86_64、Docker、NVIDIA Container Toolkit、支持 CUDA 12.8 的驱动和一张空闲 GPU。项目验证使用 L40S。权重固定放在 `resources/sam3/checkpoints/sam3.pt`，部署脚本将其只读挂载。获取权重和校验值见[环境说明](env.md)。

## 在项目 GPU 机器上启动

在仓库根目录执行以下命令。项目模式需要本机已有 `vsr3:20261117` 和下节列出的四个依赖目录。

```bash
export SAM3_GPU=0 SAM3_PORT=30000 SAM3_CONTAINER=sam3-dev
export SAM3_OUTPUT="$PWD/resources/sam3/outputs/$SAM3_CONTAINER"
scripts/start_sam3_container.sh
docker logs --tail 50 "$SAM3_CONTAINER"
```

脚本返回容器 ID 后，模型仍需加载和预热。以下命令等待就绪，最多约五分钟。成功响应为 JSON 字符串 `"OK"`。

```bash
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
export NO_PROXY="$no_proxy"
curl -fsS --retry 120 --retry-delay 2 --retry-all-errors --max-time 2 \
  --retry-max-time 300 "http://127.0.0.1:$SAM3_PORT/healthz"
```

接着运行[图片、视频和产物验收示例](cli.md#等待服务就绪)。本地文件随容器挂载，业务调用方式和对象存储参数见[应用层 HTTP 接口](api.md)。

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `SAM3_RUNTIME` | `project` | 项目机挂载源码和依赖。交付镜像设为 `standalone`。 |
| `SAM3_IMAGE` | 项目模式 `vsr3:20261117`，独立模式 `sglang-sam3:local` | 使用已加载的镜像标签。 |
| `SAM3_CONTAINER` | `sam3-dev` | 容器名，用于日志、重启和停止。已有同名容器时 Docker 会报告冲突。 |
| `SAM3_GPU` | `0` | 暴露给容器的单张宿主机 GPU 编号。 |
| `SAM3_PORT`、`SAM3_BIND` | `30000`、`127.0.0.1` | 宿主机监听端口和地址。跨机应用可绑定业务网卡 IP，在可信网络内访问。接口允许读取服务端路径。 |
| `SAM3_OUTPUT` | `$PWD/resources/sam3/outputs/$SAM3_CONTAINER`（仓库根目录） | 宿主机可写目录，映射为 `/results`；请求产物在 `jobs/`。 |
| `SGLANG_SAM3_CALLBACK_TEMPLATE` | 旧协议的 FlowCut 地址 | 旧视频未传回调时使用。可设为空字符串关闭默认回调。 |

服务以宿主机当前 UID/GID 运行。将输入媒体放入 `resources/sam3/assets/`，请求中使用 `resources/sam3/assets/...` 或容器绝对路径。宿主机的 `config/` 如存在，会只读挂载到 `/work/config`，可放置服务端对象存储配置。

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

复制完成后执行上面的启动脚本。若使用原生 Python 环境，按 [env.md](env.md) 安装本分支。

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

## 构建和交付独立镜像

在具备项目验收环境的源机器执行。构建脚本仅发送运行源码、许可证、验收依赖、入口和对齐脚本。权重、媒体、配置凭据及历史输出均通过运行时挂载提供。

```bash
scripts/build_sam3_image.sh
docker save -o resources/sam3/sglang-sam3.tar sglang-sam3:local
```

将镜像 tar、`scripts/start_sam3_container.sh`、权重及需要的素材复制到交付机，保留脚本和资源在仓库中的相对目录结构。在交付目录根执行以下命令。独立模式使用镜像内的应用和依赖。构建时可用 `SAM3_IMAGE` 指定产物标签，`SAM3_BASE_IMAGE` 指定具有相同 Python、CUDA 和 FFmpeg 布局的验收底图。

```bash
docker load -i resources/sam3/sglang-sam3.tar
export SAM3_RUNTIME=standalone SAM3_GPU=0 SAM3_PORT=30000 SAM3_CONTAINER=sam3-prod
export SAM3_OUTPUT="$PWD/resources/sam3/outputs/$SAM3_CONTAINER"
scripts/start_sam3_container.sh
```

使用上文的健康检查和 CLI 示例验收。运行中查看日志用 `docker logs -f "$SAM3_CONTAINER"`。保留配置重启用 `docker restart "$SAM3_CONTAINER"`。服务重启会清空内存中的视频状态，本地产物仍在宿主机输出目录。
