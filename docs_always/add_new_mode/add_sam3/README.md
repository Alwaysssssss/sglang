# 第一次运行 SGLang SAM3

部署人员见[容器启动与镜像交付](docker.md)，应用开发者见[完整 SAM3 HTTP 接口与实际效果图](api.md)。

本指南带你在一张 GPU 上启动本仓库的 SAM3 服务，用一张卡车图片生成掩码，再跟踪一段卧室视频里的目标。跑通的标志是能在宿主机打开图片预览，并取得包含 16 帧掩码的 ZIP。两个示例都读取本地文件，无需配置对象存储或回调服务。

## 1. 准备源码和资源

使用包含 SAM3 迁移代码的 SGLang 工作树。项目 GPU 机器上的共享工作树位于下方路径。在自己的 checkout 上，把第一行路径换成自己的仓库根目录。宿主机示例使用 Bash、curl 和 Python 3.9 或更高版本。

```bash
cd /afs-mt/shanhai-ai/zhouhao6/zhouhao6/VideoEdit/sglang
(
  set -eu
  for file in python/sglang/multimodal_gen/runtime/sam3/api.py \
              scripts/sam3_alignment.py \
              resources/sam3/checkpoints/sam3.pt \
              resources/sam3/assets/images/truck.jpg \
              resources/sam3/assets/videos/bedroom.mp4; do
    test -s "$file" || { echo "缺少 $file" >&2; exit 1; }
  done
  echo '9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e  resources/sam3/checkpoints/sam3.pt' | sha256sum -c -
  nvidia-smi --query-gpu=index,name,memory.free --format=csv
)
```

成功时显示 `resources/sam3/checkpoints/sam3.pt: OK` 和可见 GPU。权重约 3.45 GB，首次计算校验值需要读取整个文件。选择一张空闲卡，例如在启动前执行 `export SAM3_GPU=0`。若默认端口已占用，可执行 `export SAM3_PORT=31000`。

新克隆的仓库需要另行准备权重和媒体，Docker 启动脚本会自动构建运行环境。可从共享工作区[复制验收资源](docker.md#在另一台机器复用验收环境)，也可按[资源来源](env.md#获取权重与样例)自行下载。仅在做逐像素对齐时才需要 `resources/sam3/reference/gpu/`。

## 2. 启动一个服务

| 手头的环境 | 下一步 |
| --- | --- |
| 已配置 Docker 和 NVIDIA Container Toolkit 的 GPU 机器 | 执行 [Docker 构建并启动](docker.md#在项目-gpu-机器上启动)。离线交付机可直接[导入独立镜像](docker.md#构建和交付独立镜像)。 |
| 自己的 Linux x86_64 GPU 开发机 | 完成 [原生环境安装和自检](env.md#安装和自检)，再按 [原生环境启动](cli.md#原生环境启动) 在终端 A 保持服务运行。 |
| 仅有 CPU，希望核对迁移结果 | 在匹配的 CPU 环境中运行 [离线 CPU 回归](env.md#离线-cpu-回归)。这条路径在进程内调用接口。 |

## 3. 发请求并查看结果

从 [等待服务就绪](cli.md#等待服务就绪) 开始，在同一客户端终端按顺序执行四个命令块。

| 步骤 | 成功时看到什么 |
| --- | --- |
| [健康检查](cli.md#等待服务就绪) | `SAM3 ready`，服务完成模型加载和预热。 |
| [图片分割](cli.md#图片分割) | 检测到卡车，响应中有像素坐标框和 `overlay.png` 路径。 |
| [视频分割](cli.md#视频分割) | 提交返回业务码 0，轮询到 `succeeded`，返回 16 帧及产物路径。 |
| [打开产物](cli.md#打开产物) | 输出可在宿主机打开的图片、CSV、ZIP 路径，以及「16 帧产物完整」。 |

需要验收算法精度时，再执行 [GPU 对齐](cli.md#与原始-sam3-做-gpu-对齐)。开发时查阅 [接口、坐标与推理阶段](sam3-serving.md) 和 [单卡性能对比](performance.md)。结束后按 [Docker 停止步骤](docker.md#对齐与停止) 或在原生服务终端按 Ctrl+C。

2026-12-04 在单张 L40S 上验证了基于 SGLang v0.5.10 自动构建的镜像。项目模式和独立模式均通过健康检查，独立模式在 `truck.jpg` 中检测到 1 个目标，并在 `bedroom.mp4` 中完成 16 帧跟踪。

2026-12-01 的迁移验收使用当时的容器环境和单张 L40S。项目挂载模式和独立镜像均通过健康检查、双车轮分割、16 帧视频跟踪、忙时拒绝和取消。项目模式另通过 6 项接口契约测试。重放 7 组 GPU 基准的 39 帧、60 个对象观测，掩码差异像素、最大框坐标差和最大分数差均为 0。图片与视频请求的实际输出见[接口效果图](api.md)。

## 常见问题

| 现象 | 检查与处理 |
| --- | --- |
| Docker 构建或镜像检查失败 | 首次构建检查 Docker Hub 和 Python 包源的连通性。离线启动前先用 `docker load` 导入镜像，并核对 `SAM3_IMAGE` 标签。 |
| 端口绑定失败或健康检查超时 | 先看 `docker ps -a` 和 `docker logs --tail 100 "$SAM3_CONTAINER"`，原生启动查看终端 A。核对 GPU 空闲显存、权重校验值和客户端端口。 |
| 服务能访问，`/healthz` 却返回 404 | 确认该端口运行的是本分支的 `sglang serve`，模型文件名为 `sam3.pt`，启动日志中有 `Sam3Pipeline`。 |
| 请求提示找不到输入或产物 | 服务以工作目录解析相对路径。Docker 容器内可用 `docker exec "$SAM3_CONTAINER" ls /work/resources/sam3/assets/videos/bedroom.mp4` 核对输入；宿主机用 CLI 的「打开产物」步骤转换输出路径。 |
| 视频提交 HTTP 200，但业务码为 2 | 已有视频任务在运行。等该任务进入终态后，以新的 `taskId` 重新提交。 |
| `VideoDecoder` 报动态库错误，或 `sgl_kernel` 报未定义符号 | 在服务使用的 Python 环境中执行 [依赖自检](env.md#安装和自检)，检查 FFmpeg 共享库以及 torch 与内核的版本组合。 |
