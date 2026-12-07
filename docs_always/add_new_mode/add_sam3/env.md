# SAM3 运行环境

第一次运行见[开发者快速上手](README.md)。当前 Docker 镜像使用 Python 3.12.3、PyTorch 2.9.1+cu129、torchvision 0.24.1+cu129、sglang-kernel 0.4.1、TorchCodec 0.9.1 和系统 FFmpeg 6.1.1。下表记录历史迁移验收环境，原生安装示例沿用表中的版本。[Docker 构建与启动](docker.md)

## 已验证的 GPU 配置

| 项目 | 迁移验收配置 |
|---|---|
| 平台 | Linux x86_64，Python 3.11，单个服务使用一张 NVIDIA L40S |
| 推理环境 | PyTorch 2.9.1+cu128，CUDA 12.8 构建，BF16 |
| 框架 GPU 内核 | `sglang-kernel==0.4.1` |
| 图像和视频 | torchvision 0.24.1、TorchCodec 0.9.1、FFmpeg 7.1 共享库 |
| 原始 SAM3 版本 | `ae8591cc61ee4582f8ba7b0ed07f78de376e2462` |
| 权重 | 文件名 `sam3.pt`，验收文件 SHA-256 为 `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |

服务通过文件名 `sam3.pt` 选择 `Sam3Pipeline`。图像模型和视频 tracker 读取同一份权重。上游模型、分词词表、许可证和服务适配代码随 SGLang wheel 发布，部署时另行提供权重。[运行时代码](../../../python/sglang/multimodal_gen/runtime/sam3) · [依赖和打包配置](../../../python/pyproject.toml)

## 仓库本地资源

| 相对于仓库根目录的路径 | 内容 |
|---|---|
| `resources/sam3/checkpoints/sam3.pt` | 服务启动和离线回归共用的权重 |
| `resources/sam3/assets/images/` | 上游的三张测试图像，含 `truck.jpg`、`groceries.jpg` 和 `test_image.jpg` |
| `resources/sam3/assets/videos/` | `bedroom.mp4` 和 `0001/` 下的 270 张连续 JPEG 帧 |
| `resources/sam3/assets/veval/toy_gt_and_pred/` | 视频评估样例的真值、预测和评分结果 JSON |
| `resources/sam3/assets/cases/` | 上游部署示例的 26 组提示配置。媒体路径相对于配置文件，二值掩码示例使用 `../masks/first.png` |
| `resources/sam3/reference/gpu/` | 7 个原始 CUDA/BF16 用例的输入配置和期望输出，PyTorch 2.9.1 |
| `resources/sam3/reference/cpu-torch2.11/` | 同一组用例的 CPU/FP32 基准，PyTorch 2.11.0 |

素材目录包含上游 `assets/` 的全部 284 个文件，根目录保留了上游的 GIF、示意图和数据集说明图。另有本地首帧掩码和两份提示配置，共 287 个文件。已有同精度推理对齐记录覆盖 `reference/` 中的 7 个用例。

## 获取权重与样例

Git 忽略了 `resources/sam3/`。项目验收工作区中有完整资源，换机时可以按 [资源复制命令](docker.md#在另一台机器复用验收环境) 取得。图片与视频冒烟测试需要权重和两个媒体文件。七例 GPU 数值对齐还需 `assets/masks/first.png` 及整份 `reference/gpu/`。

单独准备权重时，先用自己的账号在官方模型页申请访问权限。安装 Hugging Face CLI 后执行下列命令，下载原生 predictor 使用的 `sam3.pt`。验收使用的文件大小为 3,450,062,241 字节，下载后运行 [SHA-256 检查](README.md#1-准备源码和资源)。[官方权重](https://huggingface.co/facebook/sam3)

```bash
hf auth login
hf download facebook/sam3 sam3.pt --local-dir resources/sam3/checkpoints
```

两个首次请求使用上游仓库的 `assets/images/truck.jpg` 和 `assets/videos/bedroom.mp4`。如已有原始 SAM3 checkout，将它们放到本项目的同名相对目录。团队生成的 NPZ 精度基准从项目验收资源取得。[上游源码与素材](https://github.com/facebookresearch/sam3)

```bash
: "${SAM3_ORIGINAL:?请设置原始 SAM3 仓库根目录}"
mkdir -p resources/sam3/assets/{images,videos}
cp "$SAM3_ORIGINAL/assets/images/truck.jpg" resources/sam3/assets/images/
cp "$SAM3_ORIGINAL/assets/videos/bedroom.mp4" resources/sam3/assets/videos/
```

## 安装和自检

Docker 路径已包含配套依赖。以下为**原生安装**，从仓库根目录操作，使用一张可见的 NVIDIA GPU。示例用 Conda 提供 Python 3.11 和 FFmpeg 7.1 的共享库；CUDA 扩展如需本地编译，环境还需匹配的 CUDA 编译工具链。

```bash
conda create -y -p "$PWD/.local/sam3-native" -c conda-forge python=3.11 ffmpeg=7.1 pip
conda activate "$PWD/.local/sam3-native"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e 'python[diffusion]'
```

在启动服务的同一终端执行自检，覆盖 GPU、SGLang 内核、分词词表和视频解码。预期输出包括 `2.9.1+cu128`、GPU 名称、`BF16 True` 以及首帧形状 `(3, 540, 960)`。通过后运行 [原生单卡启动命令](cli.md#原生环境启动)。

```bash
python - <<'PYENV'
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

import sgl_kernel
import torch
from sglang.multimodal_gen.runtime import sam3
from torchcodec.decoders import VideoDecoder

print("SAM3 源码", sam3.__file__)
print("torch", torch.__version__, "CUDA", torch.version.cuda)
assert torch.cuda.is_available(), "当前 Python 看不到 GPU"
print("GPU", torch.cuda.get_device_name(0), "BF16", torch.cuda.is_bf16_supported())
print("sglang-kernel", version("sglang-kernel"), "torchcodec", version("torchcodec"))
assert (files(sam3) / "upstream/assets/bpe_simple_vocab_16e6.txt.gz").is_file()
assert Path("resources/sam3/checkpoints/sam3.pt").is_file()
decoder = VideoDecoder("resources/sam3/assets/videos/bedroom.mp4", device="cpu")
print("视频首帧", tuple(decoder[0].shape))
PYENV
```

若 `sgl_kernel` 报 `undefined symbol`，先核对实际导入的 torch、内核 wheel 和表中的版本。本机底图自带的 torch 2.11 与验收内核组合曾触发该错误。若 `VideoDecoder` 报 `libavcodec` 或 `libavutil` 加载失败，运行 `ls "$CONDA_PREFIX"/lib/libavcodec.so*`，核对 FFmpeg 共享库及当前终端的 `LD_LIBRARY_PATH`。

## 路径和环境变量

| 配置 | 用途 |
|---|---|
| `CUDA_VISIBLE_DEVICES` | 选择物理 GPU，例如 `0`。启动参数使用 `--num-gpus 1`。 |
| `SGLANG_SAM3_DB_PATH` | 原生启动默认为输出目录下的 `.state/tasks.sqlite3`。在共享文件系统部署时显式指定本机持久磁盘路径，每个实例独占一个库。 |
| `SGLANG_SAM3_OUTPUT_DIR` | 可写的本地产物和任务工作目录，默认 `outputs/sam3`。HTTP 进程与 worker 共享。 |
| `SGLANG_SAM3_STORAGE_CONFIG_DIR` | 使用对象存储并省略请求中的 `minioConfig` 时，读取该目录下的 `mos.json` 或 `cos.json`。默认目录为 `config`，两种文件均读取 `mos` 配置节。 |
| `SGLANG_SAM3_CALLBACK_TEMPLATE` | 旧视频请求省略 `callbackUrl` 时使用的回调地址模板，`{taskId}` 替换为经过 URL 编码的任务 ID。 |

请求中的 `imagePath`、`videoPath`、`mask_path` 均按服务端文件系统解释。使用对象存储时，`imageUrl`、`videoUrl`、`maskUrl` 填 bucket 内的对象 key。

## 离线 CPU 回归

已取得项目 CPU 基准且具备 PyTorch 2.11.0 CPU/FP32 验收依赖时，可以先跑一个图片用例。成功时退出码为 0，输出目录生成 `alignment.json`。

```bash
CUDA_VISIBLE_DEVICES="" python scripts/sam3_alignment.py \
  --cpu-checkpoint resources/sam3/checkpoints/sam3.pt \
  --assets resources/sam3/assets --reference resources/sam3/reference/cpu-torch2.11 \
  --case truck_concept_text_box --output resources/sam3/outputs/cpu-alignment
```

没有 GPU 时，可用同版本 PyTorch 和同一权重生成原始 CPU/FP32 基准，再用 `scripts/sam3_alignment.py --cpu-checkpoint` 在进程内验证迁移实现。CPU 与 GPU 分别使用各自的同设备、同精度基准。历史的最低 IoU 0.984084 和最大框偏差 17 px 来自 CPU/FP32 对比旧 CUDA/BF16 产物。完整命令见 [原始算法对齐](sam3-serving.md#原始算法对齐)。
