# 在 SGLang 中运行 Wan DMD 视频擦除

`VideoErasePipeline` 支持两套 Wan2.2 TI2V 5B 蒸馏权重。选择服务实例即可切换模型，继续提交原有的 [V3 请求](API.md)。两套模型均支持[窗口内掩码稳定](API.md#掩码裁剪与合成)，默认关闭。

| 启动参数 | 生成器目录 | 原工程配置 | 默认物理 GPU |
| --- | --- | --- | --- |
| `dmd` | `database_onlygen_step600` | `configs/infer.py` | 0 |
| `dmd-try4` | `try4_step600` | `configs/infer_try4.py` | 3 |

## 构建与启动

在含有 `data_online` 和 `sglang` 的工作区根目录执行。构建环境与 FFmpeg 7.1 的准备方式见 [README](README.md#构建与启动)。基础镜像为 `hub.imgo.tv/argon/video_inpainting:0.2.7-slim`，构建生成本地标签 `hub.imgo.tv/argon/video_inpainting:0.2.7-slim-sglang`。

```bash
bash sglang/benchmark/erase/build.sh
python3 -B sglang/benchmark/erase/check_runtime.py

# 按需启动一个或两个实例，每个实例占用一张卡
GPU=0 PORT=7785 bash sglang/benchmark/erase/run.sh serve dmd
GPU=3 PORT=7786 bash sglang/benchmark/erase/run.sh serve dmd-try4
curl -fsS http://127.0.0.1:7785/healthz
curl -fsS http://127.0.0.1:7786/healthz
```

- `WEIGHTS` 默认取工作区的 `code_online/checkpoint-step00105000`，只读挂载到 `/weights`。需要 `model_index.json`、`tokenizer/`、`text_encoder/` 和 `vae/`。
- 生成器根目录 `DMD_ROOT` 默认为工作区的 `code_online/dmd`。脚本只读挂载所选子目录到 `/dmd`，从中加载 `generator.safetensors`。
- 独立部署只需镜像和上述权重。迁移到其他机器时，可将 `WEIGHTS`、`DMD_ROOT` 指向对应的宿主机绝对路径。需要服务端存储或提示词配置时，用 `ERASE_CONFIG_DIR` 指定[配置目录](API.md#存储与场景描述配置)。
- 两个模型均沿用原版默认种子 `SEED=24`。按 V3 行为记录请求的 `seed`，每个推理窗口使用服务级种子。当前实现每个实例限一张 GPU、4 步，使用完整去噪区间，CFG 固定为 1。`strength`、CFG 和 TeaCache 字段照常接收，均不改变 DMD 采样。DMD 关闭注意力量化和权重换出。
- 服务默认绑定回环地址。释放示例中的两个实例后，可在相同卡上执行回放。

```bash
docker stop sglang-erase-dmd sglang-erase-dmd-try4
docker rm sglang-erase-dmd sglang-erase-dmd-try4
```

## 两种对照方式

原工程的默认示例只取一个片段。为分别检验模型计算和完整请求，使用以下两种对照。各组内使用相同的视频、掩码、提示词和种子。

1. **原生片段**。`native` 调用外部 `examples/wan_eraser_dmd/infer.py` 的 `run`。读取归档视频、RLE 掩码和 `prompt.txt`，按原数据集的 640 宽高比档位缩放，从首帧取最多 81 帧，向下截到 `4n+1` 帧。关闭四宫格拼图，保存生成视频。`clips` 复用同一数据集、种子和编码器，调用迁移后的 [WanDMD](../../../python/sglang/multimodal_gen/runtime/erase/engine/wan/dmd.py)。这组检查模型本身的精度。
2. **V3 全片**。`reference` 在与服务相同的 V3 预处理、分窗、合成和混流流程中逐窗调用原工程的 `WanEraserPipeline`。`replay` 在断网容器中启动实际 SGLang 服务，把 `data_online/*/request.json` 原始字节发到 `POST /generate`。两端均按任务匹配本地输入，使用归档提示词或请求中的提示词。此组检查完整视频和音频，原版对照脚本覆盖归档中的单向任务。参考帧双向推理另由 `smoke` 检查。

只有离线对照命令 `native`、`clips` 和 `reference` 需要原项目源码。`DMD_PROJECT` 默认指向 `/afs-mt/shanhai-ai/jyutong/final/train6_1`，仅用于定位源码。离线对照与服务共用 `DMD_ROOT` 下的生成器权重。脚本只读挂载 `examples/`、`zuma/`、`thirdparty/utils_inference/src/`，用 uv 临时准备[原工程额外依赖](../../../benchmark/erase/dmd-reference-requirements.txt)。[对照脚本](../../../benchmark/erase/dmd_reference.py) 将原示例中的外部路径改为容器内挂载点，从 `text_encoder/config.json` 补齐当前 Zuma 加载器要求的配置。原工程源码和权重保持原样。

```bash
set -e
for model in dmd dmd-try4; do
    bash sglang/benchmark/erase/run.sh native "$model"
    bash sglang/benchmark/erase/run.sh clips "$model"
    python3 -B sglang/benchmark/erase/verify.py --model "$model" --clips \
        --csv "output/dmd/$model-clips.csv"

    bash sglang/benchmark/erase/run.sh reference "$model"
    bash sglang/benchmark/erase/run.sh replay "$model"
    python3 -B sglang/benchmark/erase/verify.py --model "$model" \
        --csv "output/dmd/$model-full.csv"
done

# 断网测试对象存储、回调、双向推理、并发拒绝与模型启停
GPU=6 bash sglang/benchmark/erase/run.sh smoke dmd
```

`CASES=01,08` 可限制样本，校验时对应使用 `--cases 01,08`。片段编号按本次的 `manifest.json` 确定。回放会跳过已有且设置匹配的成功任务。若要更换样本集合、代码或权重后重新测试，可在新工作区中链接 `data_online`，指定 `ERASE_WORKSPACE`、`WEIGHTS` 和 `DMD_ROOT`，再用 `verify.py --root` 指向该工作区。

| 结果目录 | 内容 |
| --- | --- |
| `output/dmd/native/<生成器目录>/`、`output/dmd/clips/<生成器目录>/` | 片段清单和 `sample_*.mp4` |
| `output/origin_dmd/`、`output/origin_dmd-try4/` | 原始模型接入 V3 处理流程的全片结果 |
| `output/sglang_dmd/`、`output/sglang_dmd-try4/` | SGLang 全片结果。每条包含 `result.mov` 或 `result.mp4` 及 `run.json` |
| `output/dmd/*-clips.csv`、`output/dmd/*-full.csv` | 逐条校验、整文件摘要和全片计时 |

## 计算与精度

[模型进程](../../../python/sglang/multimodal_gen/runtime/erase/worker.py) 使用控制端的 Python 3.12 和 PyTorch 2.14.1，通过独立的 [DMD 依赖目录](../../../benchmark/erase/dmd-requirements.txt) 加载 Diffusers 0.35.2 和 Transformers 4.57.3。SGLang 服务、回放和接口测试均无需挂载训练工程。

- [窗口处理](../../../python/sglang/multimodal_gen/runtime/erase/engine/wan/dmd_processor.py) 保留 V3 的掩码膨胀、区域裁剪、高分辨率分块、重叠与合成。窗口上限为 81 帧，默认重叠 9 帧。尾窗向上补至 `4n+1` 帧，写出时去掉补帧。按裁剪区域的高宽比选择 DMD 的 640 分辨率档位，生成后缩放回裁剪尺寸再合成。
- 严格加载生成器参数，文本编码器与生成器使用 BF16，VAE 使用 FP32。按原工程的精度处理旋转位置编码，使用 VAE 后验众数。掩码首帧重复 4 次，后续每 4 帧打包。生成器输入为 48 通道噪声、48 通道视频条件及 4 通道掩码。
- 以 `shift=5` 生成噪声序列 `[1, 15/16, 5/6, 5/8, 0]`，每步用 FP32 完成 Euler 更新，再转换为 BF16。VAE 解码后按原版规则舍入为 8 位像素。

## 2026-12-29 验收结果

先使用原始 DMD 示例运行 `data_online` 的 8 个样例，再进行迁移和对照。两种模型共比较 16 对原生片段和 16 对完整视频。每一对的整文件 SHA-256 都相同。以下数据衡量迁移前后的一致性，两个模型分别与各自的原版比较。

| 模型 | 片段数 / 帧数 | 全片数 / 帧数 | 最低逐帧 SSIM | 原版全片累计秒数 | SGLang 全片累计秒数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dmd` | 8 / 592 | 8 / 1209 | 1.000000 | 694.481 | 531.737 |
| `dmd-try4` | 8 / 592 | 8 / 1209 | 1.000000 | 709.844 | 531.849 |

[校验器](../../../benchmark/erase/verify.py) 用 FFmpeg 按输出像素格式核对逐帧哈希、时间戳、音频包及流属性，计算平均和最低逐帧 SSIM。任一帧 SSIM ≤ 0.99、帧数或时序不一致、音频包不同都会导致 DMD 校验失败。全片输出帧数与输入一致，包含 2560×1440 分块、带透明通道的 ProRes、PCM、AAC 和无音轨视频。样本 05 和 08 输入平均帧率接近 24，V3 两端均写为 24 fps。

原版全片在 L40S 6、7 卡上分别运行，SGLang 在 0、3 卡上分别运行。每个任务使用一张卡，计时范围包括模型就绪后的本地输入准备、推理、合成、混流和写出。测试期间有其他任务并行运行，累计秒数仅供估算。回放期间从第 02 条末尾开始采样，0、3 卡显存最高观测值分别为 40,819 和 40,915 MiB。

全量回放后调整了 4 步进度估算。最终镜像重新回放了两套权重的 01 样本，整文件仍一致。镜像检查核对了 110 个运行文件和回放容器的只读挂载。两套权重均通过接口测试，覆盖 121 帧参考帧双向推理、掩码合并、音轨、上传、回调、并发拒绝、HTTP 422 和模型启停。对象存储和回调通过容器回环地址模拟，未访问真实云服务。
