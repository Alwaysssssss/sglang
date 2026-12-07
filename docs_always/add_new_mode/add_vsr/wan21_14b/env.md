# Wan2.1-I2V-14B VSR 环境、镜像、容器与模型

核实日期：2026-11-25（UTC）；环境表沿用本日约 14:31 的只读快照，本轮重新核对源部署文档、模型配方与输入视频。本文配合 [迁移需求](requirements.md) 使用。

**模型和输入以源仓库 [docs_always/docker.md](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/docker.md) 为准**：纯 DMD student `ckpts/dmd_v4_euler_step300/lora`、指定 teacher 合并底座、基础 Wan 组件和 `test-data-v1`。不因 `train_infer.md` 另列了“最好”的 GAN student 或 4K 模型而切换。本轮读取的 `docker.md` SHA256 为 `40ca11a928977cd9f227b4bd3f99573f3b9f166c85228afc016d6ea846193d92`。

当前可作为迁移参考环境的是本机 `vsr3:20261117` 镜像及运行中的 `vsr3-infer` 容器。**Wan2.1 14B 的 SGLang pipeline 尚未实现，也尚未构建专用 SGLang 镜像。** 下文分别记录实测环境、现有基线命令和拟采用的开发容器布局。

已确认首阶段包含指定student的Python/CLI、HTTP服务及结果对齐，PP后置。R0常规解码和R1分块解码分别建立参考、分别验收；这一范围确认不改变下文既有OOM、未验证和待实现状态。

本次只读检查了 Docker、容器内依赖、CUDA 可见性、源码导入、模型配置/分片及视频属性；未新建/重启容器，未安装依赖，未加载完整模型或执行视频推理。

## 1. 路径和资源总览

| 资源 | 当前宿主路径 / 标识 | 用途 |
| --- | --- | --- |
| 源超分仓库 | `/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3` | 算法参考、指定 student 及其 teacher 底座、测试素材 |
| 目标 SGLang 仓库 | `/home/zhouhao6/vsr/sglang` | 本次迁移工作区 |
| 文档目录 | `docs_always/add_new_mode/add_vsr/wan21_14b/` | 需求、环境、后续实施与验收报告 |
| 参考镜像 | `vsr3:20261117` | 当前超分 Python/CUDA 用户态环境 |
| 参考容器 | `vsr3-infer` | 源代码运行环境；可见宿主 GPU6、GPU7 |
| 基础 Wan 模型 | `/afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers` | 本次提供 VAE、UMT5、CLIP、tokenizer、processor |
| Student adapter | 源仓库 `ckpts/dmd_v4_euler_step300/lora` | 唯一指定的推理 adapter，非 EMA、非 GAN |
| DiT 底座 | 源仓库 `outputs_wan21/teachers/sr_ar_mix_r128_sta_s06_degE__step_2600__lora` | 已合并 SR teacher，加载后再合入 student adapter |
| 输入目录 | 源仓库 `test-data-v1` | 当前仅有 `wechat_20260806_140526.mp4`，见 §4.4 |
| 源常规 / 分块输出 | 源仓库 `outputs_wan21/deploy_test` / `outputs_wan21/deploy_test_tiled` | 与源 docker.md 一致；不是已通过验收的产物声明 |
| 建议迁移输出根 | `/home/zhouhao6/vsr/sglang/output_results/vsr_wan21_14b` | 独立保存输出、日志和环境记录；本文未创建 |
| 建议缓存根 | `/home/zhouhao6/vsr/sglang/output_results/vsr_wan21_14b/cache` | 持久化 Inductor/Triton/HF 缓存；本文未创建 |

宿主实测为 Ubuntu 22.04.5、Linux x86_64、Docker Server 29.7.2、8 张 NVIDIA L40S，驱动 `595.91.07`，每卡报告总显存 `46068 MiB`。主机物理内存约 1 TiB；可用内存和 GPU 占用会变化，不作为资源预留。

`/afs-mt/shanhai-ai` 是共享文件系统，SGLang 工作区位于本地根盘。权重按需挂载，不放入 Docker build context；缓存和多视频批量输出需单独规划容量。

## 2. 镜像与容器现状

### 2.1 已存在的镜像

| 镜像 | 本次查询的短 ID | 定位 |
| --- | --- | --- |
| `vsr3:20261117` | `047b6a97705d` | 当前 Wan2.1 14B 参考环境 |
| `sglang-videoedit-src:l40s` | `a49f7affb67a` | 旧 SGLang/VideoEdit 基础镜像，不能直接认定兼容本模型 |
| `sglang-videoedit-dev-v2:l40s` | `5a738194cb3b` | 现有 VideoEdit 服务镜像；运行容器可能已有后续安装 |
| `sglang-vsr:l40s` | `df3a9c71ff21` | 旧 Wan2.2 TI2V-5B VSR 服务镜像，权重和入口均不同 |

参考镜像完整 ID：

```text
sha256:047b6a97705d5240dd10f040df4b1a1c5b45a7efed218bfb000419ce5db1e61c
```

`docker image inspect` 同时报告 `vsr3@sha256:047b6a97705d5240dd10f040df4b1a1c5b45a7efed218bfb000419ce5db1e61c`。这是本地镜像记录，未验证任何远程镜像仓库可拉取该引用。换机器时可由已有镜像执行 `docker save/load`，或者使用另行确认的仓库地址；不要假设 `docker pull vsr3:20261117` 可用。

### 2.2 已存在的容器

| 容器 | 查询时状态 | GPU / 挂载 / 端口要点 |
| --- | --- | --- |
| `vsr3-infer` | running | Docker 限定物理 GPU6、7；共享目录同路径读写挂载；无宿主端口映射 |
| `vsr3` | running | 同一参考镜像；工作目录 `/code`，挂载整个 `/afs-mt`；不作为本次推荐入口 |
| `videoedit_l40s_67_u2_5403` | running | 同样使用物理 GPU6、7；宿主 5403→容器30000；挂载的是 `/home/zhouhao6/VideoEdit/sglang`，不是本次目标仓库 |
| `vsr-l40s` | stopped | 旧5B模型；配置物理 GPU6、7，宿主127.0.0.1:5409→容器30176；本次未启动 |

`vsr3-infer` 的实际配置：

```text
image:       vsr3:20261117
user:        root
entrypoint:  /opt/nvidia/nvidia_entrypoint.sh
command:     sleep infinity
workdir:     /afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3
mount:       /afs-mt/shanhai-ai -> /afs-mt/shanhai-ai（RW）
IPC:         host
GPU request: DeviceIDs=[6,7]
ports:       无宿主端口映射
```

这个容器没有挂载 `/home/zhouhao6/vsr/sglang`。其作用是执行源参考代码，不能因为镜像或容器已运行，就认为原生 SGLang 超分服务已经启动。`docker ps` 显示的镜像 EXPOSE 端口也不等于端口已映射或有 HTTP 服务监听。

**GPU6、7 与运行中的 VideoEdit 服务重叠。** 检查时这两卡各已有约 10 GiB 显存占用；运行推理前重新确认任务调度和余量，不要停止已有服务或假定两卡空闲。

### 2.3 GPU 编号

本次通过 UUID 对照确认：

| `vsr3-infer` 内编号 | 宿主编号 | UUID |
| --- | --- | --- |
| `cuda:0` | GPU6 | `GPU-d586c7ce-9d61-e578-2b7c-ec55e4215821` |
| `cuda:1` | GPU7 | `GPU-94802942-69e4-f78e-f862-1a2ea1f7893e` |

在这个容器内使用 `--device cuda:0`、`--gpus 0,1` 或 `--gpus all`，不要再次设置 `CUDA_VISIBLE_DEVICES=6,7`。镜像继承的 `NVIDIA_VISIBLE_DEVICES` 字符串仍列出 0–7，但实际 `nvidia-smi` 和 `torch.cuda.device_count()` 仅看到两卡；以实际枚举和 UUID 为准。

目录DP启动器还会为子进程设置单卡 `CUDA_VISIBLE_DEVICES`，所以worker日志内的 `cuda:0` 可能是再次重编号后的设备。当前只有一个输入且输出尚不存在时，`--gpus all` 只启动第一个可见GPU上的worker，即宿主GPU6；它不自动挑选空闲显存更多的卡。改用 `--gpus 1` 可显式选宿主GPU7。

## 3. 实测软件环境及迁移差异

### 3.1 `vsr3-infer` 的实际版本

以下来自运行容器中的 `/opt/conda/bin/python` 包元数据和命令查询，**不是重新启动干净镜像后测得的结果**。

| 项目 | 版本 / 路径 |
| --- | --- |
| Python | 3.11.10，`/opt/conda/bin/python` |
| PyTorch / torchvision / torchaudio | `2.11.0+cu128` / `0.26.0+cu128` / `2.11.0+cu128` |
| torch CUDA runtime / GPU capability | 12.8 / L40S sm89，CUDA available=True，device_count=2 |
| torchcodec | `0.11.1+cu128` |
| diffusers / transformers | `0.36.0` / `4.57.3` |
| torchao / Triton | `0.17.0+cu128` / `3.6.0` |
| accelerate / peft / safetensors | `1.7.0` / `0.18.0` / `0.7.0` |
| NumPy / Pillow | `2.2.6` / `10.4.0` |
| imageio / imageio-ffmpeg / ffmpeg-python | `2.37.2` / `0.6.0` / `0.2.0` |
| FFmpeg / ffprobe | 8.0.1，`/opt/conda/bin/ffmpeg`、`/opt/conda/bin/ffprobe` |
| FFmpeg encoder 查询 | 有 libx264、libx265、AAC |
| nvcc | `/usr/local/cuda/bin/nvcc`，**12.4.131** |
| SGLang / sglang-kernel 分发包 | 未查到已安装元数据 |
| flash-attn / flash-attn-4 分发包 | 前者未查到元数据；后者 `4.0.0b38` |

重要区别：`torch.version.cuda=12.8` 与 `nvcc=12.4` 是两件事。已装 PyTorch 的运行不等于可以用当前 nvcc 编译任意 cu128 扩展；若后续构建 sglang-kernel/attention 扩展，必须另行对齐编译工具链、PyTorch ABI 和目标架构。

源码 `wan21.transformer_wan`、`wan21.stream_vae`、`wan21.sparse_attn`、`wan21.video_io_ffmpeg` 导入成功。导入过程中出现 optimum 多分发包和 diffusers 的 torchao Tensor 导入警告；另行检查 `torchao.float8.Float8LinearConfig`、`convert_to_float8_training` 导入成功。**这些检查不能替代 FP8 forward、稀疏 kernel 或真实模型推理验证。**

L40S 的源代码注意力路径以 aten/SDPA 与 FlexAttention 为主；安装了某个 flash-attn 包，不表示本次实际使用了它。sm90 专用 FA3 路径也不能根据包名套用到 sm89。

### 3.2 与 SGLang 环境的区别

| 项目 | 本项目参考容器 | 目标仓库 `python/pyproject.toml` 声明 | 运行中 VideoEdit 容器实测 |
| --- | --- | --- | --- |
| Python | 3.11.10 | 由安装环境选择 | 3.12.3 |
| torch | 2.11.0+cu128 | 2.9.1 | 2.11.0+cu130 |
| diffusers | 0.36.0 | 0.37.0 | 0.37.0 |
| transformers | 4.57.3 | 5.3.0 | 5.8.1 |
| torchao | 0.17.0+cu128 | 0.9.0 | 0.17.0+cu130 |
| sglang-kernel | 未查到安装 | 需与运行环境匹配 | 0.4.3 |

“运行中 VideoEdit”这一列来自 `videoedit_l40s_67_u2_5403`，其 SGLang 代码来自另一个工作区。这说明旧 Docker 文档中的 torch2.9/cu129 记录不能代表当前运行容器，也不能证明镜像新建后的依赖组合相同。

迁移环境采用以下步骤：

1. 保留 `vsr3-infer` 的参考依赖，先冻结源码、配方、输出和实际环境。
2. 在独立开发容器中接入目标 SGLang 工作区，审计框架必需依赖。避免直接 `pip install -e 'python[diffusion]'` 把参考核心包替换为仓库通用 pin。
3. 若使用 `PYTHONPATH` 或 `pip install --no-deps`，须认识到它们只改变源码/包发现方式，不会自动补齐依赖或证明兼容。最终依赖文件、kernel wheel 和启动命令要经过验证后再冻结。
4. 对需要改变的 torch/diffusers/HF 版本，先让同一份源推理在候选环境运行，再与原容器比较，区分环境差异与迁移差异。
5. 原生 pipeline 和环境验收通过后再制作专用发布镜像。建议名称 `sglang-vsr-wan21-14b:<版本>`，目前只是命名约定，并不存在已验证产物。

旧 `add_vsr/docker/Dockerfile*` 和 `serve_vsr.py` 服务于 Wan2.2 5B，不能直接作为本项目运行入口，也不能直接复用其 torch2.10 kernel wheel。

## 4. 模型与配方

下文以源仓库路径为 `SOURCE_ROOT`。`model_path` 必须指向直接含 `vae/`、`text_encoder/` 等组件的目录；本机确认是单层路径，无需再追加一层同名 `Wan2.1-I2V-14B-720P-Diffusers`。

### 4.1 本次唯一指定的模型组合

| 参数 / 文件 | 源仓库下的实际位置或含义 |
| --- | --- |
| `--lora_dir` | `ckpts/dmd_v4_euler_step300/lora`，含 `lora_config.json`、`adapter_model.safetensors` |
| `--base_transformer` | `outputs_wan21/teachers/sr_ar_mix_r128_sta_s06_degE__step_2600__lora`，传导出根目录，内部加载 `transformer/` |
| `--model_path` | `/afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers`，加载辅助组件 |
| 自动找到的 recipe | `ckpts/dmd_v4_euler_step300/train_args.json`，不能替换成底座的 teacher recipe |

加载顺序是：teacher merged DiT → 在内存中合入 student LoRA → 使用这一个最终 DiT 推理。不是同时运行原始 Wan、teacher、student 三个 DiT；不加载 DMD 训练中的 fake-score。student 的 rank/alpha 都是 128，按源 `merge_lora_inplace` 的 fp32 合并顺序恢复权重。

Student 的 `lora_config.json` 保存的是旧 `/mnt/shanhai-ai/liuh/SwiftVR/.../teachers/...` 绝对路径，因此源命令显式设置 `--base_transformer`。不能换成 raw Wan transformer，也不能重复合并 teacher adapter。`step300` 是训练 checkpoint 编号，推理为每窗 3 步。

Teacher 单独 20 步、teacher adapter、`lora_ema`、GAN student 和 `tile_sr/infer_tile_sr.py` 的专用 4K checkpoint 均不是本次指定组合。若后续扩展这些模式，应另建 manifest 和验收记录。

### 4.2 目录结构与磁盘规模

```text
Wan2.1-I2V-14B-720P-Diffusers/
  model_index.json
  vae/                         config.json + diffusion_pytorch_model.safetensors
  text_encoder/                config.json + 5 shards + model.safetensors.index.json
  tokenizer/                   tokenizer.json / spiece.model / tokenizer config 等
  image_encoder/               config.json + model.safetensors
  image_processor/             preprocessor_config.json
  transformer/                 config.json + 14 shards + index
  scheduler/                   原始生成配置；SR bridge 不直接使用其 UniPC schedule

teacher_merged/
  train_args.json
  DONE                         记录 teacher adapter 来源
  transformer/                 config.json + 4 shards + index

student/
  train_args.json
  lora/
    lora_config.json
    adapter_model.safetensors
```

| 资源 | 文件逻辑大小，GiB，约值 |
| --- | ---: |
| 基础 Wan 完整目录 | 83.916 |
| 其中原始 transformer | 61.077 |
| UMT5 / CLIP / VAE | 21.163 / 1.177 / 0.473 |
| Teacher merged | 30.592 |
| Student live LoRA | 1.338 |

这是按文件字节数统计的磁盘规模，不是显存或加载后内存。本次 student 路线不使用原始 Wan transformer；单独打包所需基础组件、merged teacher、student live LoRA 和配方约 54.8 GiB，整份基础模型一起带走则更大。推理包无需 teacher adapter、`state/`、优化器、训练数据、EMA 副本和历史输出；做精简包后仍需验证组件加载。

本次检查了基础模型 index 的 5/14 个 shard 及 merged teacher 的 4 个 shard，无缺失；容器 root 能读取权重文件。没有计算大权重全量 SHA256，也没有反序列化完整权重。宿主当前用户读取基础模型部分 JSON 出现权限不足，而现有容器 root 可读；改变容器 `--user` 前应检查实际挂载文件权限。

### 4.3 配方核对

| 项目 | 本次 student 生效值 | 来源 |
| --- | --- | --- |
| clip_len / carry | 33 帧 → 9 latent / 2 个历史 latent | recipe / CLI 默认 |
| bridge_sigma0 | 0.6 | recipe |
| grid / steps / sampler | custom b=1,0.5,0.25，追加0；3步 Euler | student 配方；不是 `val_steps=20` |
| timestep | 非前缀 600、300、150；前缀 0 | `1000*s0*b` |
| sparse attention | STA，global_every=5，dense_every=0 | recipe，不能改 dense 来做所谓无优化基线 |
| STA / global 细项 | tile=8x16，kernel=3x3；global_keep=0.1，global_band=8，global_pool=10 | recipe，完整字段随 manifest 保存 |
| prefix_in_x / prefix_timestep_zero | true / true | recipe |
| prompt / max_sequence_length | checkpoint 原文 / 512 | recipe；保留完整 prompt 或其哈希，不能用空文本 |
| reference / CLIP / CFG | 无 / first / guidance_scale=1 | CLI 默认 |
| seed / prefix_mode | 42，每窗口加 k / carry | CLI 默认 |
| dtype / FP8 / compile_blocks | bf16（CLIP fp32，采样更新 fp32）/ 关闭 / 关闭 | CLI 默认；训练记录不自动开启推理优化 |
| 几何 / 校色 / 编码 | 默认2K桶 / mean_std、max_gain=1.5 / CRF12、slow、保留音频 | CLI 默认 |

当前 student 的配置 SHA256：

```text
train_args.json:
df1fd433cb65dfac76e7e066577abf7161f3e004ca5d0d974ee6a67c7af140b3
lora/lora_config.json:
51f78fc8daeb5bdc7e6cac8f2e52737cd8214afe53ad3d11df1b1e1f42e79bf4
```

§5 的正式源命令保留 `docker.md` 的自动 recipe 解析行为，不手工覆盖 σ₀、prompt、采样器或网格。记录实际命中的 recipe 路径和哈希；迁移到新挂载布局时可以显式传 `--train_args /models/student/train_args.json`，但必须证明与上述文件内容一致。模型/配方变更后保存新 manifest，不能覆盖已有基线记录。

### 4.4 输入视频与可计算的预期

`--input test-data-v1` 是相对源仓库根目录的目录输入。本轮目录枚举和 ffprobe 结果如下；未来目录内容变化时需重新冻结清单，不能继续当作同一测试集。

| 项目 | 已核实值 |
| --- | --- |
| 文件 | `test-data-v1/wechat_20260806_140526.mp4` |
| 文件大小 / SHA256 | 2,110,393 字节 / `657e32ec4f589b87a4275e491e7884699ecff038351de8f79b69b43496f95491` |
| 视频流 | H.264、yuv420p、宽864×高496、24/1 FPS、标记121帧、时长5.041667秒 |
| 音频 / 容器时长 | 1条 AAC 音轨，5.085011秒 / 5.085011秒 |
| 颜色 / SAR / 旋转 | 本次指定的 ffprobe 字段未返回颜色标签、SAR 或 rotate；颜色缺省由源代码补全 |
| 默认生成 / 输出尺寸（H×W） | `1440×2560` / `1440×2508`；右补52像素、底补0 |
| 模型结构预期 | 31个真实 stream latent，5窗，每窗9 latent、129600 tokens |
| 交付预期 | 正常完整解码时121帧、24 FPS、宽2508×高1440，完整输入保留AAC音轨；显式截帧时才按源规则裁音频 |

几何和窗口值是执行源纯函数得出的**静态预期**，不是GPU推理结果。原片音轨比视频长约43 ms；完整121帧时，源 `remux_like_source` 的 `partial=false`，不会为此额外加 `-t` 截断音轨。验收比较源封装结果，不强求音轨/容器时长等于121/24秒，也不要求音频packet数逐位相同。因为输入高496且缺少颜色标签，源 `fill_color_tags` 按代码推断smpte170m；不能因输出升到2K就自行改成bt709。

小尺寸/截帧测试仍使用这一个文件；如构造循环长片、转码或测试损坏样本，须标记为派生诊断素材并另记哈希。旧 VSR 的 dog2、4K 素材或源 `test-data/` 不能替代此正式输入。

### 4.5 两种源配置分别登记

| 标识 | 相对共同配置的差异 | 参考输出目录 | 当前证据 |
| --- | --- | --- | --- |
| R0 常规2K | `dit_offload=block`；`vae_cache_offload=auto`（当前 L40S 解析为 cpu）；`vae_stream_tiling=none` | `outputs_wan21/deploy_test` | 源 docker.md 记录过流式 VAE decode OOM；本次未取得完整成功结果 |
| R1 2K分块解码 | 显式 `vae_cache_offload=cpu`、`vae_stream_tiling=decode`、tile960、overlap128 | `outputs_wan21/deploy_test_tiled` | 源 docker.md 明确尚未验证成功；本次未运行 |

共同配置都是上述模型、原始完整视频、2K桶、3步 Euler、bf16、STA、DiT block offload。R1 只切输出 VAE 解码，不切 LQ 编码或 DiT；每个 tile 保持独立连续时间 cache。它不等同于 `--vae_tiling`（仅参考图编码），也不等同于4K DiT分块。

按源 `_spans` 纯函数计算，R1在本片生成尺寸下为 **2行×3列，共6个decode tile**：latent行起点 `[0,60]`、列起点 `[0,100,200]`，对应像素行 `[0,480]`、列 `[0,800,1600]`。tile边长960，网格均匀铺到尾端，实际相邻重叠可大于128；不能直接改成固定832像素步幅的网格。此为静态预期，仍须真实解码验证。

已确认 R0↔SGLang R0、R1↔SGLang R1 分别建立参考、分别验收，Python/CLI与HTTP都按同一模式对照；见需求文档 §15 的D02。保留R0解码OOM、R1未验证状态，两模式可独立推进，不能用一条成功替代另一条。两种参考都可用后再单列R0↔R1画质差异，分块解码不是无误差回退。

## 5. 使用现有参考容器

以下是**源参考实现命令**，不是 SGLang 原生 CLI。命令尚未在本次文档任务中执行推理。

### 5.1 创建、进入与预检

现有 `vsr3-infer` 可直接进入；仅在同名容器不存在、设备安排已落实时，按源 docker.md 创建：

```bash
docker run -d \
  --name vsr3-infer \
  --gpus '"device=6,7"' \
  --ipc=host \
  -v /afs-mt/shanhai-ai:/afs-mt/shanhai-ai \
  -w /afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3 \
  vsr3:20261117 sleep infinity
```

已存在但停止时用 `docker start vsr3-infer`，不要重新创建或删除现有容器。

宿主执行：

```bash
docker inspect vsr3-infer --format 'running={{.State.Running}} image={{.Image}}'
docker exec -it vsr3-infer bash
```

容器内执行：

```bash
cd /afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3
export VSR21_WAN=/afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers
export VSR21_TEACHER="$PWD/outputs_wan21/teachers/sr_ar_mix_r128_sta_s06_degE__step_2600__lora"
export VSR21_STUDENT="$PWD/ckpts/dmd_v4_euler_step300"
export VSR21_OUT="$PWD/outputs_wan21/sglang_migration_baseline"
mkdir -p "$VSR21_OUT"

python --version
nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.total --format=csv
test -r "$VSR21_WAN/vae/config.json"
test -r "$VSR21_TEACHER/transformer/config.json"
test -r "$VSR21_STUDENT/lora/adapter_model.safetensors"
sha256sum docs_always/docker.md "$VSR21_STUDENT/train_args.json" \
  test-data-v1/wechat_20260806_140526.mp4
ffprobe -v error -show_streams -show_format -of json \
  test-data-v1/wechat_20260806_140526.mp4
ffmpeg -version | head -1
ffprobe -version | head -1
```

该输出目录只是建议位置。现有容器将整个共享目录 RW 挂载，模型文件不会因此自动变成只读；推理时保持权重和源输入不变。新的开发容器可采用 §6 的只读模型/输入挂载。

### 5.2 R0：常规2K完整视频（源 docker.md 原命令）

```bash
cd /afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3

python scripts_wan21/infer_sr_ar.py \
  --lora_dir ckpts/dmd_v4_euler_step300/lora \
  --base_transformer outputs_wan21/teachers/sr_ar_mix_r128_sta_s06_degE__step_2600__lora \
  --model_path /afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers \
  --input test-data-v1 \
  --output outputs_wan21/deploy_test \
  --gpus all \
  --dit_offload block
```

预期结果路径为 `outputs_wan21/deploy_test/wechat_20260806_140526.mp4`，worker 日志在同目录 `_logs/` 下。已有输出默认跳过，不能把跳过记录当成新复现；需要重跑时显式加 `--overwrite`，或改为新的记录目录并保留命令差异。

### 5.3 R1：2K分块解码（源 docker.md 原命令）

当需要验证分块部署配置时使用这一条，与 R0 分开执行、分开保存。尚未证实它能在当前占用情况下成功完成。

```bash
cd /afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3

python scripts_wan21/infer_sr_ar.py \
  --lora_dir ckpts/dmd_v4_euler_step300/lora \
  --base_transformer outputs_wan21/teachers/sr_ar_mix_r128_sta_s06_degE__step_2600__lora \
  --model_path /afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers \
  --input test-data-v1 \
  --output outputs_wan21/deploy_test_tiled \
  --gpus all \
  --dit_offload block \
  --vae_cache_offload cpu \
  --vae_stream_tiling decode \
  --vae_tile 960 \
  --vae_tile_overlap 128
```

两种命令的启动日志都应包含 `step grid custom b=1,0.5,0.25, sampler euler`、`self-attention: sta`、`bridge s0=0.6`。完整视频应规划5窗、每窗3步，即15次条件 DiT forward（CFG关闭，不计额外 warmup）；尾窗仍是9 latent 的模型输入，只写出最后4帧。

### 5.4 显存、目录调度和失败定位

`--gpus all` 使用容器内可见 GPU，按视频分派 worker；只有一个视频时只用一张卡，不合并两卡显存，也不并行同一视频的两个窗口。当前输入不足以验证双卡吞吐。若容器 cuda:1 更空闲，可显式改 `--gpus 1` 并记录 UUID 和命令差异。

源 docker.md 记录过：VAE 解码申请3.96 GiB时仅余2.03 GiB，另有进程共占约9.69 GiB。这是历史报错的资源快照，不是当前余量。推理前在宿主核对：

```bash
nvidia-smi -i 6,7 --query-gpu=index,uuid,memory.total,memory.used,memory.free --format=csv
```

DiT block offload 降低的是权重驻留，VAE cache offload 降低的是阶段间缓存驻留，都不能消除解码中间激活峰值。先选择有足够余量的设备；失败记录具体阶段、峰值、申请大小和共卡占用。R1 是显式独立配置，不自动重试成“同配置成功”。

`--scale 2` 或小尺寸可以诊断，但不代替2K完整视频验收；不得因此改换模型、DiT空间切块或删掉音频。源4K章节针对48 GB卡的 `--dit_offload none` 建议适用于另一条算法，不能直接套到这里。

### 5.5 S0：可选小尺寸冒烟（非正式验收配置）

先执行 §5.1 的容器内变量设置，然后运行：

```bash
python scripts_wan21/infer_sr_ar.py \
  --model_path "$VSR21_WAN" \
  --lora_dir "$VSR21_STUDENT/lora" \
  --base_transformer "$VSR21_TEACHER" \
  --input test-data-v1/wechat_20260806_140526.mp4 \
  --output "$VSR21_OUT/student_33f_320x576.mp4" \
  --target_size 320x576 --max_frames 33 \
  --device cuda:0 --dtype bf16 \
  --dit_offload block --vae_cache_offload cpu
```

它仅检查模型加载与单窗口链路，主动改了尺寸/长度/设备参数，仍需加载14B模型。小画面的 `decode` tiling 可能不发生实际空间切块，不能用它证明 R1 完整2K的多tile路径已对齐。

### 5.6 后续多卡扩展边界

PP已明确后置，独立home GPU也随该阶段处理。源主入口支持PP，独立home来自_copy入口；两者均未在docker.md指定命令中启用，不能把 `--gpus all` 解释成PP。后续再定GPU拓扑、输入和验收；现有两卡容器不能直接执行 `launch_pp4_dp2*.sh` 的两组4卡方案。

## 6. 独立迁移开发容器布局（待创建）

建议从参考镜像创建独立容器 `vsr-wan21-14b-dev`，挂载两套源码及模型。它首先用于源实现复现和 SGLang 依赖适配；挂载 SGLang 代码不表示该镜像已具备 SGLang 运行依赖。

| 容器路径 | 宿主来源 | 权限 |
| --- | --- | --- |
| `/workspace/vsr-source` | 源超分仓库 | RO，参考源码和素材 |
| `/workspace/sglang` | 本次目标仓库 | RW，开发改动 |
| `/models/wan21` | 基础 Wan 模型 | RO |
| `/models/teacher` | teacher merged 根目录 | RO |
| `/models/student` | `ckpts/dmd_v4_euler_step300` | RO，包含 train_args 与 lora |
| `/output` | 独立迁移输出根 | RW |
| `/cache` | 独立缓存根 | RW |

以下为**尚未执行的宿主 Bash 模板**。设备列表沿用源 docker.md 的 GPU6、7，不代表已预留；须在设备可用时分开运行参考与候选，不能据此与现有服务同时争用显存。

```bash
export VSR21_SOURCE=/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3
export VSR21_SGLANG=/home/zhouhao6/vsr/sglang
export VSR21_WAN=/afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers
export VSR21_TEACHER="$VSR21_SOURCE/outputs_wan21/teachers/sr_ar_mix_r128_sta_s06_degE__step_2600__lora"
export VSR21_STUDENT="$VSR21_SOURCE/ckpts/dmd_v4_euler_step300"
export VSR21_OUTPUT="$VSR21_SGLANG/output_results/vsr_wan21_14b"
export VSR21_CACHE="$VSR21_OUTPUT/cache"
export VSR21_CONTAINER=vsr-wan21-14b-dev
export VSR21_IMAGE=vsr3:20261117
export VSR21_GPUS=6,7

docker image inspect "$VSR21_IMAGE" --format '{{.Id}}'
docker ps -a --format '{{.Names}}\t{{.Status}}'
nvidia-smi
mkdir -p "$VSR21_OUTPUT" "$VSR21_CACHE"

docker run -d \
  --name "$VSR21_CONTAINER" \
  --gpus "\"device=${VSR21_GPUS}\"" \
  --ipc=host \
  --mount type=bind,src="$VSR21_SOURCE",dst=/workspace/vsr-source,readonly \
  --mount type=bind,src="$VSR21_SGLANG",dst=/workspace/sglang \
  --mount type=bind,src="$VSR21_WAN",dst=/models/wan21,readonly \
  --mount type=bind,src="$VSR21_TEACHER",dst=/models/teacher,readonly \
  --mount type=bind,src="$VSR21_STUDENT",dst=/models/student,readonly \
  --mount type=bind,src="$VSR21_OUTPUT",dst=/output \
  --mount type=bind,src="$VSR21_CACHE",dst=/cache \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONUNBUFFERED=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
  -e TRITON_CACHE_DIR=/cache/triton \
  -e HF_HOME=/cache/huggingface \
  -w /workspace/vsr-source \
  "$VSR21_IMAGE" sleep infinity

docker exec -it "$VSR21_CONTAINER" bash
```

容器内执行 §5 参考命令时，改用 `--model_path /models/wan21 --base_transformer /models/teacher --lora_dir /models/student/lora --train_args /models/student/train_args.json`，输入从 `/workspace/vsr-source/test-data-v1/` 读取，输出写 `/output/`。

候选环境 R0、R1、冒烟和 SGLang 结果分别写入 `/output/reference-r0/`、`/output/reference-r1/`、`/output/smoke/`、`/output/sglang-r0/`、`/output/sglang-r1/`，再按运行编号建目录。仅迁移挂载路径不改变模型和输入内容，保存哈希证明这一点。

SGLang开发时显式指向 `/workspace/sglang/python`，并核对 `sglang.__file__`；不要误用 `/home/zhouhao6/VideoEdit/sglang` 或镜像内旧副本。当前模板仅用于离线开发，没有HTTP端口映射，也不启动服务。HTTP属于首阶段，须在服务入口实现时补齐独立服务容器的监听、空闲端口映射和启动命令，不能将该离线模板视作完整服务部署。

`--ipc=host` 沿用参考容器的 IPC 方式，不能将 inspect 中的 `ShmSize` 数字当作该模式下实际私有 `/dev/shm` 上限。pinned host memory、CPU RSS、共享内存和显存分别计量；调整 IPC/共享内存大小不能解决模型本身的显存不足。

### 6.1 首阶段HTTP环境交付要求（待实现）

| 项目 | 首阶段要求 |
| --- | --- |
| 源码和模型 | 与Python/CLI使用同一SGLang版本、指定student/teacher底座/辅助组件和recipe；记录实际加载路径与哈希 |
| 服务进程 | 一个实例固定student，默认单任务admission；建议启动时固定R0或R1，顺序启动两种配置验收，明确记录模式、tile和offload参数 |
| 监听与挂载 | 实施时选定可用端口并记录宿主→容器映射；挂载只读模型/输入及可写输出、下载临时目录和日志；不复用现有VideoEdit服务端口 |
| 生命周期 | 提供启动/健康检查/停止说明及完整依赖记录；取消、超时、OOM后清理请求资源，下一请求保持可用 |
| 产物与日志 | 在 `/output/sglang-r0/`、`/output/sglang-r1/` 下再区分python/cli/http及运行编号；记录任务ID、有效配置、结果路径和失败阶段 |
| 验收 | 按需求T10/T11验证真实121帧视频、接口生命周期和同模式对齐；URL测试须指向相同字节内容，下载后核验输入哈希 |

目前没有已验证的Wan2.1 14B服务启动命令或监听端口；它们属于首阶段待实现交付，不以旧5B服务命令替代。环境清单分别记录R0/R1的源参考、离线及HTTP状态；源参考仍OOM或未验证时保留原状态，不能因服务能提交任务就判定模型验收通过。

## 7. 环境变量与运行开关

| 变量 / 参数 | 建议与边界 |
| --- | --- |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | 源入口已有 setdefault；保持并记录，不能替代容量评估 |
| `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR` | 分开持久化；按镜像/torch/GPU/模型配置隔离不同实验，不能用旧缓存证明无编译成本 |
| `--compile_cache_dir` | 源 CLI 会设置 Inductor cache 路径和 FX graph cache；不应与外部路径设置矛盾 |
| `HF_HOME` | 本地组件齐全时仍可用于 HF 元数据缓存；模型目录与缓存目录分开 |
| `VSR_FLEX_KERNEL_OPTIONS` | L40S 若报 shared-memory resource 错，可显式试 `{"BLOCK_M":64,"BLOCK_N":64,"num_stages":2}`；记录所用值并重新对齐 |
| `VSR_FLASH_OPS=aten` | 对照/排查时强制源 flash helper 使用 aten；不能代替所有注意力后端选择 |
| `CUDA_VISIBLE_DEVICES` | Docker 已限制设备时只用容器内编号；不要重复填宿主卡号 |
| `CUDA_LAUNCH_BLOCKING=1` | 仅诊断；性能测量显式移除，原 PP 启动脚本中存在该设置 |
| `--dit_offload block` | 14B 的显存策略；源实现使用大量 host/pinned 内存，每个 DP 进程都需要自己的份额 |
| `--vae_cache_offload cpu` | 把因果 cache 放到 host；保留传输同步，性能中计入搬运 |
| `--fp8_linears --compile_blocks` | 显式可选，不会仅因训练配方写过 FP8/compile 就自动启用；需验证实际 forward |

按源文档，block offload 的 DiT host 常驻量级约28 GiB/进程，另有加载峰值、UMT5、adapter、VAE cache 和视频缓冲；不能把这个估计当作容器内存限额。多进程先限制 `--max_parallel_loads`，再测实际峰值；PP 与 DP 分别评估。

## 8. 记录、分发与验收

### 8.1 环境记录命令

运行前后保存以下记录，避免只记录可变镜像 tag。示例仅导出必要字段，不导出可能含凭据的整个容器环境。

```bash
# 宿主 Bash；VSR21_CONTAINER 可以设为现有参考容器 vsr3-infer。
export VSR21_CONTAINER=vsr3-infer
export VSR21_RECORD=/home/zhouhao6/vsr/sglang/output_results/vsr_wan21_14b/env-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$VSR21_RECORD"
docker inspect "$VSR21_CONTAINER" \
  --format 'image={{.Image}} workdir={{.Config.WorkingDir}} gpus={{json .HostConfig.DeviceRequests}} ipc={{.HostConfig.IpcMode}} mounts={{json .Mounts}}' \
  > "$VSR21_RECORD/container.txt"
docker image inspect vsr3:20261117 \
  --format 'id={{.Id}} digests={{json .RepoDigests}} created={{.Created}}' \
  > "$VSR21_RECORD/image.txt"
docker exec "$VSR21_CONTAINER" python -m pip freeze > "$VSR21_RECORD/pip-freeze.txt"
docker exec "$VSR21_CONTAINER" sh -c 'python --version; ffmpeg -version; ffprobe -version; nvcc --version' \
  > "$VSR21_RECORD/runtime.txt" 2>&1
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total,memory.used --format=csv \
  > "$VSR21_RECORD/gpu.csv"
```

另保存源码快照/hash、完整 CLI、recipe/config hash、素材 hash、输出路径、采样/尺寸/precision/backend/offload/compile 配置。正式模型分发前补齐大权重校验清单，本次只做了分片存在性与可读性检查。

### 8.2 镜像分发

有充足目标磁盘时，可在宿主按需执行（本文未执行）：

```bash
docker save vsr3:20261117 -o /path/to/export/vsr3-20261117.tar
sha256sum /path/to/export/vsr3-20261117.tar > /path/to/export/vsr3-20261117.tar.sha256
# 目标机验证归档后：
docker load -i /path/to/export/vsr3-20261117.tar
docker image inspect vsr3:20261117 --format '{{.Id}}'
```

镜像不包含 bind mount 中的源码、模型或输入。运行容器可写层中后装的包也不会自动进入原镜像的 `docker save`；若新容器版本与参考记录不同，需要重建有明确依赖的派生镜像，不能只传 tag。源码/权重/recipe/输入另行打包或共享挂载，缓存和输出目录另行创建。

### 8.3 当前验证结论

| 检查 | 本次结论 |
| --- | --- |
| 镜像和容器是否存在、实际挂载/GPU/端口 | 已核实 |
| 参考容器 Python/核心包/FFmpeg/nvcc 版本 | 已核实 |
| CUDA 可见两张 L40S、UUID 与宿主对应 | 已核实；未跑算子性能测试 |
| 源 DiT/StreamingVAE/稀疏/I/O 模块、torchao.float8 导入 | 已通过；记录了导入警告 |
| 基础模型及 teacher 分片、adapter、配方 | 已检查配置、存在性和可读性；未加载完整权重 |
| 指定视频、哈希与几何/窗口计划 | 已 ffprobe/哈希核对；源纯函数算得2K桶、5窗；未作完整像素解码或GPU推理 |
| R0 / R1 完整视频、2K容量、参考精度、多卡吞吐 | 本次未执行；源文档报告 R0 decode OOM，R1 未验证成功 |
| 首阶段HTTP真实推理与任务生命周期 | 已纳入首阶段范围；尚未实现或验收，不改变上述R0/R1状态 |
| 专用 SGLang 镜像/原生14B pipeline/API | 尚未实现或构建，不能宣称可用 |

后续按需求文档M0/M1复现指定student和原视频，分别记录R0/R1、5窗口与音轨、重复请求、媒体结构和数值对照，再冻结运行环境；M3/M3S覆盖Python/CLI与首阶段HTTP。若某模式仍OOM，保留失败结论，不将另一模式或低分辨率结果写作该模式通过。首阶段范围及分别验收策略已确认，数值门限仍须由实测后冻结。

## 9. 参考资料

- [迁移需求](requirements.md)：算法、窗口、配方、接口和验收矩阵。
- [源 Docker 运行说明](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/docker.md)：本次模型、输入及 R0/R1 命令依据。
- [完整推理流程](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/wan21_sr_ar_inference_flow.md)、[模型职责](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/model.md)、[DiT 输入输出](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/dit_in_out.md)、[前后处理](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/preprocess_postprocesss.md)：流程解释；其中简化示例命令不替代 docker.md 的显式 base 覆盖与目录 DP 设置。
- [源主推理入口](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/scripts_wan21/infer_sr_ar.py)、[训练/推理说明](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/train_infer.md)：具体执行行为与其他模型背景，后者推荐模型不自动成为本次基线。
- [旧 VSR Docker 说明](../add_vsr/docker/README.md)、[旧 L40S 部署](../add_vsr/docker/videoedit_l40s.md)：仅参考镜像/挂载/服务组织方式，模型和已验收环境不同。
