# FaceSwap 服务启动参数取值表

本表是[测试矩阵](cli_requirement.md)的参数约定，覆盖当前 [FaceSwap 服务解析器](../../../../python/sglang/multimodal_gen/runtime/faceswap/cli.py) 的 90 个逻辑参数（不含帮助，正反开关合计一项）。一个配置由公共参数、矩阵行和对应列组成。A0 直接读取独立原版产物，不启动服务。

| 表头 | 对应矩阵行 |
|---|---|
| A1 | 单卡原始采样 |
| A2 | 单卡服务默认配置。将自动值展开后应与默认启动等价 |
| 单卡优化 | A3、A4 |
| 多卡基础 29 | B1、C1 |
| 多卡基础 15 | B2、C2 |
| 多卡优化 | B3、C3、C4、D1、D2、E1、E2、可选 F1 |
| F2 | 复制同帧长入选组的生效配置，仅改为 `faster` 和 9 次前向，记录来源行 |

**开**表示表头所列参数为 true，**关**表示 false。**无**表示未设置可选值，序列化为 JSON `null`。表中“默认”取服务入口，离线 `batch` 的预加载默认值不同。自动值须记录解析规则。下面的优化组合是首轮候选，最终推荐以同条件实测为准。

## 1. 服务、路径和采样

[run.sh](../../../../benchmark/faceswap/run.sh) 负责挂载资源、指定容器监听地址与端口。使用脚本时在宿主机设置对应变量，展示完整展开结果，确保每项只有一个来源。

| 参数 | Python 入口默认 | 各组指定值及含义 |
|---|---|---|
| `--runtime` | `sglang` | `sglang`，使用原生 HTTP 服务 |
| `--host` | `127.0.0.1` | 脚本注入 `0.0.0.0`，宿主仅发布 `127.0.0.1` |
| `--port` | `30000` | 容器 `30000`，宿主由 `PORT` 指定 |
| `--faceswap-root` | `/app` | 容器 `/app`，推理配方由 `FACESWAP_ROOT` 挂载 |
| `--model-path` | 必填 | `MODEL_PATH` 的绝对路径，MiniMax-H3 |
| `--qwen-path` | 必填 | `QWEN_PATH` 的绝对路径，Qwen3-VL |
| `--lora` | 必填 | `LORA` 的绝对路径，固定同一权重文件 |
| `--data-root` | 必填 | `DATA_DIR` 的绝对路径，只读 |
| `--output-root` | 必填 | `OUT_ROOT` 的绝对路径，每个实例独立可写 |
| `--dit-tp` | `1` | 按矩阵 TP 列，B1–B3 和 F1 为 2，其余固定组为 1 |
| `--dit-sp` | `1` | A、B 系列为 1，C 系列与 F1 为 2，D 系列为 4，E 系列为 8 |
| `--dit-sp-algorithm` | `ulysses` | 按矩阵逐个展开。SP1 显式给 `ulysses` 并标记未启用 SP。`usp` 仅用于 TP1 × SP4 |
| `--dit-sp-transport` | `torch` | `torch`，E1、E2 增加 `p2p` 对照。SP1 标记传输不适用 |
| `--dit-sp-tuned` | 关 | 脚本设 `SP_TUNED=1`。仅支持 TP1 Ulysses，P2 使用 torch，P4 和 P8 使用 P2P。按实际序列长度选择稠密注意力、头分组、四卡和八卡本地打包、双卡长片 FFN。见[部署与回退](DEPLOY.md#l40s-按形状调优) |
| `--exact-only` | 关 | [P 系列](PIPELINE.md)开启，拒绝 fast、faster 请求和 FP8、SageAttention 配置 |
| `--vae-parallel-size` | 1 | P2、P4 默认分别使用 2、4 卡。P8 默认 `auto`，按每个请求的帧数和画布选 2、4 或 8 卡。`VAE_GPUS=N` 可选组内前 N 卡，支持从 1 到组宽的整数。见[实测与选择规则](PIPELINE_NEXT.md) |
| `--pin-conditioner` | 关 | P2、P4、P8 可用 `VL_PIN=1` 开启，替代 `--stage-conditioner`，将 H3 VL 的 50 层权重保存在主机锁页内存 |
| `--denoise-profile` | `exact` | 按矩阵指定 `exact`、`fast` 或 `faster`。请求可单独覆盖 |
| `--faster-steps` | 无 | F2 固定 `9`，其他组无。禁止给 exact、fast 传整数步数 |

## 2. 模型加载、缓存与诊断

| 参数 | 默认 | A1 | A2 | 单卡优化 | 多卡基础 29 | 多卡基础 15 | 多卡优化 | 含义或约束 |
|---|---|---|---|---|---|---|---|---|
| `--reference` | 关 | 开 | 关 | 关 | 关 | 关 | 关 | 原始采样循环，仅单卡 exact |
| `--preload` | 开 | 关 | 开 | 开 | 开 | 开 | 开 | 就绪前加载权重，关闭时首请求加载 |
| `--optimize` | 跟随预加载 | 关 | 开 | 开 | 开 | 开 | 开 | 多卡或快速采样不能显式关闭。多卡的单卡专用开关另行关闭 |
| `--no-cache` | 关 | 开 | 关 | 关 | 开 | 关 | 关 | **开表示禁用缓存**。与 fast、faster 互斥 |
| `--adaln` | 未禁缓存时开 | 关 | 开 | 开 | 关 | 关 | 开 | 预加载时计算时间调制表，reference 不执行 |
| `--cache-guide` | 跟随优化 | 关 | 开 | 开 | 关 | 关 | 开 | 复用视频准备和引导 VAE 结果，禁缓存时关闭 |
| `--pin-before-merge` | 关 | 关 | 关 | 开 | 关 | 关 | 开 | 在锁页 CPU 权重上合并 LoRA |
| `--stage-conditioner` | 关 | 关 | 关 | 开 | 关 | 关 | 开 | 双缓冲传输条件编码器权重 |
| `--reuse-conditions` | 关 | 关 | 关 | 开 | 关 | 关 | 关 | 单卡条件复用，要求预加载并复用不变量 |
| `--precompute-head` | 无 | 无 | 无 | 无 | 无 | 无 | 无 | 主表不预热头像 |
| `--precompute-frames` | 无 | 无 | 无 | 无 | 无 | 无 | 无 | 固定几何预热会开启条件复用 |
| `--precompute-video` | 无 | 无 | 无 | 无 | 无 | 无 | 无 | 固定视频预热依赖帧数预热和引导缓存 |
| `--trace-latents` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | 逐步轨迹仅用于单独的对齐诊断 |

头像预热附表对支持的组仅改 `--precompute-head`。90 帧指定 `case2_090f/input/2.png 1024 576 42`，362 帧指定 `case2_362f/input/2.png 1024 576 42`。不预热视频。多卡基础 15 保留快速采样必需的缓存能力，关闭可选的引导缓存和 AdaLN 预计算。

## 3. 前后处理与视频 VAE

| 参数 | 默认 | A1 | A2 | 单卡优化 | 多卡基础 29 | 多卡基础 15 | 多卡优化 | 含义或约束 |
|---|---|---|---|---|---|---|---|---|
| `--parallel-prepare` | 关 | 关 | 关 | 开 | 关 | 关 | 开 | 新视频准备与头像描述并行 |
| `--gpu-guide` | 关 | 关 | 关 | 开 | 关 | 关 | 开 | GPU 转换引导视频 RGB |
| `--overlap-encoders` | 关 | 关 | 关 | 开 | 关 | 关 | 开 | 重叠引导 VAE 与文本条件编码 |
| `--exact-vae-encoder` | 关 | 关 | 关 | 开 | 关 | 关 | 开 | 融合编码器补边和布局复制 |
| `--fused-vae-encoder` | 关 | 关 | 关 | 开 | 关 | 关 | 开 | 包含上一项，额外融合激活等操作 |
| `--fused-vae-decoder` | 关 | 关 | 关 | 开 | 关 | 关 | 开 | 原精度融合解码允许舍入差异 |
| `--parallel-post` | 关 | 关 | 关 | 开 | 关 | 关 | 开 | 并行探测媒体和生成预览 |

这些开关要求 BF16 且非 reference。严格一致候选优先使用原生解码。若轨迹一致而成片不同，先核对解码和封装环节。

### 可选的流水线与缓存

以下选项在测试矩阵和 P 系列中均使用表中默认值。P2、P4、P8 可通过 [serve.sh](serve.sh) 的环境变量覆盖。启用预取、分阶段 VAE、双窗口或流式输出需至少两张 VAE 卡。预取还需要 `--preload --parallel-prepare`。实测及推荐组合见[端到端流水线](PIPELINE_FLOW.md)。

| 服务参数 | 脚本环境变量 | 默认 | 说明 |
|---|---|---:|---|
| `--early-guide` | `EARLY_GUIDE` | 0 | 引导文件就绪后在副卡提前编码。需要 `--gpu-guide --cache-guide` |
| `--prefetch-vl` | `PREFETCH_VL` | 0 | 在 4B 生成描述时运行 H3 视觉塔，预取语言层 |
| `--vl-prefetch-layers` | `VL_PREFETCH_LAYERS` | 8 | 0 到 50，受空闲显存限制。0 只做视觉塔 |
| `--split-vae` | `SPLIT_VAE` | 0 | 编码和解码阶段只保留各自需要的副本 |
| `--vae-decode-size` | `VAE_DECODE_GPUS` | 0 | 0 跟随编码卡数。2 到组内总卡数表示固定解码宽度，自动启用分阶段加载 |
| `--vae-windows` | `VAE_WINDOWS` | 1 | 1 或 2，连续窗口共用任务分配，顺序合并 |
| `--stream-media` | `STREAM_MEDIA` | 0 | 异步回传已定稿的帧，按序编码并封装音频 |
| `--pipeline-cache-entries` | `CACHE_ENTRIES` | 1 | P1、P2、P4、P8 支持每类保留 1 至 32 项。压缩媒体总上限 128 MiB。多条文本张量每个 worker 的 CPU 上限 1 GiB。多条模式与 `--no-cache`、`--reference` 互斥，P1 支持与 `--reuse-conditions` 和预热同用 |

服务调度环境变量 `FACESWAP_PIPELINE` 默认关闭，独立于以上模型参数。运行时 `FACESWAP_RUNTIME` 默认为 `sglang`，设为 `direct` 可将后处理并入交付阶段。详见[服务说明](../SERVICE.md)。

## 4. 单卡 DiT 与精度

本节“跟随”表示单卡默认跟随 `--optimize`，还须满足依赖条件。多卡列关闭单卡专用开关。多卡并行实现内部的归一化、末层查询和权重放置另据运行记录说明。

| 参数 | 默认 | A1 | A2 | 单卡优化 | 多卡基础 29 | 多卡基础 15 | 多卡优化 | 含义或约束 |
|---|---|---|---|---|---|---|---|---|
| `--event-offload` | 跟随 | 关 | 开 | 开 | 关 | 关 | 关 | 通过事件协调权重传输 |
| `--contiguous-blocks` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | 重排为连续锁页内存块 |
| `--resident-blocks` | 自动 | 0 | 16 | 16 | 0 | 0 | 0 | 单卡优化且启用事件卸载时默认上限 16，否则 0。禁缓存时为 0。实际驻留层数另记 |
| `--reuse-invariants` | 跟随 | 关 | 开 | 开 | 关 | 关 | 关 | 请求内复用文本、RoPE 和序列边界，禁缓存时关闭 |
| `--exact-rope` | 跟随 | 关 | 开 | 开 | 关 | 关 | 关 | 保留旋转位置编码的 FP32 运算顺序 |
| `--exact-modulation` | 跟随 | 关 | 开 | 开 | 关 | 关 | 关 | 融合 AdaLN 索引和逐点计算 |
| `--exact-block-norm` | 跟随 | 关 | 开 | 开 | 关 | 关 | 关 | 将 RMSNorm 缩放合入调制 |
| `--exact-qk-norm` | 跟随 | 关 | 开 | 开 | 关 | 关 | 关 | 保留 Q/K 的 BF16 归一化顺序 |
| `--exact-qk-rope` | 跟随 | 关 | 开 | 开 | 关 | 关 | 关 | 合并 Q/K 归一化与旋转位置编码 |
| `--exact-swiglu` | 跟随 | 关 | 开 | 开 | 关 | 关 | 关 | 融合 BF16 SwiGLU |
| `--fused-norm` | 关 | 关 | 关 | 开 | 关 | 关 | 关 | 融合 RMSNorm，依赖调制和块归一化 |
| `--target-only-last-block` | 关 | 关 | 关 | 开 | 关 | 关 | 关 | 末层仅计算目标查询，要求调制及不变量复用或禁缓存 |
| `--target-output` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | P1 的 `TARGET_OUTPUT=1` 将末层 Q 投影、最终归一化和输出投影限制到目标行，依赖末层裁剪和不变量复用 |
| `--operator-fusion` | 关 | 关 | 关 | 开 | 关 | 关 | 关 | 跨层融合，依赖事件卸载和不变量复用，连带开启融合归一化 |
| `--gpu-ffn` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | FFN 权重常驻 GPU |
| `--gpu-adaln` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | AdaLN 权重常驻 GPU |
| `--adaptive-ffn` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | 按序列长度选择 FFN 放置或分块，与上两项互斥 |
| `--sm89-attention` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | P1 可设 `SM89_ATTENTION=1`。要求单卡 BF16、不变量复用和[独立内核](../SINGLE_GPU_KERNELS.md) |
| `--sm89-static` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | P1 的 `SM89_STATIC=1` 使用固定 H3 连续布局的 CUDA 内核，需启用 SM89 Attention 并构建新版库 |
| `--sm89-wide-kv` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | `SM89_WIDE_KV=auto` 在 K/V 至少 98304 行时用 256×32。`tuned` 在 K/V 至少 24576 行且 Q 至少 20480 行时用 256×64。两者其余形状用 128×32。32 或 64 固定使用 256 行查询，0 保留 128×32。非零要求启用 SM89 Attention |
| `--ffn-epilogue` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | P1 可设 `FFN_EPILOGUE=1`。使用 SiLU 表并融合长序列上投影与 SwiGLU，要求开启缓存 |
| `--ffn-epilogue-tuned` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | P1 的 `FFN_EPILOGUE_TUNED=1` 在 32000 至 131072 行时调整融合 FFN 线程块遍历顺序，需要 `--ffn-epilogue` |
| `--ffn-epilogue-min-rows` | 98304 | 98304 | 98304 | 98304 | 98304 | 98304 | 98304 | P1 的 `FFN_EPILOGUE_MIN_ROWS` 控制融合 FFN 最少行数，范围 16384 至 98304 |
| `--ffn-epilogue-tile-rows` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | P1 的 `FFN_EPILOGUE_TILE_ROWS` 对至少 98304 行的融合 FFN 分块，取 4096 至 65536 的 256 倍数，0 关闭 |
| `--ffn-tile-rows` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | P1 可设 `FFN_TILE_ROWS=32000`。长序列每片行数上限为 4096 到 65536 的 256 倍数，0 表示关闭。与融合上投影互斥 |
| `--bf16-gemm` | 无 | 无 | 无 | 无 | 无 | 无 | 无 | 可选 cuBLASLt 配置。仅写开关会选择内置配置 |
| `--verify-bf16-gemm` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | 逐次验证已选择的 GEMM |
| `--split-prefetch` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | 分阶段预取权重，要求禁缓存、事件卸载和精确调制 |
| `--fp8-projections` | 无 | 无 | 无 | 无 | 无 | 无 | 无 | 改变精度。仅写开关会选择 `all` |
| `--sage-attention` | 无 | 无 | 无 | 无 | 无 | 无 | 无 | 改变精度。仅写开关会选择 `mixed` |

### 4.1 P1 扩展选项

仅限单卡 BF16，默认全关。布尔开关设为 0 或 1，对应服务端的 `--no-…` 与 `--…`。详见[单卡验证和完整关闭命令](../DIT_EXTENDED.md)。

| 服务参数 | 脚本环境变量 | 默认 | 作用与依赖 |
|---|---|---|---|
| `--sm89-variant` | `SM89_VARIANT` | base | `no_lse`、`prefetch`、`head_major`、`grouped` 需要静态 SM89 内核和新版库。预取仅用于 256×32，其余形状使用 `no_lse` |
| `--inplace-qk` | `INPLACE_QK` | 0 | 只在 Q/K 投影独占存储时原地写入，依赖 QK-RoPE 和不变量复用 |
| `--qkv-bmm` | `QKV_BMM` | 0 | 单卡 32768 至 131072 行时对中间 48 层做批量投影。依赖事件预取和原地 Q/K，不能与 `--contiguous-blocks` 同开。脚本会默认开启 `INPLACE_QK` |
| `--dynamic-prefix` | `DYNAMIC_PREFIX` | 0 | 根据请求长度和显存决定前缀及第一层固定 QKV 缓存上限，依赖条件复用 |
| `--ffn-epilogue-mid` | `FFN_EPILOGUE_MID` | 0 | 24576 至 32767 行额外启用中等长度融合配置，需要 `--ffn-epilogue` |
| `--relaxed-norm` | `RELAXED_NORM` | 0 | 允许归约次序变化，依赖融合归一化 |
| `--static-attention` | `STATIC_ATTENTION` | 0 | 第一层验证后复用固定媒体间注意力，依赖条件复用 |
| `--fused-residual-gemm` | `FUSED_RESIDUAL_GEMM` | 0 | 输出投影及下投影融合门控残差，依赖融合归一化、不变量复用和融合 FFN |
| `--retain-describer` | `RETAIN_DESCRIBER` | 0 | 显存允许时保留 Qwen 描述器 GPU 副本，依赖预加载 |
| `--early-description` | `EARLY_DESCRIPTION` | 0 | 并行预处理时根据首帧提前生成描述 |
| `--content-cache` | `CONTENT_CACHE` | 0 | 按已下载内容匹配临时视频，依赖引导缓存 |
| `--result-cache-entries` | `RESULT_CACHE_ENTRIES` | 0 | 0 至 32。进程内最多 256 MiB，命中时复用 H3 视频。与 `TRACE=1` 互斥 |
| `--startup-cache` | `STARTUP_CACHE` | off | `adaln`、`lora` 或 `all`。依赖预加载和相应的 AdaLN 或合并前锁页选项 |

## 5. 启动脚本环境

在 `sglang/` 仓库根目录执行。[部署手册](DEPLOY.md)说明如何展开命令。运行记录中的 `config-run.json` 和 `launch.sh` 给出每个实例实际使用的路径、端口、设备和目录。

| 环境变量 | 脚本默认或要求 | 本次指定规则 |
|---|---|---|
| `DIT_OPT` | 未设置 | 仅限 P1。`extended` 在 [tuned](../DIT_TUNED.md) 基础上启用 `no_lse`、原地 Q/K、动态前缀和中等长度融合 FFN。1 启用[上一版组合](../DIT_OPT.md)。均允许单项覆盖。0 忽略 P1 内核选项。素材、描述、结果和启动缓存独立控制 |
| `FACESWAP_STARTUP_DIR` | `$XDG_CACHE_HOME/sglang/faceswap-h3` | 只在启动缓存启用时挂载。未设置 XDG 时使用 `$HOME/.cache`。使用所属用户独占的目录，权限 0700 |
| `GPU` | 后台必填，前台默认 `0` | 单、双、四、八卡分别选 1、2、4、8 张互异空闲卡，记录物理编号及到进程内设备的映射，数量须等于 TP × SP |
| `PORT` | `30000` | 单实例顺序测试使用 `30000`，并行实例使用独立空闲端口 |
| `SERVER_CONTAINER`、`OUT_ROOT` | 后台均必填 | 实例名及目录包含配置编号、帧长、算法、传输和批次。使用 `outputs/faceswap/` 下独立目录 |
| `FACESWAP_IMAGE` | 后台 `faceswap-l40s:service`，前台 `faceswap-l40s:vsr-zy-v1` | 主表统一 `faceswap-l40s:service` 并记录镜像 ID |
| `FACESWAP_ROOT`、`DATA_DIR` | 同级仓库及其 `datas/frame_lengths` | 固定挂载配方，数据目录始终显式指向 `../faceswap/datas/frame_lengths` 的绝对路径 |
| `MODEL_PATH`、`QWEN_PATH`、`LORA` | 由脚本查找共享权重或本地 LoRA | 展开并固定实际权重路径与版本，禁止因切换配方目录而切换 LoRA |
| `SGLANG_CONTROLLER_ROOT`、`SGLANG_DEPS` | 默认查找控制器缓存，额外依赖未设 | 显式记录控制器环境的绝对路径与版本，额外依赖未启用 |
| `FACESWAP_CPU_THREADS` | 沿用镜像 | 指定 `8`，同步设置 OMP、MKL 线程数 |
| `FACESWAP_MAX_USED_MIB` | `1024` | `1024`，后台实例启动前的设备占用预检阈值 |
| `FACESWAP_ALLOWED_ORIGINS`、`FACESWAP_MAX_INPUT_BYTES` | 空、`2147483648` | 空、`2147483648`，使用本地素材，无回调和远程访问 |
| `SGLANG_CLOUD_STORAGE_TYPE`、`SGLANG_S3_*` | 环境按需注入 | 本地验收全部未设。配置导出仅记录是否启用，凭据不落盘 |

## 6. 显式参数改造验收

服务入口已支持下列写法。[serve.sh](serve.sh) 按行展开配置。`deployment-*.json` 的 `options` 记录传入的开关，`requested` 保留解析前的自动值，`resolved` 给出依据配置可确定的结果，`execution` 为执行计划。实际命中、常驻层数、前向索引和回退以任务 `metrics.json` 为准。

- 布尔项可显式开启或关闭，例如 `--fused-norm` 与 `--no-fused-norm`。缓存使用 `--cache` 与 `--no-cache`。配置键 `no_cache` 为真时禁用缓存。
- 可选的枚举、整数、文件路径及多值预热参数须能显式表达“无”。例如 `--no-faster-steps` 表示未固定前向次数，`--no-precompute-head` 表示不预热头像。必须区分未设置、仅给开关时采用的值和显式指定的值。
- 显式默认配置与省略全部可选项的执行计划由 [test_cli_settings.py](../../../../benchmark/faceswap/test_cli_settings.py) 比对。服务参数每项只写一次。每次增删服务参数时同步更新本表和全量配置测试。
