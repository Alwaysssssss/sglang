# FaceSwap 服务启动参数取值表

本表是[测试矩阵](cli_requirement.md)的参数约定，覆盖当前 [FaceSwap 服务解析器](../../../../python/sglang/multimodal_gen/runtime/faceswap/cli.py) 的 56 个逻辑参数（不含帮助，正反开关合计一项）。一个配置由公共参数、矩阵行和对应列组成。A0 直接读取独立原版产物，不启动服务。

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
| `--operator-fusion` | 关 | 关 | 关 | 开 | 关 | 关 | 关 | 跨层融合，依赖事件卸载和不变量复用，连带开启融合归一化 |
| `--gpu-ffn` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | FFN 权重常驻 GPU |
| `--gpu-adaln` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | AdaLN 权重常驻 GPU |
| `--adaptive-ffn` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | 按序列长度选择 FFN 放置或分块，与上两项互斥 |
| `--bf16-gemm` | 无 | 无 | 无 | 无 | 无 | 无 | 无 | 可选 cuBLASLt 配置。仅写开关会选择内置配置 |
| `--verify-bf16-gemm` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | 逐次验证已选择的 GEMM |
| `--split-prefetch` | 关 | 关 | 关 | 关 | 关 | 关 | 关 | 分阶段预取权重，要求禁缓存、事件卸载和精确调制 |
| `--fp8-projections` | 无 | 无 | 无 | 无 | 无 | 无 | 无 | 改变精度。仅写开关会选择 `all` |
| `--sage-attention` | 无 | 无 | 无 | 无 | 无 | 无 | 无 | 改变精度。仅写开关会选择 `mixed` |

## 5. 启动脚本环境

在 `sglang/` 仓库根目录执行。[部署手册](DEPLOY.md)说明如何展开命令。运行记录中的 `config-run.json` 和 `launch.sh` 给出每个实例实际使用的路径、端口、设备和目录。

| 环境变量 | 脚本默认或要求 | 本次指定规则 |
|---|---|---|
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
