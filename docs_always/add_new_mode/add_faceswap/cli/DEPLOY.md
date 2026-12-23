# FaceSwap 服务部署与复测

本页从 `sglang/` 根目录执行，使用 [serve.sh](serve.sh) 生成[全部 90 项服务参数](cli_parameters.md)。配置编号对应[测试矩阵](cli_requirement.md)。同一个脚本既能打印展开后的命令，也能启动服务。A0 直接复用原版文件。按帧长和卡数选择部署命令见[实测报告](RESULTS.md)。

需要限制所有请求使用 29 次真实前向时，见 [P 系列部署与实测](PIPELINE.md)。八卡混合片长可用 `VAE_GPUS=auto`，详见[动态分卡和长片复测](PIPELINE_NEXT.md)。

单张 L40S 首次使用或从旧版升级时，先运行 `bash benchmark/faceswap/sm89/build.sh`。用 `GPU=0 DIT_OPT=tuned CACHE_ENTRIES=2 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh P1` 启用[按形状调优和双条目缓存](../DIT_TUNED.md)。`DIT_OPT=1` 选择[上一版组合](../DIT_OPT.md)。改成 `DIT_OPT=0 CACHE_ENTRIES=1` 重启即可恢复原 P1。默认关闭内核优化、每类缓存一条。也可省略总开关并使用[独立选项](../SINGLE_GPU_KERNELS.md)。只开 FFN 和末层裁剪无需编译 Attention。

单卡 P1 还可以设 `DIT_OPT=extended` 试用[中等长度 FFN、原地 Q/K 和动态显存预算](../DIT_EXTENDED.md)。启动缓存 `STARTUP_CACHE=all` 和相同请求的结果缓存 `RESULT_CACHE_ENTRIES=2` 都需要独立启用。要求每次实际执行 29 步时，请保持 `RESULT_CACHE_ENTRIES=0`。重启前用 `bash docs_always/add_new_mode/add_faceswap/cli/serve.sh --print P1` 检查展开参数。

跨阶段并行、流式输出、缓存和多实例调度详见[端到端流水线](PIPELINE_FLOW.md)。使用 `FACESWAP_PIPELINE=1` 开启跨请求调度，使用 `FACESWAP_RUNTIME=direct` 允许后处理与下一条 GPU 推理重叠。默认仍为 SGLang 服务。

## L40S 按形状调优

已有服务镜像时，先重新编译共享库。下面的命令只预览，选择一条去掉 `--print` 即可启动。四个 P 系列配置均保留原画布、稠密双向注意力、BF16 主干、敏感算子的 FP32 和完整 29 步。分块变化可能带来舍入差异。

```bash
bash benchmark/faceswap/sm89/build.sh
CLI=docs_always/add_new_mode/add_faceswap/cli
GPU=0 DIT_OPT=extended QKV_BMM=1 bash "$CLI/serve.sh" --print P1
GPU=0,1 SP_TUNED=1 bash "$CLI/serve.sh" --print P2
GPU=0,1,2,3 SP_TUNED=1 bash "$CLI/serve.sh" --print P4
GPU=0,1,2,3,4,5,6,7 SP_TUNED=1 bash "$CLI/serve.sh" --print P8
```

- P1 的 `QKV_BMM=1` 在原有两个预取槽和本次请求的常驻层内按 Q、K、V 顺序存储权重。首层复用和末层目标查询走原路径。仅启用批量投影可省略 `DIT_OPT`。显式设置 `DIT_OPT=0` 会关闭单卡内核优化。
- `SP_TUNED=1` 在 P2 保留 torch 传输，在 P4 和 P8 选择 P2P，后两者要求全部卡对支持 CUDA peer access。P4 也可直接运行 `bash "$CLI/serve.sh" P4 ulysses p2p` 独立比较传输开销。关闭时去掉显式传输参数，并设 `SP_TUNED=0` 重启。
- [调度表](../../../../python/sglang/multimodal_gen/runtime/faceswap/parallel_attention.py)按实际打包行数选普通层的计算分块和传输头数，末层保留 FA2。旧版库、内核自检不通过或未覆盖的形状保留 FA2。P4 和部分长度的 P8 在归一化和旋转时直接生成本卡的发送缓冲。P2 在每张卡的本地 FFN 行数达到 49152 且布局、自检通过时可融合上投影和 SwiGLU。
- P8 每卡 7 个头。15,360 至 32,767 行分为 3、3、1 头三批，在上一批做全局注意力时传下一批。此段和 65,536 至 131,072 行启用融合打包，按末组的实际宽度写入，不补零。32,768 至 65,535 行已有三批流水，保留独立打包以避免额外编译。其他长度沿用原路径。已支持 SP 的 SM89 库可以继续使用。
- 在 `metrics.json` 的 `denoise.parallel` 中检查 `sp_attention`、`sp_head_groups`、`sp_kernel_calls`、`sp_kernel_fallbacks`，以及适用时的 `sp_packed_blocks` 和 `sp_ffn_calls`。短片可能只改头分组，此时 `sp_attention` 仍为 `fa2`。单卡查看 `denoise.invariants` 下的 `qkv_bmm_calls` 和 `qkv_bmm_fallbacks`。

## 环境和启动

主机需要可用的 L40S、NVIDIA 容器运行时、Docker、Bash、Python 3、curl、flock、uv 及同级 `faceswap` 源码与数据。首次构建使用本机基础镜像 `faceswap-l40s:vsr-zy-v1`。已有服务镜像和控制器时可跳过构建。

```bash
bash benchmark/faceswap/build_service.sh
export SGLANG_CONTROLLER_ROOT="$HOME/.cache/sglang/faceswap-controller-py312"
bash benchmark/faceswap/prepare_controller.sh "$SGLANG_CONTROLLER_ROOT"
```

下面用四卡 D2 示范。每次只启动选中的实例。若更换路径，显式设置 `MODEL_PATH`、`QWEN_PATH` 和 `LORA`。脚本默认使用本批次的共享模型路径。原版素材位于只读的 `DATA_DIR`。下载目录与服务任务目录分开。

```bash
CLI=docs_always/add_new_mode/add_faceswap/cli
export FACESWAP_ROOT="$(realpath ../faceswap)"
export DATA_DIR="$FACESWAP_ROOT/datas/frame_lengths"
export GPU=0,1,2,3 PORT=30000
export SERVER_CONTAINER="faceswap-d2-$(date -u +%Y%m%dT%H%M%S)-$$"
export OUT_ROOT="$PWD/outputs/faceswap/$SERVER_CONTAINER"
export BASE="http://127.0.0.1:$PORT"
bash "$CLI/serve.sh" --print D2 ulysses torch
bash "$CLI/serve.sh" D2 ulysses torch
docker logs --tail 20 "$SERVER_CONTAINER"

wait_for_faceswap() {
  local attempt
  for attempt in {1..600}; do
    if curl --noproxy '*' -fs --max-time 4 "$BASE/health" |
        python3 -c 'import json,sys; s=sys.stdin.read(); sys.exit(not (s and json.loads(s).get("status")=="ok"))'
    then return 0; fi
    sleep 2
  done
  docker logs --tail 60 "$SERVER_CONTAINER"
  return 1
}
wait_for_faceswap
```

`--print` 只展开环境和底层 `bash benchmark/faceswap/run.sh service --runtime sglang ...` 命令。`run.sh` 负责挂载本地路径，注入容器内 `--host 0.0.0.0 --port 30000 --faceswap-root /app`、模型、Qwen、LoRA 和数据及输出目录，并将端口仅发布到宿主回环地址。脚本按本地测试关闭对象存储和远端访问。用物理 GPU 编号启动，容器内工作进程可见序号为 0 到卡数减一。GPU 必须互异且空闲。后台启动会预检占用、端口、权重和参数。

## 各组可复制命令

下表每行都是独立选择，替换示例中的启动行。保留同一终端的 `CLI`、`PORT`、`SERVER_CONTAINER`、`OUT_ROOT` 和 `BASE`。对照测试必须使用新的实例名和目录。不要把下表整段顺序执行。同卡数或同端口切换时先停止旧实例。所有变体均可在脚本文件名后插入 `--print`。

| 组别 | 采样 | 启动命令 |
|---|---|---|
| A1 | exact | `GPU=0 bash "$CLI/serve.sh" A1 ulysses torch` |
| A2 | exact | `GPU=0 bash "$CLI/serve.sh" A2 ulysses torch` |
| A3 | exact | `GPU=0 bash "$CLI/serve.sh" A3 ulysses torch` |
| A4 | fast | `GPU=0 bash "$CLI/serve.sh" A4 ulysses torch` |
| B1 | exact | `GPU=0,1 bash "$CLI/serve.sh" B1 ulysses torch` |
| B2 | fast | `GPU=0,1 bash "$CLI/serve.sh" B2 ulysses torch` |
| B3 | fast | `GPU=0,1 bash "$CLI/serve.sh" B3 ulysses torch` |
| C1 | exact | `GPU=0,1 bash "$CLI/serve.sh" C1 ulysses torch` |
| C2 | fast | `GPU=0,1 bash "$CLI/serve.sh" C2 hidden torch` |
| C2 | fast | `GPU=0,1 bash "$CLI/serve.sh" C2 kv torch` |
| C2 | fast | `GPU=0,1 bash "$CLI/serve.sh" C2 ring torch` |
| C2 | fast | `GPU=0,1 bash "$CLI/serve.sh" C2 ulysses torch` |
| C3 | exact | `GPU=0,1 bash "$CLI/serve.sh" C3 ulysses torch` |
| C4 | fast | `GPU=0,1 bash "$CLI/serve.sh" C4 hidden torch` |
| C4 | fast | `GPU=0,1 bash "$CLI/serve.sh" C4 kv torch` |
| C4 | fast | `GPU=0,1 bash "$CLI/serve.sh" C4 ring torch` |
| C4 | fast | `GPU=0,1 bash "$CLI/serve.sh" C4 ulysses torch` |
| D1 | exact | `GPU=0,1,2,3 bash "$CLI/serve.sh" D1 ulysses torch` |
| D2 | fast | `GPU=0,1,2,3 bash "$CLI/serve.sh" D2 hidden torch` |
| D2 | fast | `GPU=0,1,2,3 bash "$CLI/serve.sh" D2 kv torch` |
| D2 | fast | `GPU=0,1,2,3 bash "$CLI/serve.sh" D2 ring torch` |
| D2 | fast | `GPU=0,1,2,3 bash "$CLI/serve.sh" D2 ulysses torch` |
| D2 | fast | `GPU=0,1,2,3 bash "$CLI/serve.sh" D2 usp torch` |
| E1 | exact | `GPU=0,1,2,3,4,5,6,7 bash "$CLI/serve.sh" E1 ulysses p2p` |
| E1 | exact | `GPU=0,1,2,3,4,5,6,7 bash "$CLI/serve.sh" E1 ulysses torch` |
| E2 | fast | `GPU=0,1,2,3,4,5,6,7 bash "$CLI/serve.sh" E2 hidden torch` |
| E2 | fast | `GPU=0,1,2,3,4,5,6,7 bash "$CLI/serve.sh" E2 kv torch` |
| E2 | fast | `GPU=0,1,2,3,4,5,6,7 bash "$CLI/serve.sh" E2 ring torch` |
| E2 | fast | `GPU=0,1,2,3,4,5,6,7 bash "$CLI/serve.sh" E2 ulysses p2p` |
| E2 | fast | `GPU=0,1,2,3,4,5,6,7 bash "$CLI/serve.sh" E2 ulysses torch` |
| F1 | fast | `GPU=0,1,2,3 bash "$CLI/serve.sh" F1 ulysses torch` |

F2 的 `F2_SOURCE`、并行算法、传输和卡数取该帧长合格的双卡、四卡、八卡 fast 中整片耗时最低的一行。实际入选行及两条完整命令见[结果报告](RESULTS.md)。F2 保留该行其他设置，仅调整采样和真实前向次数。单卡无 SP，TP2 基础组也不启用 SP。`usp` 只用于 TP1 × SP4。P2P 对照使用纯 SP8 Ulysses。部署八卡实例时，E1 对应 `exact`，E2 对应 `fast`，从 E2 派生的 F2 使用 `F2_SOURCE=E2` 和 `faster`。使用 P2P 前应确认所选设备之间支持双向 peer access。

## 发送请求、跟踪任务和下载

下方函数生成与测试相同的本地请求。第一次执行函数定义后，按当前服务的配置选择对应的调用。90 和 362 帧都使用完整源长度。每次调用创建新的任务 ID，保存请求与响应，下载结果并核对服务文件。

```bash
submit_faceswap() (
  set -euo pipefail
  local n="$1" profile="$2" extra='' task folder state sample
  case "$n" in 90|362) ;; *) return 2 ;; esac
  case "$profile" in exact|fast) ;; faster) extra=',"faster_steps":9' ;; *) return 2 ;; esac
  printf -v sample 'case2_%03df/input' "$n"
  task="swap-$n-$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
  folder="$OUT_ROOT/client/$task"
  mkdir -p "$folder"
  cat > "$folder/request.json" <<EOF
{
  "taskId":"$task",
  "video_input_path":"$sample/input.mp4",
  "head_image_path":"$sample/2.png",
  "num_frames":"auto",
  "frame_strategy":"pad_reflect",
  "seed":42,
  "preserveAudio":true,
  "outputFormat":"mp4",
  "output_storage":"local",
  "timeout":-1,
  "denoise_profile":"$profile"$extra
}
EOF
  curl --noproxy '*' -fsS -H 'Content-Type: application/json' \
       --data-binary "@$folder/request.json" "$BASE/v1/videos/faceswaps" > "$folder/accepted.json"
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("code")==0 else str(d))' "$folder/accepted.json"
  while true; do
    curl --noproxy '*' -fsS "$BASE/v1/videos/$task" > "$folder/status.json"
    state=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["status"], d["progress"])' "$folder/status.json")
    echo "$task $state"
    case "$state" in
      completed*) break ;;
      failed*) cat "$folder/status.json"; return 1 ;;
    esac
    sleep 2
  done
  curl --noproxy '*' -fsS "$BASE/v1/videos/$task/content" -o "$folder/result.mp4"
  cmp "$folder/result.mp4" "$OUT_ROOT/$task/result.mp4"
  sha256sum "$folder/result.mp4"
  cat "$OUT_ROOT/$task/metrics.json"
)

# D2 的 90 帧请求
submit_faceswap 90 fast
# 独立测新头像时，先停止并重启一个同配置的新实例，再提交 362 帧
submit_faceswap 362 fast
```

实际路径分别为 `case2_090f/input/input.mp4` 与 `case2_090f/input/2.png`、`case2_362f/input/input.mp4` 与 `case2_362f/input/2.png`。改用 A1、A2、A3、B1、C1、C3、D1 或 E1 时传 `exact`，F2 传 `faster`。部署决定权重、精度、卡数、传输、可用缓存和默认采样。单个请求可覆盖采样档位和合法的 `faster_steps`，下一个未指定档位的任务继续使用部署默认值。`--reference`、`--no-optimize` 和 `--no-cache` 均限制快速采样。其他请求格式及错误码见 [服务接入说明](../SERVICE.md)。

## 场景、指标和停止

- 主表每条用新实例。两段的头像内容一致，直接连续提交会复用素材。测试预热头像用 `WARM_HEAD=90 GPU=0,1,2,3 bash "$CLI/serve.sh" D2 ulysses torch`，362 帧将 `90` 改成 `362`，画布和 seed 固定为 1024×576 和 42。测试重复请求时在同一实例用同样的参数调用两次 `submit_faceswap`。
- 配置见 `$OUT_ROOT/deployment-*.json`，预加载和预计算见 `launch-*/startup.json`。未预加载的 A1 在首请求加载。任务目录下 `metrics.json` 的 `deployment_file` 关联实例，`execution` 和 `denoise` 反映任务实际执行，`post_breakdown` 表示服务走了并行后处理。`total_excluding_load_s` 是主表整片时间。实际首请求还应计入模型加载，服务从零启动还要计入就绪等待。
- 仅做逐步对照时设置 `TRACE=1`。用 `python3 benchmark/faceswap/compare_trace.py "$REF" "$CAND" --output trace.json` 比对含 `latents.json` 的任务目录。用相同引擎环境执行 `python3 benchmark/faceswap/quality.py "$DATA_DIR/case2_090f/output" "$OUT_ROOT/$TASK"`，输出逐帧数据与质量结论。362 帧替换样本目录。`quality.py` 调用 `parity.py`，另外用 SHA-256 核对文件。任务间比较仅针对同一帧长。
- 停止前等待当前任务终态。以下操作仅针对自己刚启动的实例，输出保留在宿主目录。下一组重新设置实例名、端口、目录、GPU 和 `BASE`，再启动并检查健康状态。

```bash
docker logs "$SERVER_CONTAINER" > "$OUT_ROOT/server.log" 2>&1
docker stop --time 120 "$SERVER_CONTAINER"
docker rm "$SERVER_CONTAINER"
```

