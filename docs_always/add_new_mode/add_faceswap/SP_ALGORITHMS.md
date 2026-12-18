# H3 换脸的五种 SP 算法

**在 4 张 L40S 上，90 帧优先用默认的 Ulysses，362 帧的 Ring、Ulysses 和 USP 耗时接近。** 采用 Ulysses 2 × Ring 2 的 USP，90 帧整片用时 78.90 秒，比 Ulysses 多 5.16 秒，比 Ring 少 6.72 秒。362 帧用时 437.92 秒，比 Ulysses 多 2.42 秒，比 Ring 多 5.17 秒。每种配置各测一次，长片的差距不足以判断稳定排名。

[逐次前向、显存、画质和文件哈希](H3_SP_ALGORITHMS.json) · [并行原理](PARALLEL_GUIDE.md#probes) · [复现整片测试](#复现整片测试)

## 四卡实测

“去噪变化”是相对同帧数 Ulysses 的耗时变化，负值表示耗时缩短。“后 8 次”是排除首个前向后的单次前向中位数。显存为去噪结束时记录的四卡分配峰值中的最大值。

| 帧数 | 算法 | 去噪秒 | 去噪变化 | 后 8 次中位秒 | 整片秒 | 峰值 GiB | 去噪相对历史单卡 | 整片相对历史单卡 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 90 | Ulysses | **46.09** | 基准 | 4.50 | **73.75** | 38.62 | 2.94× | 2.67× |
| 90 | Hidden All-Gather | 51.17 | +11.04% | 5.06 | 79.39 | 38.65 | 2.65× | 2.48× |
| 90 | KV All-Gather | 68.60 | +48.86% | 7.00 | 96.36 | 39.24 | 1.97× | 2.04× |
| 90 | Ring | 57.38 | +24.51% | 5.86 | 85.63 | 39.14 | 2.36× | 2.30× |
| 90 | USP（2×2） | 50.78 | +10.18% | 5.08 | 78.90 | 39.47 | 2.67× | 2.49× |
| 362 | Ulysses | 333.10 | 基准 | 36.89 | 435.50 | 36.74 | 3.79× | 3.14× |
| 362 | Hidden All-Gather | 361.11 | +8.41% | 40.03 | 463.35 | 36.92 | 3.50× | 2.95× |
| 362 | KV All-Gather | 424.61 | +27.47% | 47.12 | 526.67 | 39.09 | 2.98× | 2.59× |
| 362 | Ring | **330.41** | −0.81% | 36.58 | **432.75** | 38.69 | 3.82× | 3.16× |
| 362 | USP（2×2） | 335.57 | +0.74% | 37.21 | 437.92 | 39.97 | 3.76× | 3.12× |

90 帧五种算法的四卡常驻层数均为 33、50、50、50 层。362 帧 USP 为 24、44、44、44 层，其他四种算法为 25、44、44、44 层。USP 需要同时保留本地和按头重排后的 Q/K/V，还要为 Ring 的 K/V 轮转和 FP32 合并预留空间。长片的单卡最大分配峰值比 Ulysses 高 3.23 GiB。

## 成片验收

下表以原版 CLI 的 29 次前向成片为参照。SSIM 门槛应用于全片平均值，另有最差帧、局部误差、时序和音轨等检查。

| 帧数 | 算法 | 平均 Y SSIM | 最低单帧 Y SSIM | Y PSNR（dB） | Y SSIM > 0.99 的帧数 | 验收 |
|---:|---|---:|---:|---:|---:|---|
| 90 | Ulysses、Hidden、KV | 0.990688 | 0.989609 | 47.51 | 87/90 | 通过 |
| 90 | Ring | 0.990667 | 0.989470 | 47.46 | 87/90 | 通过 |
| 90 | USP（2×2） | 0.990610 | 0.989487 | 47.46 | 86/90 | 通过 |
| 362 | Ulysses、Hidden、KV | 0.990276 | 0.988930 | 46.12 | 274/362 | 通过 |
| 362 | Ring | 0.990237 | 0.988365 | 46.14 | 261/362 | 通过 |
| 362 | USP（2×2） | 0.990222 | 0.988302 | 46.22 | 257/362 | 通过 |

所有算法相对原版 29 次前向成片都存在差异。另以相同的 9 次前向 Ulysses 为参照，Hidden 和 KV 的 `result.mp4` 均与同长度的 Ulysses 文件逐字节一致。Ring 和 USP 的两段视频每帧都有像素差异。下表单独比较注意力算法切换后的变化。

| 参照 | 算法 | 90 帧平均 Y SSIM | 90 帧 Y PSNR（dB） | 362 帧平均 Y SSIM | 362 帧 Y PSNR（dB） |
|---|---|---:|---:|---:|---:|
| Ulysses | Ring | 0.991054 | 48.28 | 0.991137 | 48.46 |
| Ulysses | USP（2×2） | 0.990960 | 48.19 | 0.991118 | 48.42 |

## 如何选择算法

通过 `--dit-sp-algorithm` 选择算法，通过 `--dit-sp` 选择序列分片数。默认继续用 Ulysses。所有算法共用 H3 的权重、50 层主干、全局注意力、调度器和音视频输出头。每个查询都能访问整条联合序列的 K/V。

| 参数值 | 注意力层怎样分工 |
|---|---|
| `ulysses` | 各卡对本地行投影 Q/K/V，按头交换，计算全序列注意力，按行送回。 |
| `hidden` | [Hidden All-Gather](../../../python/sglang/multimodal_gen/runtime/faceswap/parallel.py) 先全收集归一化和调制后的 5376 维隐藏状态，再按头切分投影列。每卡用完整 RoPE 位置表，末层仅投影目标查询。输出按行送回。 |
| `kv` | [KV All-Gather](../../../python/sglang/multimodal_gen/runtime/faceswap/parallel_exchange.py) 保留本地 Q，一次收齐各卡打包的 K/V。每卡直接得到自己负责的行。 |
| `ring` | [Ring Attention](../../../python/sglang/multimodal_gen/runtime/faceswap/parallel_ring.py) 保留本地 Q，用两个缓冲区轮流发送、接收 K/V。每块调用 FA2，根据对数归一化因子在 FP32 累积结果。中间 BF16 舍入会造成差异。 |
| `usp` | [Ulysses 2 × Ring 2](../../../python/sglang/multimodal_gen/runtime/faceswap/parallel_usp.py) 在相邻两卡间按头交换 Q/K/V，再与另一组中负责相同头的卡环传 K/V。两块注意力用 FP32 合并，最后按行送回。 |

四卡 USP 使用 `--dit-sp 4 --dit-sp-algorithm usp`，要求 TP1。按进程内的卡号，Ulysses 分组为 (0, 1) 和 (2, 3)，每卡负责半段序列的 28 个头。Ring 分组为 (0, 2) 和 (1, 3)，各传一次 K/V。末层即使前两张卡没有目标查询，仍需向后两张卡提供 K/V。

Hidden、KV 和 Ring 需要 SP 大于 1，TP × SP 总卡数可为 2、4、8。同一 TP 分片的各卡组成一个 SP 组。默认传输为 `torch`，纯 SP 还可使用 `--dit-sp-transport p2p`，要求 CUDA 12 和卡间双向 peer access。传输选项与算法分开设置。

## 计时与验收

2026-12-16，单机 4 张 L40S（物理卡 4–7，PCIe PHB），BF16、FA2、TP1、SP4、`torch`。每种算法分别启动一个 direct 批处理进程，预加载模型和同一头像，先处理 `case2_090f`，再处理 `case2_362f`。两段均为 1024×576，seed 42，输入视频缓存未命中。USP 在同日单独补测，其他四种算法沿用上一轮实测。Ulysses 使用接入新算法前的默认路径。

固定 `--denoise-profile faster --faster-steps 9`。逐个核对了 29 次调度更新、9 个 GPU 前向计时，以及真实评估索引 `0, 1, 6, 11, 16, 21, 24, 26, 28`。普通层用 33,739 或 127,711 行，末层只对最后 15,852 或 62,838 行做查询。各次真实前向仍计算 50 层。

- **去噪**取 `denoise.parallel.dit_s`，包含放置权重、前向、预测校正、调度更新和同步。90 帧为每个进程首次推理，包含初次编译开销。
- **整片**取 `total_excluding_load_s`，包含请求内的视频准备、编码、去噪、解码、保存和后处理。预加载、头像预热与画质打分在计时之外。
- **画质**对照各自的原版 29 次前向成片。要求平均亮度 SSIM 严格大于 0.99，并通过[逐帧质量、时序、输入及音轨检查](../../../benchmark/faceswap/quality.py)。与 Ulysses 的文件一致性另比较 `result.mp4` 的 SHA-256。
- **加速比**为基准耗时除以本次耗时。单卡沿用[历史同为 9 次前向的去噪日志](H3_SP_FAST.json)和[整片记录](H3_BENCHMARKS.csv)。单卡计时边界和预热状态有差异，90 帧历史单卡还包含较长的保存时间。比较 SP 算法时优先看本轮同卡数耗时。每个配置、每段素材各跑一次。

## 复现整片测试

在 `sglang/` 根目录执行。环境沿用 [H3 部署说明](README.md#环境准备)。下面将与 L40S 镜像匹配的推理脚本写入独立输出目录，避免改变同级 `faceswap/` 工作树。若已有对应脚本，可直接指定 `FACESWAP_ROOT`。外层选择空闲的四张 GPU。

```bash
mkdir -p "$PWD/outputs/faceswap"
out=$(mktemp -d "$PWD/outputs/faceswap/sp-algorithms-XXXXXXXX")
export DATA_DIR="$(realpath ../faceswap/datas/frame_lengths)"
export FACESWAP_ROOT="$out/recipe"
mkdir -p "$FACESWAP_ROOT"
git -C ../faceswap show 68dccdc:infer_headswap.py > "$FACESWAP_ROOT/infer_headswap.py"
export GPU=4,5,6,7 FACESWAP_CPU_THREADS=8
algorithms=(ulysses hidden kv ring usp)  # 只测四卡 USP 时用 algorithms=(usp)
for algorithm in "${algorithms[@]}"; do
  OUT_ROOT="$out/$algorithm" bash benchmark/faceswap/run.sh batch \
    --preload --pin-before-merge --stage-conditioner \
    --denoise-profile faster --faster-steps 9 \
    --precompute-head case2_090f/input/2.png 1024 576 42 \
    --dit-sp 4 --dit-sp-algorithm "$algorithm" --dit-sp-transport torch \
    --case case2_090f --case case2_362f --check-quality \
    >"$out/$algorithm.log" 2>&1
done
```

每组的 `bench-*/case2_*f-1.json` 有逐帧验收结果，任务目录的 `metrics.json` 有计时和显存记录。查看 `denoise.parallel.algorithm`、`transport`、`forward_s` 和 `dit_s`。历史记录缺少 `algorithm` 时对应 Ulysses。使用 `bench-sp-fast` 可单独配对比较同一算法的两种传输，该工具在 VAE 解码前停止。

## 单层回归

沿用上面的环境变量，执行 `FACESWAP_TEST_LONG=1 bash benchmark/faceswap/run.sh test-parallel`。本轮 38 项通过，另有 7 项需要 8 张 GPU，未运行。

[数值测试](../../../benchmark/faceswap/test_parallel_exchange.py)在非默认 CUDA 流上对照未切分的 BF16 FA2，包含 SP2、SP4 和 TP2×SP2 的不等长分片、部分查询和空查询。SP4 长序列合成测试使用上述两组真实行数、全部查询和末层目标查询，覆盖 Hidden、KV、Ring、USP 的 `torch` 和 `p2p` 传输。隐藏状态使用较窄的合成输入，投影后保留 H3 的 56 头、每头 128 维和 96 维 RoPE。Hidden 和 KV 按 `rtol=0.01, atol=0.002` 对照，Ring 和 USP 按不超过 4096 行的分块检查相对 L2 小于 0.005。两种传输的整片性能不能从单层测试推算。
