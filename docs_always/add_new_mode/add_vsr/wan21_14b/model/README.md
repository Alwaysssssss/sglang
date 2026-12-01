# Wan21VSRPipeline · 14B 视频超分推理架构

给定一段低清视频（LQ），`Wan21VSRPipeline` 先把画面放到目标分辨率，再用 Wan VAE 将它编码成一条连续的 latent 流。14B DiT 每次看 9 个 latent 帧，在输入视频、窗口首张 LQ 画面、固定文本和上一窗口高清结果（HQ）的共同约束下，用三步更新恢复细节。VAE 随后只解码新生成的部分。这样，任意长度的视频都可以逐窗处理，输出保持源帧率和有效帧数。[实际调度入口][pipe] · [窗口执行实现][session]

**[查看完整架构图（SVG，可放大）](wan21_vsr_14b.svg)** · [打开可编辑源图（Excalidraw）](wan21_vsr_14b.excalidraw)

图沿用参考图从总览深入模块、沿箭头标注张量的读法。参考图讲的是 Wan2.1 T2V 1.3B；这里的权重、维度、条件和时间步均取自 VSR 14B 服务路径。[T2V 参考图](../../../../alg-arch/Wan21_t2v1-3B-always.excalidraw)

## 哪些模型在什么时候工作

| 模型详解 | 权重入口 | 一次推理中何时执行 | 产物及消费者 |
| --- | --- | --- | --- |
| [UMT5 文本编码器](t5.md) · [概览图](t5.svg) · [逐层结构图](t5_layers.svg) | `model_path/text_encoder` 配合 `tokenizer` | 每个 worker 启动时一次，编码训练配方中的固定正向提示词 | BF16 文本特征 `[1,512,4096]`。合并权重后的 DiT 将其投影为 `[1,512,5120]`，供各请求复用 |
| [CLIP 视觉编码器](clip.md) · [概览图](clip.svg) · [逐层结构图](clip_layers.svg) | `model_path/image_encoder` 配合 `image_processor` | 每个窗口一次，取窗口起始 latent 对应帧组的第一张 LQ 画面 | FP32 视觉网络的倒数第二层输出转成 BF16，`[1,257,1280]`。DiT 投影后与文本拼为 `[1,769,5120]`，供本窗三步共用 |
| [Wan VAE 编码器与解码器](vae.md) · [概览图](vae.svg) · [逐层结构图](vae_layers.svg) | 同一份 `model_path/vae` | 输入端每个新增帧组编码一次；输出端按序解码有效新增 latent | 输入编码给出 16 通道 LQ latent；输出解码把 16 通道 HQ latent 还原为 RGB。两端各持一套请求级因果缓存 |
| [Wan 14B DiT 学生模型](dit.md) · [概览图](dit.svg) · [逐层结构图](dit_layers.svg) | `base_transformer/transformer` 与 `lora_dir` | 每窗三次，每个时间步调用一次相同的 40 层网络 | 通道拼接后的 `[1,36,9,h,w]` 变为速度场 `[1,16,9,h,w]`；Euler 用它推进当前 latent |

启动时 `build_model_args` 检查 teacher 结构、BF16/FP32 配置和学生采样配方。`Engine` 先编码固定文本并释放 UMT5，加载 VAE 与 CLIP，再读取超分 teacher 的 36 通道 Transformer，在加载阶段以 FP32 计算 LoRA 增量并写回模型权重。这里的 teacher 是学生的权重基座；服务执行的 DiT 只有合并后的那一份。当前样例使用 `dmd_v4_euler_step300/lora`。Tokenizer、图像处理器、Euler 更新和 FFmpeg 各负责转换或调度，均无单独的神经网络前向。[启动校验][config] · [Engine 加载][engine] · [权重清单][weights]

## 一段视频怎样穿过八个阶段

下图概括调度顺序。实线表示当前窗口的操作，虚线表示缓存或条件被再次读取。

```mermaid
flowchart TD
    A["Prepare · 源帧数、目标尺寸、窗口计划"] --> B["Read · 解码下一帧组、缩放和补边"]
    B --> C["Encode · 因果 VAE 产出一个 LQ latent"]
    C --> G{"本窗 9 个 LQ latent 已备齐？"}
    G -->|继续读取| B
    G -->|已备齐| D["Condition · 拼 y、mask 与图文 context"]
    T["启动时的 UMT5 文本投影"] -.-> D
    I["窗口起点的 LQ 帧 → CLIP → 图像投影"] -.-> D
    D --> E["Denoise · 三次 DiT 前向与 Euler 更新"]
    E -.->|末尾两个 HQ latent 供下一窗| D
    E --> F["Decode · 因果 VAE 只解码新增区间"]
    F --> W["Write · 裁剪、校色、量化并顺序写帧"]
    W -->|下一窗，复用重叠组| B
    W -->|末窗| Z["Finalize · 核对帧数、封装音轨、交付文件"]
```

1. **Prepare** 读取源视频尺寸、帧数和 FPS。指定 `target_size` 时直接读取目标高宽，指定 `scale` 时将源高宽乘倍率后取整（Python `round`）。所得高宽均须为正偶数，校验通过后再向上补齐到 16 的倍数作为生成尺寸。默认从 2K 桶中按宽高比选取，画面等比缩放到桶内。随后创建窗口计划、输入与输出 VAE 流和写入器。
2. **Read** 按全片索引取帧。首组只有第 0 帧，后续每组 4 帧。RGB 从 uint8 转为 FP32 的 `[-1,1]`，双三次缩放至有效画面，再补齐右侧与底部。末窗缺少的输入帧按时间镜像补齐。
3. **Encode** 用 VAE 后验的众数编码该组，按通道归一化后保存一个 LQ latent。同时保留该组有效画面首帧的视图，启用校色时还记录有效输出帧的色彩统计。相邻窗只编码缺失的组。
4. **Condition** 拼齐 9 个 LQ latent。首窗直接以 LQ 作为条件 `y`，mask 全零；续窗把 `y` 的前两帧替换为上一窗末尾的 HQ latent，并将对应的 4 通道 mask 全部置 1。CLIP 在两种情况下都看当前窗起点的 LQ 画面，图像 token 在前，文本 token 在后。
5. **Denoise** 在这一整窗上构造起始 latent，执行三步 DiT 和 Euler。每步都固定历史前缀，三步结束后再次回填前缀，并将结果末尾两帧复制为下一窗的 HQ 历史。详见下节。
6. **Decode** 从结果选出本窗新增且属于真实视频的 latent 区间，交给保持历史的输出 VAE 流。R0（`none`）整幅解码，R1（`decode`）只在解码端空间分块、融合重叠像素；两者遵守同一个时间窗计划。
7. **Write** 删掉补边和尾部无效帧，按设置校色。默认 `mean_std` 用原 LQ 与 SR 每帧每通道的低分辨率统计校正均值和标准差，再取整为 uint8 RGB 交给 FFmpeg。多窗且关闭对齐采集时，上窗的 CPU 写入可与下窗的 Read、Encode 重叠，在下窗 Condition 前确认完成。
8. **Finalize** 核对已写帧数与实际解码输入帧数，关闭编码器，按请求处理源音轨，写出视频及记录尺寸、配方、窗口数和步数的 JSON。[八阶段实现][session] · [帧组与窗口函数][sr] · [像素和颜色处理][engine]

## 一次 DiT 调用的张量账

全篇按 `[B,C,F,H,W]` 记视频张量，`F` 在像素域表示视频帧，在 latent 域表示 latent 帧。令生成尺寸为 `Hg × Wg`，则 `h=Hg/8`、`w=Wg/8`。下表用一次真实请求的 `Hg × Wg = 1440 × 2560` 说明，所有高宽均按 **高 × 宽** 排列。[请求元数据][example]

| 输入或中间量 | 本例形状 | 怎样使用 |
| --- | --- | --- |
| 整窗 LQ latent、条件 `y`、当前 `x` | 各 `[1,16,9,180,320]` | LQ 提供起始信号；`y` 保存干净条件；`x` 是会被三次更新的状态 |
| 前缀 mask、逐帧 timestep | `[1,4,9,180,320]`、`[1,9]` | 区分固定 HQ 和待恢复帧；一帧的 timestep 对该帧内所有 patch 生效 |
| DiT 输入 `cat(x,mask,y)` | `[1,36,9,180,320]` | 以通道为轴拼接，按 `1×2×2` patch 切分，得到 `9×90×160 = 129600` 个视频 token，每个宽 5120 |
| 图文 context | `[1,769,5120]` | 257 个视觉 token、512 个文本位置；各层分别对图像和文本计算交叉注意力 |
| 速度预测 `v` | `[1,16,9,180,320]` | 40 层网络输出经投影及 unpatchify 回到 latent 网格，供 FP32 Euler 更新 |

**三步如何从 LQ 走向 HQ。** 每窗以 `seed + 窗口序号`（从 0 起）在 GPU 生成一次 FP32 高斯噪声 ε，初值为 `x = 0.4 × LQ + 0.6 × ε`。令 `b` 为从 1 降到 0 的桥接坐标，实际噪声水平为 `0.6b`。DiT 接收的时间步是 `1000 × 0.6b`，输出速度对应单位噪声水平的变化。更新为 `x ← x + 0.6 × (b_next − b) × float(v)`。[采样公式][sr] · [Denoise 调用点][session]

| 步 | b → b_next | 待恢复位置的 timestep | FP32 更新 |
| --- | --- | ---: | --- |
| 1 | 1 → 0.5 | 600 | x − 0.30v₁ |
| 2 | 0.5 → 0.25 | 300 | x − 0.15v₂ |
| 3 | 0.25 → 0 | 150 | x − 0.15v₃ |

续窗在**每次前向前**执行 `x[:,:,:2] = y[:,:,:2]`，并把对应 timestep 置 0。最后一次更新后再写回一次，以保持交接值。终点 `b=0` 是第三次更新的落点。服务固定 CFG=1，每个表格行恰好调用一次 DiT。视频细节始终有两条来源，逐位置的 LQ/HQ 条件进入 patch embedding，窗口画面和固定文本进入交叉注意力。[配方约束][config] · [DiT 前向][ditcode]

## 121 帧实例：镜像、重叠和输出裁剪分别发生在哪里

仓库的 R1 记录为输入 `496×864`、输出 `1440×2508`、生成 `1440×2560`，帧率 24。右侧 52 列仅参与生成。对 `N` 个真实帧，需要 `L = 1 + ceil((N−1)/4)` 个真实 latent 组，所以该片有 31 组。第 0 组覆盖帧 0，第 j 组（j≥1）覆盖帧区间 `[4j−3,4j+1)`。下表区间从 0 起，左闭右开。[真实输出与累计写帧数][example] · [窗口规划函数][sr]

| 窗 | DiT 所见 latent 索引 | 固定 HQ 前缀 | 本窗送去解码的 latent | 写出的源帧区间 | 帧数 |
| ---: | --- | --- | --- | --- | ---: |
| 0 | [0,9) | 无 | [0,9) | [0,33) | 33 |
| 1 | [7,16) | [7,9) | [9,16) | [33,61) | 28 |
| 2 | [14,23) | [14,16) | [16,23) | [61,89) | 28 |
| 3 | [21,30) | [21,23) | [23,30) | [89,117) | 28 |
| 4 | [28,37) | [28,30) | [30,31) | [117,121) | 4 |

首窗 9 个 latent 对应 `1+8×4=33` 张像素帧。进入第二窗时，起点为第 7 组，因此 CLIP 取源帧 25；该窗首个新输出则是帧 33。末窗第 31 至 36 组来自镜像输入，保持 DiT 形状固定。它们参与注意力计算，解码范围只到组 30。于是一次请求共编码 37 个 LQ 组、执行 5 次 CLIP 和 15 次 DiT 前向，解码 31 个有效 latent，输出恰好 121 帧。若输入仅 34 帧，则第二窗仍完整采样，新增的一个 latent 可解出 4 帧，Write 仅取其中一帧。[分组、补尾与截取][session]

## 为什么跨窗要保存三种历史

| 请求内状态 | 持有方 | 下一窗如何使用 |
| --- | --- | --- |
| LQ latent 和起始画面 | `RequestState.lq_latents / clip_frames` | 窗尾保留重叠组，下次拼窗复用其 LQ 条件、取窗首 CLIP 输入 |
| 最近两个已生成 HQ latent | `RequestState.history` | 值来自上窗最终 latent，直接提供 `y` 和 `x` 的干净前缀，省去解码像素再编码 |
| VAE 时间卷积特征 | 两个 `StreamingVAE` 实例，各自的 encoder / decoder cache | 输入编码器沿 LQ 时间轴继续，输出解码器沿 HQ 时间轴继续。R1 的每个空间 tile 保存自己的解码历史 |

请求结束时释放这些状态，模型权重、固定文本及其投影留在 worker。显存调度也按生命周期区分：DiT 可逐层预取，Decode 前释放其卸载管理器持有的 block；VAE 因果缓存可在空闲阶段移到主机；R0 提取完本窗图像特征后把 FP32 CLIP 移回 CPU，为整幅解码留空间。八个 stage 对应八个调度边界，公共模型权重由同一个 `Engine` 持有。[状态管理][session] · [流式 VAE][stream] · [模型加载][engine]

[pipe]: ../../../../../python/sglang/multimodal_gen/runtime/pipelines/wan21_vsr_pipeline.py
[session]: ../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py
[config]: ../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/config.py
[sr]: ../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py
[engine]: ../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py
[ditcode]: ../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py
[stream]: ../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py
[example]: ../../../../../output_results/vsr_wan21_14b/handoff-20261130-VrmBjd/before/full.json
[weights]: ../../../../../output_results/vsr_wan21_14b/weights_manifest.json
