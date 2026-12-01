# DiT：一个窗口如何从 LQ latent 恢复出 SR latent

`Wan21VSRPipeline` 的去噪网络是 VSR 专用的 `WanTransformer3DModel`。每次前向读取一个窗口的当前状态、历史前缀、LQ 条件和图文上下文，预测该窗口的 **16 通道速度场**。固定 student 对同一窗口调用三次 DiT，由外层 Euler 更新得到 SR latent。空间放大在进入 VAE 前已完成。DiT 的输入与输出共用目标画幅的 latent 网格，模型在这个网格中恢复细节。[窗口去噪调用](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L247) · [主干 forward](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L735)

![Wan2.1 VSR DiT 去噪主干](dit.svg)

## DiT 稀疏注意力、图文分支与逐帧调制

![DiT 稀疏注意力、图文分支与逐帧调制](dit_layers.svg)

## 1. 启动时得到哪一套权重

`base_transformer/transformer/` 是 step 2600 已合并的 SR teacher。服务按其配置实例化 I2V 的 36 入、16 出主干，再合入 `dmd_v4_euler_step300/lora`。teacher 提供初值，合并后的 student 独自执行每一步。固定 student 的 rank 和 alpha 都为 128，缩放系数为 1。对每个匹配的权重执行 `W ← cast_dtype(fp32(W) + (alpha/rank) × fp32(B) @ fp32(A))`。本 adapter 的 `full_train_modules=[]`，全部增量均是成对的低秩矩阵。[加载与合并](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py#L478) · [权重挂载示例](../wan21_14b_usage.md) · [student adapter 配置](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/ckpts/dmd_v4_euler_step300/lora/lora_config.json)

| 每个 block 的合入位置 | 线性层数 |
| --- | ---: |
| 自注意力 `attn1` 的 Q、K、V、输出投影 | 4 |
| 交叉注意力 `attn2` 的 Q、文本 K/V、图像 K/V、输出投影 | 6 |
| FFN 升维、降维 | 2 |

40 层共有 480 处合并位置，adapter 中的 960 个 BF16 张量共含 718,274,560 个标量。按 teacher 的 4 个 safetensors 文件头统计，主干本身有 1,303 个张量，共 16,394,878,784 个标量。“14B”沿用 Wan2.1-I2V-14B 系列名。低秩矩阵在启动阶段折入已有权重，因此推理时的张量形状与主干一致。[teacher 分片索引](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/outputs_wan21/teachers/sr_ar_mix_r128_sta_s06_degE__step_2600__lora/transformer/diffusion_pytorch_model.safetensors.index.json) · [外部权重文件统计](../wan21_14b_usage.md#推理权重大小)

## 2. 一次前向的接口

以下用 `H×W` 表示**补边后的生成画布**，`h=H/8, w=W/8` 是 latent 空间尺寸。每窗固定 `F=9` 个 latent 帧，单视频请求 `B=1`。首窗前缀长度 `p=0`，续窗 `p=2`。缓存的上一窗 SR 尾部在续窗中作为已知历史。

| 输入 | 形状 | 内容与调用频率 |
| --- | --- | --- |
| 当前状态 `x` | `[B,16,F,h,w]` | 初值为带噪 LQ。每一步前重新把前 `p` 个位置钉回历史 SR |
| `mask` | `[B,4,F,h,w]` | 每窗构造一次，四个通道都在历史位置取 1、其余位置取 0，对齐原 I2V 打包格式 |
| 条件 `y` | `[B,16,F,h,w]` | 每窗构造一次，前 `p` 个位置用历史 SR，其他位置用本窗归一化 LQ |
| `hidden_states=cat(x,mask,y)` | `[B,36,F,h,w]` | 按上述顺序沿通道维拼接。每次前向将 FP32 的 `x` 转为 BF16 |
| `timestep` | `[B,F]` | 历史帧为 0，待恢复帧填同一个当前步时间值 |
| `encoder_hidden_states` | `[B,769,5120]` | 257 个 CLIP token 在前、512 个 UMT5 token 在后，传入 `context_projected=True` |
| 输出 `v` | `[B,16,F,h,w]` | 当前步整窗速度，交给采样器以 FP32 更新 `x` |

LQ 扮演两个角色。初始状态 `x` 随采样步骤改变，`y` 中待恢复位置的 LQ 在三步内保持固定，提供空间结构和运动依据。续窗又在 `x`、`y`、`mask` 和逐帧时间上同时标记干净历史，因此新区域能在每一步看到同一份上一窗输出。[条件构造](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py#L217) · [每窗拼接](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L211) · [逐帧时间](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py#L346)

## 3. Patch、时间与位置

1. `patch_embedding` 用 `Conv3d(36,5120,kernel_size=(1,2,2),stride=(1,2,2))` 分块。每个 token 覆盖一张 latent 帧上的 2×2 个位置，相当于生成画布上的 16×16 步幅。展平后是 `[B,S,5120]`，按帧、行、列排序，`S=F×(H/16)×(W/16)`。例如生成画布为高 1440、宽 2560 时，latent 为 `[1,16,9,180,320]`，patch 网格为 `9×90×160`，每步处理 **129,600 个视频 token**。
2. 空间位置与扩散时间分别编码。3D RoPE 把每个 head 的 128 维分给时间、行、列（44、42、42），按 patch 坐标取 cos/sin，作用于自注意力 Q/K。当前调用使用窗口局部时间位置 0 到 8，包含历史前缀。
3. 各 latent 帧的扩散时间先做 256 维正弦嵌入，经时间 MLP 得到 `temb[B,F,5120]`；再经 SiLU 和线性映射产生 `[B,F,6,5120]`，供 40 个 block 使用。每个 block 加自己的 `scale_shift_table` 得到自注意力和 FFN 各自的 shift、scale、gate。调制时把视频 token 视作 `[B,F,S/F,5120]`，同一帧共享一个调制向量。末端输出头直接使用 `temb` 和自己的二元 shift/scale 表。

架构数值取自指定 teacher 的配置，`rope_max_seq_len=1024` 是单轴位置表长度，联合空间时间 token 数通过笛卡尔积展开。[teacher 配置](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/outputs_wan21/teachers/sr_ar_mix_r128_sta_s06_degE__step_2600__lora/transformer/config.json) · [RoPE 的三轴划分](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L369) · [forward_pre](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L784)

## 4. 一个 Transformer block 内发生什么

40 个 block 都保持 `[B,S,5120]`，每层 40 个 head，每头 128 维。按前向顺序可跟踪三次残差更新。

| 子层 | 操作 | 依赖的信息 |
| --- | --- | --- |
| 视频自注意力 `attn1` | FP32 LayerNorm → 逐帧 scale/shift → Q/K/V → 对 Q/K 沿 5120 维做 RMSNorm、拆为 40 头、施加 3D RoPE → 稀疏注意力 → 输出投影 → gate 加权残差 | 本窗视频 token 之间传播细节，当前层使用的稀疏布局见下节 |
| 图文交叉注意力 `attn2` | 对视频状态做带仿射参数的 LayerNorm 并生成 Q；分开求 `Attn(Q,K_text,V_text)` 和 `Attn(Q,K_image,V_image)`，两路各自 softmax，输出相加后共同经过线性投影并残差相加 | 文本 K/V 来自末尾 512 个 token，图像 K/V 由独立的 `add_k_proj/add_v_proj` 处理前 257 个。两路共享同一个视频 Q |
| 前馈网络 `ffn` | FP32 LayerNorm → 逐帧 scale/shift → 线性 5120→13824 → 近似 GELU → 线性 13824→5120 → gate 加权残差 | 对每个视频 token 独立变换通道 |

图文 token 只提供交叉注意力的 K/V。UMT5 的 `4096→5120` 上下文投影随固定 prompt 在引擎启动时计算一次。CLIP 的 `1280→5120` 图像投影在每个窗口计算一次。两者拼接得到的上下文由三步共享。每个 block 的交叉注意力另有自己的一套 K/V 投影权重；采用 token 分块时，仅在**该次 block 调用**内复用投影好的 K/V。[block 前向](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L505) · [交叉注意力拆分与求和](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L73) · [文本条件初始化](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py#L863)

### 40 层的稀疏自注意力

| 层（从 0 开始） | 查询能看到哪些 K/V |
| --- | --- |
| 0、5、10、15、20、25、30、35，共 8 层 | **稀疏全局注意力**。按 8 行一带重排，再分为 128-token 块。每个 head 的查询块以 Q/K 块均值的点积挑选约 10% 的全窗键块，强制包括自身。随后在所选块上计算 token 注意力 |
| 其余 32 层 | **STA 局部注意力 + 池化全局 K/V**。每帧按 8×16 token 分 tile，查询 tile 读取每一帧对应空间邻域内的 3×3 个 tile，边缘邻域向内移动。另附全部帧按 10×10 空间片段平均得到的 K/V，供任意查询访问 |

因此续窗中的新帧能直接看见历史帧。**因果性体现在窗口先后和 VAE 时间缓存**；DiT 在已读入的一个窗口内可以同时查看前后帧。以 90×160 的单帧网格为例，局部层还可读到 `9×ceil(90/10)×ceil(160/10)=1296` 个池化全局 K/V 位置。8 个稀疏全局层则按查询动态选择原始 token 块。两种机制分别提供低成本长程概览和高分辨率远程匹配。[实际训练配方](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/ckpts/dmd_v4_euler_step300/train_args.json) · [全局块选择](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sparse_attn.py#L441) · [STA 邻域与池化](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sparse_attn.py#L479)

### 分块和逐层卸载的作用范围

默认 `infer_chunk_tokens=28800`。自注意力先处理完整窗口；随后交叉注意力的查询和 FFN 可按帧切块。1440×2560 画布每帧 14,400 个 token，此阈值下 9 帧切成 2、2、2、2、1 帧五块，避免同时保留所有 token 的 13,824 维 FFN 中间结果。逐层卸载控制 40 个 block 的权重驻留和预取，每次前向仍遍历全部 40 层。请求进入 VAE 解码前会让卸载管理器释放可回收的层权重。[token 分块](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L574) · [权重卸载配置](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py#L788) · [解码前释放](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L298)

## 5. 输出头与三步 Euler

最后一层输出经逐帧调制的 LayerNorm 和 `Linear(5120,64)`。每 token 的 64 个数还原为 `1×2×2×16`，按原空间与时间顺序排列便得到速度 `v[B,16,F,h,w]`。以 `b` 表示 bridge 坐标，以 `s=0.6b` 表示噪声水平，速度的训练目标是 `(x_start − HQ)/0.6`。初值为 `x_start=0.4×LQ+0.6×ε`，高斯噪声在每窗开始时由 `seed+window_index` 采样。窗口内的三次 Euler 更新为 `x_next = x + 0.6×(b_next−b)×v`。[输出头](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py#L831) · [bridge 的定义](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py#L282)

| DiT 调用 | `b → b_next` | 待恢复帧 timestep | 历史帧 timestep | FP32 状态更新 |
| ---: | --- | ---: | ---: | --- |
| 1 | 1 → 0.5 | 600 | 0 | `x − 0.30×v₁` |
| 2 | 0.5 → 0.25 | 300 | 0 | `x − 0.15×v₂` |
| 3 | 0.25 → 0 | 150 | 0 | `x − 0.15×v₃` |

每一步先把历史前缀写回，再调用 student。第三步后再次写回，保留最后两个 latent 作为下一窗历史。输出流只解码所需的新 latent，避免重叠区域被重复写出。固定 CFG=1，每窗共执行 3 次条件前向，即 120 次 block 调用；`b=0` 是最后一次更新到达的端点。[固定配方校验](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/config.py#L89) · [去噪、历史交接与解码](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L247)
