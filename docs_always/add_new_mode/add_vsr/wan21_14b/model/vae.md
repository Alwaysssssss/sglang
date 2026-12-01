# Wan2.1 VAE · 低清编码与连续视频解码

一个 worker 加载一份 BF16 `AutoencoderKLWan`。每个请求围绕这份权重创建两个独立的 `StreamingVAE` 实例。输入流 `lq_stream` 把经过空间放大的低清视频编码成标准化 latent；输出流 `out_stream` 将 DiT 生成的新增 latent 还原成 RGB。两条流各自保留因果卷积的历史特征，跨窗口连续推进。不同请求从头建立流状态。[VAE 加载](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py#L765) · [创建两个流](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L155) · [流管理](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py#L69)

![Wan2.1 VAE 编码器与解码器](vae.svg)

## VAE 逐级通道、采样与残差块

![VAE 逐级通道、采样与残差块](vae_layers.svg)

## 像素、latent 和时间下标

记原视频实际处理的帧数为 `T`，有效输出高宽为 `H_out,W_out`，模型生成高宽为 `H_g,W_g`，latent 高宽为 `h=H_g/8,w=W_g/8`。以下形状均按 `[批,通道,时间,高,宽]` 排列，当前批大小为 1。

| 阶段 | 张量形状 | 数值含义 |
| --- | --- | --- |
| Read | `[1,3,G,H_g,W_g]` FP32 | FFmpeg RGB8 先除以 127.5 再减 1。双三次插值到有效输出分辨率，缩小时开启抗混叠；向右、向下补到生成分辨率，默认复制边界，最终 clamp 到 `[-1,1]`。 |
| Encode | 每个新组 `[1,16,1,h,w]` BF16 | 视频起点 `G=1`，之后 `G=4`。VAE 以逐通道的配置均值和标准差归一化输出，供条件构造与 bridge 起点共同使用。 |
| Condition | `[1,16,9,h,w]` BF16 | 当前 9 个 LQ latent 组成窗口。后续窗复用上窗末尾 2 个 **LQ** latent 以组成 LQ 张量；另用上窗末尾 2 个 **生成的 HQ** latent 替换条件张量 `y` 的同一部分。 |
| Decode | `[1,16,N,h,w]` → `[1,3,F,H_g,W_g]` FP32 | `N` 是本窗真实新增的 latent 数。第一批生成 `F=1+4(N−1)` 帧，之后每批生成 `F=4N` 帧。解码结果裁剪到 `[-1,1]`。 |
| Write | `[F_write,H_out,W_out,3]` uint8 | 仅保留真实时间范围，裁去空间补边，可选按对应 LQ 帧做校色，映回 uint8 后交给视频编码器。 |

举例，496×864 输入在默认 2K 桶下插值到 1440×2508，再把右侧补到 2560，得到 180×320 的 latent 网格。首组单帧占一个时间位置，后续每组四帧占一个位置。组 0 处理帧 0，组 1 处理帧 1–4，组 7 处理帧 25–28。因此 121 帧有 `1+ceil((121−1)/4)=31` 个真实 latent。末窗仍构造 9 个位置，超出真实时间范围的读帧索引按镜像反射；解码器只收真实新增部分。单帧片也使用固定 9 个 DiT 位置，最终解码一个真实 latent 并写一帧。[生成尺寸与反射](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py#L663) · [帧组映射](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/sr_cond.py#L446) · [逐组编码与写出](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L173)

## Encoder 如何把图像压到 16 通道

基础模型的 `vae/diffusion_pytorch_model.safetensors` 头部包含 126,892,531 个 FP32 权重元素。运行时构造本仓库的 Wan2.1 实现，`base_dim=96`、`dim_mult=[1,2,4,4]`、`num_res_blocks=2`、`z_dim=16`，不对输入像素做 patchify。空间总压缩倍数为 8，时间在流启动后压缩 4 倍。[模型配置](</afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers/vae/config.json>) · [模型构造器](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/autoencoder_kl_wan.py#L971)

| Encoder 子层 | 通道与分辨率变化 |
| --- | --- |
| 输入卷积 | 3×3×3 因果卷积将 RGB 的 3 通道升到 96。时间方向向左取历史，空间方向对称补边。 |
| 四级 down block | 每级有两个残差块，各级输出宽度依次为 96、192、384、384。前三级依次执行 `downsample2d`、`downsample3d`、`downsample3d`。空间每次减半；后两级各将连续时间流再减半。 |
| Mid block | 在空间已缩至 `h×w` 的网格上，依次执行残差块、单头空间自注意力、残差块。注意力把时间并入 batch，每个时间片独立比较其空间位置。 |
| 编码输出 | RMSNorm、SiLU、因果 3×3×3 卷积生成 32 通道高斯后验参数，`quant_conv` 以 1×1×1 卷积保留 32 通道。按通道分成 16 通道均值与 16 通道 log-variance，`DiagonalGaussianDistribution.mode()` 取均值。 |
| 标准化 | `z_lq = (mode − latents_mean) / latents_std`。两组 16 项统计量广播为 `[1,16,1,1,1]`。采样所需随机噪声由 bridge 另外生成。 |

一个残差块的主支路是两次 RMSNorm → SiLU → 因果卷积。通道发生变化时，捷径用 1×1×1 卷积对齐维度，然后相加。分组调用 Encoder 时，各层按相同的层序号读写自己的历史特征；例如 3×3×3 卷积可取此前两个时间片，在一个新组的左侧补齐上下文。这样，窗口切换不会将已有组再次编码，也不会把窗口起点当作整片的第一帧。[残差与重采样](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/autoencoder_kl_wan.py#L224) · [Encoder 构造与调用](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/autoencoder_kl_wan.py#L509) · [流式编码](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py#L218)

## Decoder 如何接续上一个窗口

Decode 首先使用窗口的 `new_latents` 半开区间，在 9 个采样结果中只切出可提交的新增 latent；已提交的前缀和为补满窗口计算的镜像部分都在切片外。解码前将这段 FP32 采样结果转为 VAE 的 BF16，逐通道逆变换 `z_raw = z_sr × latents_std + latents_mean`，经过 16→16 的 1×1×1 `post_quant_conv`。在完整画布上完成这一步后，逐个 latent 时间片调用 decoder。[解码切片](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L298) · [反标准化与流式解码](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py#L266)

decoder 的输入因果卷积把 16 通道升到 384，随后经过同样结构的 mid block。四级 up block 的残差块输出宽度为 384、384、192、96，每级有三个残差块。前两级为 `upsample3d`，同时展开时间和空间；第三级为 `upsample2d`，只展开空间。空间上采用 nearest-exact 插值和二维卷积，3D 模式额外使用因果时间卷积和通道重排。输出头用 RMSNorm、SiLU 和因果卷积映为 3 通道 RGB。只有整条流的第一个 latent 按首帧规则处理。第二窗即使从局部序列的首项开始调用，也继续读取首窗留下的 decoder 状态。[Decoder](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/autoencoder_kl_wan.py#L787) · [上采样缓存与首帧](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/autoencoder_kl_wan.py#L269)

121 帧示例的 decoder 每窗依次收到 9、7、7、7、1 个新增 latent，输出 33、28、28、28、4 帧，合计 121 帧。若帧数无法写成 `4n+1`，末组可能还原出几个补齐帧；Write 按真实结束帧截断。模型采样用的 HQ 历史通常只保留两个 latent，用来约束下一窗的 DiT；VAE 的卷积历史保存在每层缓存，用来还原下一个时间片。两份状态随各自的计算更新。[采样历史、解码与裁切](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L286)

## R0 与 R1 的空间计算

| 项目 | R0 · `vae_stream_tiling="none"` | R1 · `vae_stream_tiling="decode"` |
| --- | --- | --- |
| LQ 编码 | 全画布，一条连续编码流 | 同 R0 |
| HQ 解码 | 全画布，一条连续解码缓存 | 生成边长超过 tile 尺寸时按空间区域分块，每个 tile 各保留跨窗的卷积缓存。边长均不超过阈值时走整图分支。 |
| 解码画布 | 直接拼接各 latent 产生的像素帧 | 重叠区的行、列分别生成线性渐变权重，两者相乘后累加到 FP32 画布并除以权重和，最后 clamp。 |
| 显存差异 | 一次计算完整空间特征和 bottleneck 空间注意力 | decoder 的单次空间特征较小。各 tile 只看到自身覆盖区域，重叠融合后，像素可能与 R0 有差异。 |

默认解码 tile 边长 960 像素，名义 overlap 为 128。对应 latent 边长 120、最大步幅 104。实现把所需最少数量的起点均匀铺在两个边缘之间，因此相邻 tile 的实际重叠可大于 128。1440×2560 的例子在 180×320 latent 网格上取行起点 0、60，列起点 0、100、200，共 6 个 tile。一组权重服务所有 tile；隔窗后每个 tile 接回自己的状态。[网格和权重](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py#L38) · [分块解码与融合](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py#L280)

`vae_cache_offload` 控制卷积特征缓存所在设备。`cpu` 会在闲置阶段把整图缓存停放到主存、需要时搬回；分块解码可按 tile 搬运。默认 `auto` 依据设备**总容量**选择，CUDA 显存低于 64 GiB 用 CPU，否则保留在设备。`StreamingVAE` 优先使用可复用的 pinned host buffer，申请失败时回退到普通主存。每个请求的缓存都与该视频的时序和空间网格绑定。[自动判定](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/model.py#L803) · [缓存移动](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/stream_vae.py#L122) · [请求清理](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/session.py#L449)
