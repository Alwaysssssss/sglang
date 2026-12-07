# MiniMax H3 推理算子索引

从模型页的“推理算子与张量”可以按调用顺序查每个算子的功能、输入、输出、参数及其在模型中的作用。视频链路包含三种尺度：VAE 用 16×16 像素的空间步长得到 latent，DiT 再把 2×2 个 24 维 latent 打为一个 96 维视觉行，进入注意力后每行的隐藏宽变为 5376。声音则以 800 个 32 kHz 采样为一跳，形成每声道每秒 40 个 32 维行。[推理总览](../README.md) · [结构详图](architecture/README.md)

## 按执行位置查模型

| 推理位置 | 算子表 | 可定位的问题 |
|---|---|---|
| 视频请求与条件 | [Base](h3-base.md#operators) · [FL2VA](fl2va.md#operators) · [Ref2VA](ref2va.md#operators) | 高斯噪声从何而来？首尾帧与有声参考各占哪些行？哪些行参与更新？ |
| 视频语义 | [H3-Encoder](h3-encoder.md#operators) | RGB patch 如何进入语言模型？GQA 的 64 个 Q 头和 8 个 KV 头如何配对？ |
| 视频去噪主干 | [Omni-Transformer](omni-transformer.md#operators) | 逐行 AdaLN 参数从哪里来？同一次前向如何分别读出画面和声音速度？ |
| 参考编码与输出解码 | [VisualVAE](visual-vae.md#operators) · [AudioVAE](audio-vae.md#operators) | 什么地方用因果卷积、后验采样或均值、转置卷积和像素重排？ |
| 图像生成与编辑 | [H3-Image 流水线](minimax-h3-image.md#operators) · [图像 DiT](image-dit.md#operators) · [图像 VAE](image-vae.md#operators) | 六步 PDD 怎样选头？二维解码的 RoPE、输出宽度和视频解码有何区别？ |
| 提示词扩写 | [Image-PE](minimax-h3-image-pe.md#operators) | GatedDeltaNet、全注意力、语言模型词表头与约束采样如何产生扩写结果？ |
| 开放的高分辨率精炼 | [Latent Upscaler](latent-upscaler.md#operators) · [FL2VA 精炼器](open-regenerate-2k.md#operators) · [Ref2VA-IC 精炼器](open-regenerate-2k-ic.md#operators) | 哪一步改变空间尺寸？草稿参与初始化还是每步注意力？ |

## 按算子查用途

| 算子或算子族 | 输入与输出怎样对应 | H3 中值得对照的位置 |
|---|---|---|
| Linear / GEMM | 对每行做 y=xWᵀ+b。[N,I] × [O,I]ᵀ → [N,O]。偏置存在时为 [O]。 | [DiT](omni-transformer.md#operators) 的 QKV 投影 5376→21504；[音频瓶颈](audio-vae.md#operators) 的旁路投影 2048→32。 |
| RMSNorm / LayerNorm / GroupNorm | 保持形状。RMSNorm 按均方根缩放；LayerNorm 按指定特征轴减均值、除标准差；GroupNorm 在每个样本的通道组内归一化。仿射开关、轴和 eps 随层而异。 | [DiT](omni-transformer.md#operators) 分别沿 5376 维残差和 128 维头归一化；[视觉 VAE](visual-vae.md#operators) 编码时逐帧做 GroupNorm，解码末端沿 token 特征做 LayerNorm。 |
| RoPE / SDPA / GQA | 位置驱动 Q/K 的成对旋转。SDPA 按可见位置算 softmax(QKᵀ/√d)V。GQA 让多组 Q 共用较少的 KV 头。 | [视频 DiT](omni-transformer.md#operators) 是联合非因果注意力；[语言编码器](h3-encoder.md#operators) 用因果 GQA；[音频 VAE](audio-vae.md#operators) 沿声音时间做因果注意力。 |
| SiLU / SwiGLU / GeGLU | SiLU(x)=x·sigmoid(x)。门控 FFN 将输入投影为两支，分别用 SiLU 或 GELU 激活一支，与另一支逐元素相乘后回投。 | [DiT](omni-transformer.md#operators) 用 SwiGLU 的 14336 维中间表示；[DAC 瓶颈](audio-vae.md#operators) 的 GeGLU 中间宽 64。 |
| Conv1d / Conv2d / Conv3d | 核在时间、图像或时空网格上做局部加权求和。普通卷积权重布局为 [Cout,Cin/groups,核尺寸…]；输出网格还取决于 stride、padding 和 dilation。 | [DAC](audio-vae.md#operators) 用步幅缩短声音时间轴；[视频 VAE](visual-vae.md#operators) 做六级三维编码；[图像 VAE](image-vae.md#operators) 用二维 k1 后投影；[放大器](latent-upscaler.md#operators) 用 groups=512 的深度时间卷积。 |
| ConvTranspose1d / interpolate / unpack | 转置卷积以学习核生成更密的时间序列；插值使用几何权重重采样；unpack 按既定下标重排已有值。 | [BigVGAN](audio-vae.md#operators) 的七级转置卷积总倍率 800；[放大器](latent-upscaler.md#operators) 用三线性插值；[图像解码器](image-vae.md#operators) 将每位置 768 个值展开成 16×16 RGB。 |
| randn / sample / mean_proj | randn 产生标准高斯噪声；视觉后验用 μ+std×ε 采样；音频条件编码取均值投影。 | [FL2VA 关键帧](fl2va.md#operators) 的局部后验采样、[图像编辑](minimax-h3-image.md#operators) 的共享随机流与[音频参考](audio-vae.md#operators) 的均值路径。 |
| reshape / permute / slice / gather / scatter | 重排只改变轴与行的对应；索引读取或写回选定位置。参数是形状、轴或索引，无可学习权重。 | [Base](h3-base.md#operators) 的 patchify/unpatchify 互逆；[Ref2VA](ref2va.md#operators) 的参考和目标索引控制谁能被改写。 |
| mul / add / lerp / Euler | 广播尺度或门控后逐元素乘加，通常保持目标形状；运算的系数来自调制向量、噪声表或适配器。 | [DiT 门控残差](omni-transformer.md#operators)、[关键帧锚点混合](fl2va.md#operators)、[PDD 目标更新](image-dit.md#operators) 各自使用不同的系数。 |

## 核对单个算子的参数

以图 06 的 QKV 为例，输入 [S,5376] 与 W[21504,5376] 相乘，输出 [S,21504]。沿末轴等分得到三份 [S,7168]，各自 reshape 成 [S,56,128]。**这层只有一个融合权重矩阵，无偏置，参数量为 21504×5376=115605504**。S 随请求变化，只改变激活量。56×128 是投影后的头布局。用同样的方法看视觉 patchify，四个 24 维格点重排为 96 维，新增学习参数为零，却改变了后续投影的输入宽度。[主块算子与来源](omni-transformer.md#operators) · [张量布局图](architecture/04-packing.svg)

权重、超参数和请求值要分别读取。W 和归一化增益由检查点载入；核大小、stride 和头数由网络配置确定；seed、目标尺寸和有效行数属于请求或其派生值。表中形状为逻辑全量，未将设备数乘进头数。注意力公式里的分数矩阵描述数学结果，基于 FlashAttention 的实现可以分块求 softmax 与加权和。[主干实现](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py)

## 与运行时 kernel 对照

| 运行位置 | 源码中的入口 | 如何对照上述算子表 |
|---|---|---|
| DiT 的 Q/K 归一化和旋转 | fused_inplace_qknorm_rope | 满足设备、精度和形状条件时可在一个 kernel 中完成两项操作。比较数值时对齐旋转后的 Q/K。 |
| DiT 的 SwiGLU | _silu_mul | 输入是一份末轴宽 28672 的 gate/up 联合张量，输出宽 14336；设备、量化和内存布局会影响所选执行路径。 |
| VAE 解码块 | h3_vae_scale_add_rmsnorm | 可选融合路径将逐通道缩放、残差相加、下一次归一化放在一起。逐块对照时区分归一化输出与残差输出。 |
| 采用张量或序列并行的 DiT | tensor_model_parallel_all_gather、_usp_input_all_to_all_packed_qkv、_usp_output_all_to_all | all-gather 拼合分片，all-to-all 交换序列和头的分布。它们的输入是各 rank 局部张量，通信范围由并行组决定，无学习参数。 |

这些入口按固定版本源码记录。实际 kernel 名称、调用次数、耗时取决于启动参数和硬件，本次未进行设备 profiling。[DiT 实现](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py) · [VAE 解码块](https://github.com/sgl-project/sglang/blob/9a72af9b3fdf6a512726825a1f745308b5f6dbc7/python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae/base_module.py)

## 托管型号的披露范围

每个服务页记录公开的输入、输出、可调参数以及已披露的计算过程。线上模型的逐层权重及实际 kernel 需要提供方披露。

- 视频扩写、生成与再生成：[Context-IR](context-ir.md#operators)、[Highspeed](h3-highspeed.md#operators)、[Lite](h3-lite.md#operators)、[Regenerate-2K](regenerate-2k.md#operators)。
- 合作方视频模型：[Max](h3-max.md#operators)、[Max-Turbo](h3-max-turbo.md#operators)、[MG](h3-mg.md#operators)、[NC](h3-nc.md#operators)。
- 图像扩写与生成：[Image-Context-IR](image-context-ir.md#operators)、[Image-Highspeed](minimax-h3-image-highspeed.md#operators)。
