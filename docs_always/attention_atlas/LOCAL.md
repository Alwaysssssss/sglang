# 本地注意力源码清单

[总览](README.md) · [机制图与代码](SOURCES.md) · [后端画板](pages/40-backends.excalidraw)

清点基于 2026-12-15 工作区中的 SGLang `8335816313` 与 LightX2V 所在仓库 `f3b2bdf9fa`，包括当前本地文件。提交号用于定位基线，未提交的换脸实现以工作区为准。

| 目录或符号 | 清点规则 | 数量 |
| --- | --- | ---: |
| `platforms/interface.py` | AttentionBackendEnum 的全部成员，含 NO_ATTENTION | 30 |
| `runtime/models/` | Python 顶层类名含 attention 或 attn，忽略大小写 | 124 |
| `runtime/layers/attention/backends/` | Python 顶层类名以 Impl 结尾，忽略大小写 | 32 |
| `lightx2v/common/ops/attn/` | Python 顶层类名含 Weight，忽略大小写 | 30 |

前三项相对 SGLang 的 `python/sglang/multimodal_gen/`，枚举文件位于 `runtime/platforms/`。递归读取各目录下的 Python 源文件。仅名称匹配的统计会包含容器、基类、配置和辅助结构，也不会命中只有函数或名称未含关键词的实现。同一功能可以对应多个设备后端。枚举的实际映射与运行设备、调用层、安装依赖有关。

补充的分发和并行入口包括 [`LocalAttention`](../../python/sglang/multimodal_gen/runtime/layers/attention/layer.py#L731) · SGLang `layer.py#L731`、[`UlyssesAttention`](../../python/sglang/multimodal_gen/runtime/layers/attention/layer.py#L424) · SGLang `layer.py#L424`、[`UlyssesAttention_VSA`](../../python/sglang/multimodal_gen/runtime/layers/attention/layer.py#L651) · SGLang `layer.py#L651`、[`USPAttention`](../../python/sglang/multimodal_gen/runtime/layers/attention/layer.py#L875) · SGLang `layer.py#L875`。

## [40 SGLang  ·  30 个注意力后端枚举项](pages/40-backends.excalidraw)

按 AttentionBackendEnum 的声明顺序排列。右侧给出代表实现或用途，实际设备路由还要看平台和配置。

| 枚举声明 | 代表实现 | 用途 |
| --- | --- | --- |
| [`FA2`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L29) | [`FlashAttention2Impl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/flash_attn_2.py#L38) | FA2 稠密接口 |
| [`FLASHINFER_FA2`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L30) | [`FlashInferFA2Impl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/flashinfer_fa2.py#L33) | FlashInfer 封装 |
| [`FA`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L31) | [`FlashAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/flash_attn.py#L367) | FA 通用入口 |
| [`SLIDING_TILE_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L32) | [`SlidingTileAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sliding_tile_attn.py#L93) | 滑动瓦片 |
| [`TORCH_SDPA`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L33) | [`SDPAImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sdpa.py#L141) | PyTorch 接口 |
| [`TORCH_CUDNN_SDPA`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L34) | [`CudnnSDPAImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sdpa.py#L414) | cuDNN 路径 |
| [`DYNAMIC_CUDNN_SDPA`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L35) | [`DynamicCudnnSDPAImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sdpa.py#L447) | 动态 cuDNN |
| [`SAGE_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L36) | [`SageAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sage_attn.py#L54) | Sage 量化 |
| [`SAGE_ATTN_3`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L37) | [`SageAttention3Impl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sage_attn3.py#L34) | Sage 第三版 |
| [`SPARGE_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L38) | [`SpargeAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sparge_attn.py#L69) | 量化与筛块 |
| [`VIDEO_SPARSE_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L39) | [`VideoSparseAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/video_sparse_attn.py#L224) | 视频选块 |
| [`VIDEO_SPARSE_ATTN_H3`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L40) | [`VideoSparseAttentionH3Impl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/video_sparse_attn_h3.py#L580) | H3 分段选块 |
| [`HYBRID_WINDOW_ATTN_H3`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L41) | [`HybridWindowAttentionH3Impl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/hybrid_window_attn_h3.py#L299) | H3 帧窗 |
| [`SPARSE_VIDEO_GEN_2_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L42) | [`SparseVideoGen2AttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sparse_video_gen_2_attn.py#L160) | 语义重排 |
| [`VMOBA_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L43) | [`VMOBAAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/vmoba.py#L140) | 混合块路由 |
| [`AITER`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L44) | [`AITerImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/aiter.py#L461) | AMD 路径 |
| [`AITER_SAGE`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L45) | [`AITERSageImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/aiter_sage.py#L31) | AMD Sage |
| [`AITER_QUANT`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L46) | [`AITERQuantImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/aiter_quant.py#L198) | AMD 量化 |
| [`SLA_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L47) | [`SparseLinearAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sparse_linear_attn.py#L113) | 稀疏与线性 |
| [`SAGE_SLA_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L48) | [`SageSparseLinearAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sparse_linear_attn.py#L318) | Sage 版 SLA |
| [`LASER_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L49) | [`LaserAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/laser_attn.py#L64) | NPU Laser |
| [`ASCEND_SPARSE_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L50) | [`AscendSparseAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/ascend_sparse_attn.py#L260) | 昇腾稀疏 |
| [`BLOCK_SPARSE_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L51) | [`BlockSparseAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/block_sparse_attn.py#L128) | 块估计 |
| [`RAIN_FUSION_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L52) | [`RainFusionAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/rain_fusion_attn.py#L88) | 池化筛选 |
| [`SOL_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L53) | [`SolAttnImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sol_attn.py#L99) | 阈值与保留段 |
| [`SUBBLOCK_SPARSE_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L54) | [`SubBlockSparseAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/subblock_sparse_attn.py#L497) | 子块估计 |
| [`CUBE_SPARSE_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L55) | [`CubeSparseAttentionImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/cube_sparse_attn/backend.py#L269) | 立方块路由 |
| [`FP8_FA_SM120`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L56) | [`FP8FlashAttentionSM120Impl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/fp8_fa_sm120_attn.py#L102) | 每头 FP8 |
| [`NO_ATTENTION`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L57) | — | 空值占位 |
| [`AMX_ATTN`](../../python/sglang/multimodal_gen/runtime/platforms/interface.py#L58) | [`AMXATTNImpl`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/amx_attn.py#L40) | CPU AMX |

## [41 模型类名索引    /    1  共 4 页](pages/41-models-1.excalidraw)

runtime/models 下类名含 attention 或 attn 的顶层类，忽略大小写。橙色为元数据、上下文或辅助结构。

| 类名 | 文件与首行 |
| --- | --- |
| `AnimaConditionerAttention` | [`adapter/anima.py#L18`](../../python/sglang/multimodal_gen/runtime/models/adapter/anima.py#L18) |
| `LTX2Attention` | [`adapter/ltx_2_connector.py#L88`](../../python/sglang/multimodal_gen/runtime/models/adapter/ltx_2_connector.py#L88) |
| `LTX2DurationAttentionPooler` | [`adapter/ltx_2_duration_head.py#L20`](../../python/sglang/multimodal_gen/runtime/models/adapter/ltx_2_duration_head.py#L20) |
| `PerFrameAttentionPooling` | [`bridges/mova_dual_tower.py#L104`](../../python/sglang/multimodal_gen/runtime/models/bridges/mova_dual_tower.py#L104) |
| `ConditionalCrossAttention` | [`bridges/mova_dual_tower.py#L209`](../../python/sglang/multimodal_gen/runtime/models/bridges/mova_dual_tower.py#L209) |
| `ConditionalCrossAttentionBlock` | [`bridges/mova_dual_tower.py#L345`](../../python/sglang/multimodal_gen/runtime/models/bridges/mova_dual_tower.py#L345) |
| `LTX2VideoVaeNeighborhoodAttention` | [`decoders/ltx_2_5_diffusion_decoder.py#L350`](../../python/sglang/multimodal_gen/runtime/models/decoders/ltx_2_5_diffusion_decoder.py#L350) |
| `AnimaAttention` | [`dits/anima.py#L232`](../../python/sglang/multimodal_gen/runtime/models/dits/anima.py#L232) |
| `CausalWanSelfAttention` | [`dits/causal_wanvideo.py#L79`](../../python/sglang/multimodal_gen/runtime/models/dits/causal_wanvideo.py#L79) |
| `Cosmos3MultiviewCrossAttention` | [`dits/cosmos3_multiview.py#L173`](../../python/sglang/multimodal_gen/runtime/models/dits/cosmos3_multiview.py#L173) |
| `PaddedAttentionGeometry` | [`dits/cosmos3_simulation/multiview_attention.py#L220`](../../python/sglang/multimodal_gen/runtime/models/dits/cosmos3_simulation/multiview_attention.py#L220) |
| `MultiviewAttentionContext` | [`dits/cosmos3_simulation/multiview_layout.py#L243`](../../python/sglang/multimodal_gen/runtime/models/dits/cosmos3_simulation/multiview_layout.py#L243) |
| `Cosmos3CausalAttention` | [`dits/cosmos3video.py#L666`](../../python/sglang/multimodal_gen/runtime/models/dits/cosmos3video.py#L666) |
| `Cosmos3CrossAttention` | [`dits/cosmos3video.py#L788`](../../python/sglang/multimodal_gen/runtime/models/dits/cosmos3video.py#L788) |
| `CosmosDreamsCrossAttention` | [`dits/cosmos_dreams.py#L348`](../../python/sglang/multimodal_gen/runtime/models/dits/cosmos_dreams.py#L348) |
| `ErnieImageSelfAttention` | [`dits/ernie_image.py#L193`](../../python/sglang/multimodal_gen/runtime/models/dits/ernie_image.py#L193) |
| `FluxAttention` | [`dits/flux.py#L489`](../../python/sglang/multimodal_gen/runtime/models/dits/flux.py#L489) |
| `Flux3ImageAttention` | [`dits/flux3_image.py#L299`](../../python/sglang/multimodal_gen/runtime/models/dits/flux3_image.py#L299) |
| `Flux2Attention` | [`dits/flux_2.py#L654`](../../python/sglang/multimodal_gen/runtime/models/dits/flux_2.py#L654) |
| `Flux2ParallelSelfAttention` | [`dits/flux_2.py#L991`](../../python/sglang/multimodal_gen/runtime/models/dits/flux_2.py#L991) |
| `GlmImageAttention` | [`dits/glm_image.py#L473`](../../python/sglang/multimodal_gen/runtime/models/dits/glm_image.py#L473) |
| `HeliosSelfAttention` | [`dits/helios.py#L243`](../../python/sglang/multimodal_gen/runtime/models/dits/helios.py#L243) |
| `HeliosCrossAttention` | [`dits/helios.py#L359`](../../python/sglang/multimodal_gen/runtime/models/dits/helios.py#L359) |
| `HiDreamO1Attention` | [`dits/hidream_o1_image.py#L183`](../../python/sglang/multimodal_gen/runtime/models/dits/hidream_o1_image.py#L183) |
| `_FluxSelfAttention` | [`dits/hunyuan3d.py#L129`](../../python/sglang/multimodal_gen/runtime/models/dits/hunyuan3d.py#L129) |
| `HunYuanAttention` | [`dits/hunyuan_image3.py#L543`](../../python/sglang/multimodal_gen/runtime/models/dits/hunyuan_image3.py#L543) |
| `HunYuanImageAttentionMeta` | [`dits/hunyuan_image3_utils.py#L36`](../../python/sglang/multimodal_gen/runtime/models/dits/hunyuan_image3_utils.py#L36) |
| `Ideogram4Attention` | [`dits/ideogram.py#L266`](../../python/sglang/multimodal_gen/runtime/models/dits/ideogram.py#L266) |
| `Kandinsky6Attention` | [`dits/kandinsky6.py#L322`](../../python/sglang/multimodal_gen/runtime/models/dits/kandinsky6.py#L322) |
| `Attention` | [`dits/krea2.py#L243`](../../python/sglang/multimodal_gen/runtime/models/dits/krea2.py#L243) |
| `LingBotVideoAttention` | [`dits/lingbot_video_moe.py#L224`](../../python/sglang/multimodal_gen/runtime/models/dits/lingbot_video_moe.py#L224) |

## [42 模型类名索引    /    2  共 4 页](pages/42-models-2.excalidraw)

runtime/models 下类名含 attention 或 attn 的顶层类，忽略大小写。橙色为元数据、上下文或辅助结构。

| 类名 | 文件与首行 |
| --- | --- |
| `LingBotWorldCausalSelfAttention` | [`dits/lingbot_world.py#L281`](../../python/sglang/multimodal_gen/runtime/models/dits/lingbot_world.py#L281) |
| `LLaDAImageAttention` | [`dits/llada_image.py#L183`](../../python/sglang/multimodal_gen/runtime/models/dits/llada_image.py#L183) |
| `LLaDAImageQueryAttention` | [`dits/llada_image.py#L1016`](../../python/sglang/multimodal_gen/runtime/models/dits/llada_image.py#L1016) |
| `LLaDAImageTextProjectionAttention` | [`dits/llada_image.py#L1122`](../../python/sglang/multimodal_gen/runtime/models/dits/llada_image.py#L1122) |
| `LLaDAImageSigVQAttention` | [`dits/llada_image.py#L1213`](../../python/sglang/multimodal_gen/runtime/models/dits/llada_image.py#L1213) |
| `_LongCatJointAttention` | [`dits/longcat_image.py#L357`](../../python/sglang/multimodal_gen/runtime/models/dits/longcat_image.py#L357) |
| `_LongCatSingleAttention` | [`dits/longcat_image.py#L518`](../../python/sglang/multimodal_gen/runtime/models/dits/longcat_image.py#L518) |
| `LTX2Attention` | [`dits/ltx_2.py#L742`](../../python/sglang/multimodal_gen/runtime/models/dits/ltx_2.py#L742) |
| `Magi2PreviewAttention` | [`dits/magi2_preview.py#L300`](../../python/sglang/multimodal_gen/runtime/models/dits/magi2_preview.py#L300) |
| `Magi2SinkAttention` | [`dits/magi2_preview.py#L536`](../../python/sglang/multimodal_gen/runtime/models/dits/magi2_preview.py#L536) |
| `Magi2RefinerAttention` | [`dits/magi2_refiner.py#L144`](../../python/sglang/multimodal_gen/runtime/models/dits/magi2_refiner.py#L144) |
| `Magi2BlockGridAttention` | [`dits/magi2_refiner.py#L558`](../../python/sglang/multimodal_gen/runtime/models/dits/magi2_refiner.py#L558) |
| `MiniMaxH3Attention` | [`dits/minimax_h3.py#L1432`](../../python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py#L1432) |
| `_SolAttention` | [`dits/minimax_h3_dwd.py#L168`](../../python/sglang/multimodal_gen/runtime/models/dits/minimax_h3_dwd.py#L168) |
| `MiniMaxH3VDNHybridAttention` | [`dits/minimax_h3_vdn_attention.py#L69`](../../python/sglang/multimodal_gen/runtime/models/dits/minimax_h3_vdn_attention.py#L69) |
| `_MOVAAttention` | [`dits/mova_video_dit.py#L84`](../../python/sglang/multimodal_gen/runtime/models/dits/mova_video_dit.py#L84) |
| `SelfAttention` | [`dits/mova_video_dit.py#L123`](../../python/sglang/multimodal_gen/runtime/models/dits/mova_video_dit.py#L123) |
| `CrossAttention` | [`dits/mova_video_dit.py#L208`](../../python/sglang/multimodal_gen/runtime/models/dits/mova_video_dit.py#L208) |
| `NomasCameraAttention` | [`dits/nomas.py#L220`](../../python/sglang/multimodal_gen/runtime/models/dits/nomas.py#L220) |
| `GatedAttention` | [`dits/praxis_layers.py#L157`](../../python/sglang/multimodal_gen/runtime/models/dits/praxis_layers.py#L157) |
| `QwenImageCrossAttention` | [`dits/qwen_image.py#L746`](../../python/sglang/multimodal_gen/runtime/models/dits/qwen_image.py#L746) |
| `QwenImage21Attention` | [`dits/qwen_image21.py#L491`](../../python/sglang/multimodal_gen/runtime/models/dits/qwen_image21.py#L491) |
| `SanaLinearAttention` | [`dits/sana.py#L328`](../../python/sglang/multimodal_gen/runtime/models/dits/sana.py#L328) |
| `SanaCrossAttention` | [`dits/sana.py#L372`](../../python/sglang/multimodal_gen/runtime/models/dits/sana.py#L372) |
| `SanaVideoLinearAttention` | [`dits/sana_video.py#L332`](../../python/sglang/multimodal_gen/runtime/models/dits/sana_video.py#L332) |
| `SanaVideoCrossAttention` | [`dits/sana_video.py#L398`](../../python/sglang/multimodal_gen/runtime/models/dits/sana_video.py#L398) |
| `GatedLinearAttention` | [`dits/sana_video2.py#L67`](../../python/sglang/multimodal_gen/runtime/models/dits/sana_video2.py#L67) |
| `GatedSoftmaxAttention` | [`dits/sana_video2.py#L119`](../../python/sglang/multimodal_gen/runtime/models/dits/sana_video2.py#L119) |
| `CrossAttention` | [`dits/sana_video2.py#L164`](../../python/sglang/multimodal_gen/runtime/models/dits/sana_video2.py#L164) |
| `BlockAttentionResidual` | [`dits/sana_video2.py#L259`](../../python/sglang/multimodal_gen/runtime/models/dits/sana_video2.py#L259) |
| `MultiHeadCrossAttention` | [`dits/sana_wm_components.py#L3304`](../../python/sglang/multimodal_gen/runtime/models/dits/sana_wm_components.py#L3304) |

## [43 模型类名索引    /    3  共 4 页](pages/43-models-3.excalidraw)

runtime/models 下类名含 attention 或 attn 的顶层类，忽略大小写。橙色为元数据、上下文或辅助结构。

| 类名 | 文件与首行 |
| --- | --- |
| `StableDiffusionAttention` | [`dits/stable_diffusion.py#L142`](../../python/sglang/multimodal_gen/runtime/models/dits/stable_diffusion.py#L142) |
| `CrossAttnDownBlock2D` | [`dits/stable_diffusion.py#L436`](../../python/sglang/multimodal_gen/runtime/models/dits/stable_diffusion.py#L436) |
| `UNetMidBlock2DCrossAttn` | [`dits/stable_diffusion.py#L507`](../../python/sglang/multimodal_gen/runtime/models/dits/stable_diffusion.py#L507) |
| `CrossAttnUpBlock2D` | [`dits/stable_diffusion.py#L613`](../../python/sglang/multimodal_gen/runtime/models/dits/stable_diffusion.py#L613) |
| `DenseAttention` | [`dits/vidu_s3/mini.py#L211`](../../python/sglang/multimodal_gen/runtime/models/dits/vidu_s3/mini.py#L211) |
| `EditingAttentionWorkspace` | [`dits/vidu_s3/pro.py#L102`](../../python/sglang/multimodal_gen/runtime/models/dits/vidu_s3/pro.py#L102) |
| `MoEAttention` | [`dits/vidu_s3/pro.py#L317`](../../python/sglang/multimodal_gen/runtime/models/dits/vidu_s3/pro.py#L317) |
| `RefinerAttention` | [`dits/vidu_s3/refiner.py#L145`](../../python/sglang/multimodal_gen/runtime/models/dits/vidu_s3/refiner.py#L145) |
| `WanSelfAttention` | [`dits/wan_s2v.py#L159`](../../python/sglang/multimodal_gen/runtime/models/dits/wan_s2v.py#L159) |
| `WanCrossAttention` | [`dits/wan_s2v.py#L257`](../../python/sglang/multimodal_gen/runtime/models/dits/wan_s2v.py#L257) |
| `WanAttentionBlock` | [`dits/wan_s2v.py#L302`](../../python/sglang/multimodal_gen/runtime/models/dits/wan_s2v.py#L302) |
| `AudioCrossAttention` | [`dits/wan_s2v.py#L515`](../../python/sglang/multimodal_gen/runtime/models/dits/wan_s2v.py#L515) |
| `WanS2VSelfAttention` | [`dits/wan_s2v.py#L726`](../../python/sglang/multimodal_gen/runtime/models/dits/wan_s2v.py#L726) |
| `WanS2VAttentionBlock` | [`dits/wan_s2v.py#L730`](../../python/sglang/multimodal_gen/runtime/models/dits/wan_s2v.py#L730) |
| `WanSelfAttention` | [`dits/wanvideo.py#L206`](../../python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L206) |
| `WanT2VCrossAttention` | [`dits/wanvideo.py#L286`](../../python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L286) |
| `WanI2VCrossAttention` | [`dits/wanvideo.py#L330`](../../python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py#L330) |
| `ZImageAttention` | [`dits/zimage.py#L301`](../../python/sglang/multimodal_gen/runtime/models/dits/zimage.py#L301) |
| `Gemma2Attention` | [`encoders/gemma2.py#L102`](../../python/sglang/multimodal_gen/runtime/models/encoders/gemma2.py#L102) |
| `Gemma3Attention` | [`encoders/gemma_3.py#L134`](../../python/sglang/multimodal_gen/runtime/models/encoders/gemma_3.py#L134) |
| `Gemma4UnifiedAttention` | [`encoders/gemma_4_unified.py#L106`](../../python/sglang/multimodal_gen/runtime/models/encoders/gemma_4_unified.py#L106) |
| `LlamaAttention` | [`encoders/llama.py#L101`](../../python/sglang/multimodal_gen/runtime/models/encoders/llama.py#L101) |
| `MingAttention` | [`encoders/ming_image.py#L64`](../../python/sglang/multimodal_gen/runtime/models/encoders/ming_image.py#L64) |
| `MistralAttention` | [`encoders/mistral_3.py#L153`](../../python/sglang/multimodal_gen/runtime/models/encoders/mistral_3.py#L153) |
| `Qwen2_5_VLAttention` | [`encoders/qwen2_5vl.py#L182`](../../python/sglang/multimodal_gen/runtime/models/encoders/qwen2_5vl.py#L182) |
| `Qwen3Attention` | [`encoders/qwen3.py#L183`](../../python/sglang/multimodal_gen/runtime/models/encoders/qwen3.py#L183) |
| `Qwen3_5Attention` | [`encoders/qwen3_5.py#L157`](../../python/sglang/multimodal_gen/runtime/models/encoders/qwen3_5.py#L157) |
| `Qwen3VLTextAttention` | [`encoders/qwen3vl.py#L217`](../../python/sglang/multimodal_gen/runtime/models/encoders/qwen3vl.py#L217) |
| `_PackedVarlenAttention` | [`encoders/qwen_vl_vision.py#L41`](../../python/sglang/multimodal_gen/runtime/models/encoders/qwen_vl_vision.py#L41) |
| `_StridedSdpaAttention` | [`encoders/qwen_vl_vision.py#L71`](../../python/sglang/multimodal_gen/runtime/models/encoders/qwen_vl_vision.py#L71) |
| `AttentionType` | [`encoders/t5.py#L54`](../../python/sglang/multimodal_gen/runtime/models/encoders/t5.py#L54) |

## [44 模型类名索引    /    4  共 4 页](pages/44-models-4.excalidraw)

runtime/models 下类名含 attention 或 attn 的顶层类，忽略大小写。橙色为元数据、上下文或辅助结构。

| 类名 | 文件与首行 |
| --- | --- |
| `AttentionMetadata` | [`encoders/t5.py#L67`](../../python/sglang/multimodal_gen/runtime/models/encoders/t5.py#L67) |
| `T5MultiHeadAttention` | [`encoders/t5.py#L182`](../../python/sglang/multimodal_gen/runtime/models/encoders/t5.py#L182) |
| `T5Attention` | [`encoders/t5.py#L195`](../../python/sglang/multimodal_gen/runtime/models/encoders/t5.py#L195) |
| `T5LayerSelfAttention` | [`encoders/t5.py#L417`](../../python/sglang/multimodal_gen/runtime/models/encoders/t5.py#L417) |
| `Qwen3Attention` | [`sensenova_u1/neo_unify/modeling_qwen3.py#L611`](../../python/sglang/multimodal_gen/runtime/models/sensenova_u1/neo_unify/modeling_qwen3.py#L611) |
| `AttnBlock` | [`vaes/autoencoder_kl_conv3d_hunyuan_image3.py#L94`](../../python/sglang/multimodal_gen/runtime/models/vaes/autoencoder_kl_conv3d_hunyuan_image3.py#L94) |
| `QwenImageAttentionBlock` | [`vaes/autoencoder_kl_qwenimage.py#L418`](../../python/sglang/multimodal_gen/runtime/models/vaes/autoencoder_kl_qwenimage.py#L418) |
| `QwenImage21AttentionBlock` | [`vaes/autoencoder_kl_qwenimage21.py#L203`](../../python/sglang/multimodal_gen/runtime/models/vaes/autoencoder_kl_qwenimage21.py#L203) |
| `LidarNeighborhoodAttention` | [`vaes/cosmos3_lidar/layers.py#L131`](../../python/sglang/multimodal_gen/runtime/models/vaes/cosmos3_lidar/layers.py#L131) |
| `LidarCausalTemporalAttention` | [`vaes/cosmos3_lidar/layers.py#L260`](../../python/sglang/multimodal_gen/runtime/models/vaes/cosmos3_lidar/layers.py#L260) |
| `LidarJointAttention` | [`vaes/cosmos3_lidar/layers.py#L383`](../../python/sglang/multimodal_gen/runtime/models/vaes/cosmos3_lidar/layers.py#L383) |
| `AttnBlock` | [`vaes/flux3_image_vae.py#L67`](../../python/sglang/multimodal_gen/runtime/models/vaes/flux3_image_vae.py#L67) |
| `CrossAttentionProcessor` | [`vaes/hunyuan3d_vae.py#L26`](../../python/sglang/multimodal_gen/runtime/models/vaes/hunyuan3d_vae.py#L26) |
| `QKVMultiheadCrossAttention` | [`vaes/hunyuan3d_vae.py#L131`](../../python/sglang/multimodal_gen/runtime/models/vaes/hunyuan3d_vae.py#L131) |
| `MultiheadCrossAttention` | [`vaes/hunyuan3d_vae.py#L174`](../../python/sglang/multimodal_gen/runtime/models/vaes/hunyuan3d_vae.py#L174) |
| `ResidualCrossAttentionBlock` | [`vaes/hunyuan3d_vae.py#L209`](../../python/sglang/multimodal_gen/runtime/models/vaes/hunyuan3d_vae.py#L209) |
| `QKVMultiheadAttention` | [`vaes/hunyuan3d_vae.py#L247`](../../python/sglang/multimodal_gen/runtime/models/vaes/hunyuan3d_vae.py#L247) |
| `MultiheadAttention` | [`vaes/hunyuan3d_vae.py#L288`](../../python/sglang/multimodal_gen/runtime/models/vaes/hunyuan3d_vae.py#L288) |
| `ResidualAttentionBlock` | [`vaes/hunyuan3d_vae.py#L323`](../../python/sglang/multimodal_gen/runtime/models/vaes/hunyuan3d_vae.py#L323) |
| `CrossAttentionDecoder` | [`vaes/hunyuan3d_vae.py#L392`](../../python/sglang/multimodal_gen/runtime/models/vaes/hunyuan3d_vae.py#L392) |
| `HunyuanVAEAttention` | [`vaes/hunyuanvae.py#L121`](../../python/sglang/multimodal_gen/runtime/models/vaes/hunyuanvae.py#L121) |
| `AttnBlock1D` | [`vaes/kandinsky6_audio_vae/mmaudio_vae.py#L99`](../../python/sglang/multimodal_gen/runtime/models/vaes/kandinsky6_audio_vae/mmaudio_vae.py#L99) |
| `LTX2AudioAttnBlock` | [`vaes/ltx_2_audio.py#L88`](../../python/sglang/multimodal_gen/runtime/models/vaes/ltx_2_audio.py#L88) |
| `CausalAttention` | [`vaes/minimax_h3_audio_vae/audio_vae.py#L37`](../../python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_audio_vae/audio_vae.py#L37) |
| `AttnProjection` | [`vaes/minimax_h3_audio_vae/audio_vae.py#L116`](../../python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_audio_vae/audio_vae.py#L116) |
| `Attention` | [`vaes/minimax_h3_video_vae/attention.py#L181`](../../python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_video_vae/attention.py#L181) |
| `GenAttention` | [`vaes/nomas.py#L305`](../../python/sglang/multimodal_gen/runtime/models/vaes/nomas.py#L305) |
| `WanAttentionBlock` | [`vaes/wanvae.py#L915`](../../python/sglang/multimodal_gen/runtime/models/vaes/wanvae.py#L915) |
| `WanDistAttentionBlock` | [`vaes/wanvae.py#L1080`](../../python/sglang/multimodal_gen/runtime/models/vaes/wanvae.py#L1080) |
| `ReleaseVisionAttention` | [`vlas/lingbot_vla_v2_core.py#L50`](../../python/sglang/multimodal_gen/runtime/models/vlas/lingbot_vla_v2_core.py#L50) |
| `PiGemmaAttention` | [`vlas/pi05_core.py#L257`](../../python/sglang/multimodal_gen/runtime/models/vlas/pi05_core.py#L257) |

## [45 SGLang  ·  内核与后端实现](pages/45-impl.excalidraw)

runtime/layers/attention/backends 下以 Impl 结尾的顶层类，包含橙色抽象基类。一个枚举可关联多个设备实现。

| 类名 | 文件与首行 |
| --- | --- |
| `AITerImpl` | [`aiter.py#L461`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/aiter.py#L461) |
| `AITERQuantImpl` | [`aiter_quant.py#L198`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/aiter_quant.py#L198) |
| `AITERSageImpl` | [`aiter_sage.py#L31`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/aiter_sage.py#L31) |
| `AMXATTNImpl` | [`amx_attn.py#L40`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/amx_attn.py#L40) |
| `AscendFAImpl` | [`ascend_fa.py#L293`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/ascend_fa.py#L293) |
| `AscendSparseAttentionImpl` | [`ascend_sparse_attn.py#L260`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/ascend_sparse_attn.py#L260) |
| `AttentionImpl` | [`attention_backend.py#L137`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/attention_backend.py#L137) |
| `BlockSparseAttentionImpl` | [`block_sparse_attn.py#L128`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/block_sparse_attn.py#L128) |
| `CubeSparseAttentionImpl` | [`cube_sparse_attn/backend.py#L269`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/cube_sparse_attn/backend.py#L269) |
| `FlashAttentionImpl` | [`flash_attn.py#L367`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/flash_attn.py#L367) |
| `FlashAttention2Impl` | [`flash_attn_2.py#L38`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/flash_attn_2.py#L38) |
| `FlashInferFA2Impl` | [`flashinfer_fa2.py#L33`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/flashinfer_fa2.py#L33) |
| `FP8FlashAttentionSM120Impl` | [`fp8_fa_sm120_attn.py#L102`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/fp8_fa_sm120_attn.py#L102) |
| `HybridWindowAttentionH3Impl` | [`hybrid_window_attn_h3.py#L299`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/hybrid_window_attn_h3.py#L299) |
| `LaserAttentionImpl` | [`laser_attn.py#L64`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/laser_attn.py#L64) |
| `RainFusionAttentionImpl` | [`rain_fusion_attn.py#L88`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/rain_fusion_attn.py#L88) |
| `SageAttentionImpl` | [`sage_attn.py#L54`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sage_attn.py#L54) |
| `SageAttention3Impl` | [`sage_attn3.py#L34`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sage_attn3.py#L34) |
| `SDPAImpl` | [`sdpa.py#L141`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sdpa.py#L141) |
| `CudnnSDPAImpl` | [`sdpa.py#L414`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sdpa.py#L414) |
| `DynamicCudnnSDPAImpl` | [`sdpa.py#L447`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sdpa.py#L447) |
| `SlidingTileAttentionImpl` | [`sliding_tile_attn.py#L93`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sliding_tile_attn.py#L93) |
| `SolAttnImpl` | [`sol_attn.py#L99`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sol_attn.py#L99) |
| `SpargeAttentionImpl` | [`sparge_attn.py#L69`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sparge_attn.py#L69) |
| `SparseLinearAttentionImpl` | [`sparse_linear_attn.py#L113`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sparse_linear_attn.py#L113) |
| `SageSparseLinearAttentionImpl` | [`sparse_linear_attn.py#L318`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sparse_linear_attn.py#L318) |
| `SparseVideoGen2AttentionImpl` | [`sparse_video_gen_2_attn.py#L160`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/sparse_video_gen_2_attn.py#L160) |
| `SubBlockSparseAttentionImpl` | [`subblock_sparse_attn.py#L497`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/subblock_sparse_attn.py#L497) |
| `VideoSparseAttentionImpl` | [`video_sparse_attn.py#L224`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/video_sparse_attn.py#L224) |
| `VideoSparseAttentionH3Impl` | [`video_sparse_attn_h3.py#L580`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/video_sparse_attn_h3.py#L580) |
| `VMOBAAttentionImpl` | [`vmoba.py#L140`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/vmoba.py#L140) |
| `XPUAttentionImpl` | [`xpu_backend.py#L87`](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/xpu_backend.py#L87) |

## [46 LightX2V  ·  注意力调用封装](pages/46-lightx2v.excalidraw)

lightx2v/common/ops/attn 下类名含 Weight 的顶层类，含橙色模板。代码存在不代表当前请求选择了该路径。

| 类名 | 文件与首行 |
| --- | --- |
| `DraftAttnWeight` | [`draft_attn.py#L36`](../../../faceswap/lightx2v/common/ops/attn/draft_attn.py#L36) |
| `DynamicSparseAttnWeight` | [`dynamic_sparse_attn.py#L78`](../../../faceswap/lightx2v/common/ops/attn/dynamic_sparse_attn.py#L78) |
| `FlashAttn2Weight` | [`flash_attn.py#L36`](../../../faceswap/lightx2v/common/ops/attn/flash_attn.py#L36) |
| `FlashAttn2VarlenWeight` | [`flash_attn.py#L133`](../../../faceswap/lightx2v/common/ops/attn/flash_attn.py#L133) |
| `FlashAttn3Weight` | [`flash_attn.py#L178`](../../../faceswap/lightx2v/common/ops/attn/flash_attn.py#L178) |
| `FlashAttn4Weight` | [`flash_attn.py#L254`](../../../faceswap/lightx2v/common/ops/attn/flash_attn.py#L254) |
| `SparseFlashAttn4Weight` | [`flash_attn.py#L285`](../../../faceswap/lightx2v/common/ops/attn/flash_attn.py#L285) |
| `FlexAttnWeight` | [`flex_attn.py#L80`](../../../faceswap/lightx2v/common/ops/attn/flex_attn.py#L80) |
| `GeneralSparseAttnWeight` | [`general_sparse_attn.py#L9`](../../../faceswap/lightx2v/common/ops/attn/general_sparse_attn.py#L9) |
| `NbhdAttnWeight` | [`nbhd_attn.py#L73`](../../../faceswap/lightx2v/common/ops/attn/nbhd_attn.py#L73) |
| `NbhdAttnWeightFlashInfer` | [`nbhd_attn.py#L149`](../../../faceswap/lightx2v/common/ops/attn/nbhd_attn.py#L149) |
| `PagedFlashAttn3Weight` | [`paged_flash_attn.py#L115`](../../../faceswap/lightx2v/common/ops/attn/paged_flash_attn.py#L115) |
| `RadialAttnWeight` | [`radial_attn.py#L126`](../../../faceswap/lightx2v/common/ops/attn/radial_attn.py#L126) |
| `RainfusionAttnWeight` | [`rainfusion_attn.py#L64`](../../../faceswap/lightx2v/common/ops/attn/rainfusion_attn.py#L64) |
| `RingAttnWeight` | [`ring_attn.py#L28`](../../../faceswap/lightx2v/common/ops/attn/ring_attn.py#L28) |
| `SageAttn2Weight` | [`sage_attn.py#L79`](../../../faceswap/lightx2v/common/ops/attn/sage_attn.py#L79) |
| `SageAttn3Weight` | [`sage_attn.py#L137`](../../../faceswap/lightx2v/common/ops/attn/sage_attn.py#L137) |
| `SparseSageAttn2Weight` | [`sage_attn.py#L168`](../../../faceswap/lightx2v/common/ops/attn/sage_attn.py#L168) |
| `SparseSageAttn3Weight` | [`sage_attn.py#L231`](../../../faceswap/lightx2v/common/ops/attn/sage_attn.py#L231) |
| `SageAttn2KInt8VFP8Weight` | [`sage_attn.py#L289`](../../../faceswap/lightx2v/common/ops/attn/sage_attn.py#L289) |
| `SageAttn2Sm120CachedWeight` | [`sage_sm120_cached.py#L33`](../../../faceswap/lightx2v/common/ops/attn/sage_sm120_cached.py#L33) |
| `SolAttnWeight` | [`sol_attn.py#L238`](../../../faceswap/lightx2v/common/ops/attn/sol_attn.py#L238) |
| `SpargeAttnWeight` | [`sparge_attn.py#L16`](../../../faceswap/lightx2v/common/ops/attn/sparge_attn.py#L16) |
| `Svg2AttnWeight` | [`svg2_attn.py#L120`](../../../faceswap/lightx2v/common/ops/attn/svg2_attn.py#L120) |
| `SvgAttnWeight` | [`svg_attn.py#L184`](../../../faceswap/lightx2v/common/ops/attn/svg_attn.py#L184) |
| `AttnWeightTemplate` | [`template.py#L9`](../../../faceswap/lightx2v/common/ops/attn/template.py#L9) |
| `TorchSDPAWeight` | [`torch_sdpa.py#L12`](../../../faceswap/lightx2v/common/ops/attn/torch_sdpa.py#L12) |
| `TorchSDPAMPSWeight` | [`torch_sdpa_mps.py#L10`](../../../faceswap/lightx2v/common/ops/attn/torch_sdpa_mps.py#L10) |
| `TorchSDPAVarlenWeight` | [`torch_sdpa_varlen.py#L9`](../../../faceswap/lightx2v/common/ops/attn/torch_sdpa_varlen.py#L9) |
| `UlyssesAttnWeight` | [`ulysses_attn.py#L33`](../../../faceswap/lightx2v/common/ops/attn/ulysses_attn.py#L33) |
