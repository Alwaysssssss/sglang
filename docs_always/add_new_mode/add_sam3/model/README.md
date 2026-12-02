# SAM3 推理流程、模型结构与算子

同一个 `sam3.pt` 提供两种分割能力。**概念分割**接收文本或示例框，用 200 个对象查询找出匹配概念的实例。**实例分割**接收指定对象的点、框或视频种子掩码，用 SAM 交互头预测该对象的掩码。视频在此基础上维护对象 ID 和跨帧记忆，因此可以在概念模式下发现新对象，也可以在实例模式下沿用调用方给定的 ID。

[打开 SAM3 可编辑推理图](sam3-inference.excalidraw)。画布顶部是四种请求的端到端路径，下方 A–D 分别展开视觉主干、概念检测器、交互分割头和视频记忆循环。布局沿用参考图从总流程下钻到重复层、算子和张量形状的读法。[Wan2.1 参考图](../../../alg-arch/Wan21_t2v1-3B-always.excalidraw)

本文以当前 SGLang 单卡 worker 的 `RuntimeOwner.initialize` 和 vendored builder 为准。它从同一权重文件分别构造常驻的图片模型和视频模型。以下参数对应 SAM3 的 `build_sam3_image_model`、`build_sam3_video_model` 路径，SAM3.1 multiplex 使用另一套构造器。[运行时][runtime] · [模型构造器][builder]

## 从请求到掩码

| 请求 | 提示的语义 | 种子或首个结果 | 后续计算与输出 |
| --- | --- | --- | --- |
| 图片概念 | 文本、多个带正负标签的示例框，或两者组合 | 同图所有概念提示合并，执行一次 grounding | 每个过阈值的 query 给出一组预测框、掩码和概念置信度。按本次结果从 1 编号 |
| 图片实例 | 每个 ID 对应点、框或框加点 | 同图编码一次，每个对象分别运行 SAM 交互头 | 每个输入 ID 选一个掩码，输出预测质量及从掩码计算的框 |
| 视频概念 | 文本、一个初始视觉示例框，或两者组合 | 每个场景起点提交提示，检测匹配实例并建立轨迹 | 每帧结合概念检测及已有轨迹预测，关联、新建或抑制 ID，按帧返回可见对象 |
| 视频实例 | 在绝对帧号上给出 ID 和点、掩码或实例框 | 点进入 tracker；原尺寸掩码直接初始化；框或框加点先经图片实例头生成种子掩码 | 对已初始化 ID 做 tracker 传播，后续关键帧可更新对象；输出保留 ID |

例如用框圈住一个车轮时，图片概念路径把框内外观编码成匹配条件，可返回其他车轮。图片实例路径把框的两个角编码为同一对象的提示，返回这个车轮。视频中的实例框先走后一条路径，再把选中的掩码交给 tracker。[提示适配][videoops] · [图片模式分派][runtime]

### SGLang 的五个阶段

| 阶段 | 图片 | 视频 |
| --- | --- | --- |
| `PrepareInputs` | 读成 RGB，保留原图高宽。将 HTTP 像素点和 XYXY 框按原宽高归一化 | 读取容器宽、高、FPS，按绝对帧号整理提示 |
| `EncodeMedia` | `Sam3Processor.set_image` 计算视觉金字塔，缓存于本次请求 | `start_session` 打开异步 TorchCodec 帧加载器，确定实际帧数和场景区间。帧特征在提示和传播时按需计算 |
| `SegmentPrompts` | 概念路径运行检测器；实例路径逐对象运行交互头 | 在第一个场景的起点提交概念提示，或在该场景第一个有实例提示的关键帧写入种子 |
| `PropagateVideo` | 直接进入导出 | 在场景内传播，逐帧检查取消标记、写产物、更新进度。切换场景时重置会话状态 |
| `ExportMasks` | 返回原图尺寸、对象和所选产物。可导出 COCO RLE、PNG、NPZ、叠加图 | 返回所选场景的总帧数、原始尺寸及已写出的产物，可包括 RLE JSON、框 CSV、逐帧 NPZ 的 ZIP、叠加 MP4 |

图片请求结束释放该图特征，视频请求结束关闭 session。worker 保留两套模型供下一个请求使用。图片内可共享视觉编码；视频实例框借用常驻图片模型生成种子时，会对原始提示帧另做一次图片编码。[管线入口][pipeline] · [阶段及场景调度][run] · [产物编码][output]

### 权重加载后有哪些模型对象

| 常驻对象 | 主要子模块与调用关系 |
| --- | --- |
| 图片 `Sam3Image` | `backbone: SAM3VLBackbone` 包含视觉主干 A 和文本塔。概念路径还调用 `geometry_encoder`、`transformer.encoder/decoder`、`dot_prod_scoring`、`segmentation_head`（B） |
| 图片 `Sam3Image.inst_interactive_predictor` | `SAM3InteractiveImagePredictor` 包装由 `build_tracker` 构造的模型，从图片 backbone 取特征后调用 `sam_prompt_encoder` 和 `sam_mask_decoder`（C） |
| 视频 `Sam3VideoPredictor.model` | `Sam3VideoInferenceWithInstanceInteractivity` 组合 `detector: Sam3ImageOnVideoMultiGPU` 和 `tracker: Sam3TrackerPredictor`。当前服务在单卡上使用前者提供视觉特征和概念候选；后者包含 SAM 头、记忆注意力和 `maskmem_backbone`（D） |

[图片与视频模型装配][builder] · [模型所有者][runtime]

## A · 视觉主干与双路特征金字塔

以下用 `B` 表示图像批量，图像服务通常为 1，`H,W` 为原图高宽。空间特征用 `[B,C,h,w]`，Transformer 序列在模块边界用 `[序列,B,C]`。实例与视频的对象维在下文用 `O` 表示。空间尺寸由 1008 的输入分辨率和 stride 14 推导。

| 运算 | 输入 → 输出 | 构造与使用位置 |
| --- | --- | --- |
| RGB 预处理 | `[H,W,3] → [B,3,1008,1008]` | 图片按固定正方形 resize，像素转浮点，按通道做 `(x/255 − 0.5)/0.5`（x 为 8 位像素）；原图尺寸用于输出还原 |
| Patch embedding | `[B,3,1008,1008] → [B,72,72,1024]` | `Conv2d` 核和步幅均为 14，换轴、加平铺的绝对位置嵌入、LayerNorm；进入空间 token 序列 |
| ViT block ×32 | 5184 个 token，每个 1024 维 | 16 头、每头 64 维。28 层使用 24×24 窗口（每图 9 个窗口，各 576 token）；索引 7、15、23、31 的层使用全图注意力。Q/K 加二维 RoPE，注意力输出投影并加残差，再经 LN、MLP 1024→4736→1024、残差 |
| `Sam3DualViTDetNeck` | 主干 BCHW 特征 → 两组独立权重的 FPN | 每组从同一末层特征分别计算 ×4、×2、×1 三档，用转置卷积放大，并用 1×1、3×3 卷积投影到 256 通道，另产出正弦位置编码。配置还有 ×0.5 档，当前 `scalp=1` 在循环中跳过它 |
| 消费端 | 边长依次为 288、144、72 | Detector 取 SAM3 FPN，72² 层展成 `[5184,B,256]`，两级高分辨率特征供掩码头。Tracker / 图片交互头取 `sam2_backbone_out`，用 `conv_s0`、`conv_s1` 分别得到 32×288²、64×144² 的跳连，最低分辨率为 256×72² |

双路共享发生在**同一次视觉前向内部**。图片 `set_image` 同时准备两组特征；视频显式实例的单卡传播在缓存未命中时传 `need_sam3_out=False`，只计算主干和 tracker 所需的 neck 分支。[图像处理器][processor] · [ViT][vit] · [双路 neck][neck] · [视频特征选择][vinf]

## B · 概念检测器

以一张图、一个概念、`K` 个示例框为例。图像概念由三路输入汇合：72² 图像 token 提供搜索空间，文本和示例框说明要找什么，200 个可学习 query 各自提出一个候选。完整调用链是 `forward_grounding → _encode_prompt → _run_encoder → _run_decoder → _run_segmentation_heads`，分数与框在 decoder 输出后由 `_update_scores_and_boxes` 生成。[Grounding 前向][image]

| 模块 | 运算与数据流 |
| --- | --- |
| 文本编码器 `VETextEncoder` | BPE（词表 49408）生成 `[B,32]` token ID；embedding 加可学习位置嵌入，经过 24 层因果 self-attention（1024 维、16 头）和 GELU MLP。末端按 token 做 LN，用 Linear 1024→256 得到 `[32,B,256]`，并输出 padding mask。图片仅给框时，文本分支输入 `visual` |
| 几何编码器 `SequenceGeometryEncoder` | 将归一化框从 XYXY 转 CXCYWH。每个框融合坐标投影、位置编码、正负标签 embedding，以及在 72² 特征上做 7×7 RoIAlign 再卷积得到的外观。追加一个 CLS，3 层 self-attention、对图像 cross-attention 和 FFN 输出 `[K+1,B,256]`。即使只有文本，几何序列也保留 CLS |
| 融合编码器 `TransformerEncoderFusion` | 连接文本和几何序列得到 `[32+K+1,B,256]` 及对应 mask。图像序列先 self-attention，再以图像为 Q 对提示做 cross-attention，经过 FFN；重复 6 层，各层为 8 头、FFN 256→2048→256。输出图像 memory `[5184,B,256]` |
| 查询解码器 `TransformerDecoder` | 200 个对象 query、可学习的初始参考框，以及一个单独的 presence token。6 层依次执行 query 自注意力、读提示、读图像 memory、FFN。图像 cross-attention 加入由参考框生成的对数相对位置偏置；每层用框偏移量更新参考框。presence token 预测图中是否存在这个概念 |
| 分数与框 | `DotProductScoring` 对有效提示做 MLP 和带 mask 的均值池化，对提示与 query 分别线性投影，再点积并乘 `1/√256`。框头在 inverse-sigmoid 空间加偏移再 sigmoid，得到归一化 `[B,200,4]` CXCYWH。图像概念分数为 `sigmoid(pred_logits) × sigmoid(presence_logit_dec)` |
| 掩码头 `UniversalSegmentationHead` | 图像 memory 再读提示，替换 FPN 最粗层。PixelDecoder 沿 72→144→288 两次最近邻上采样，与对应 FPN 相加，接 3×3 Conv、GroupNorm、ReLU。1×1 Conv 产生实例像素嵌入，末层 query 经 MLP，与每个像素用 `einsum` 点积得 `[B,200,288,288]` logits。另有单通道 semantic head；对象接口使用 `pred_masks` |
| 图片后处理 | 取联合分数严格大于请求阈值的 `N` 个 query（默认 0.5），对应框转原图像素 XYXY。仅对保留的掩码双线性插值到 `H×W`，sigmoid 后以 0.5 二值化，输出 `[N,H,W]`。视频概念在原生 detector 内合成 presence 分数，再进入视频 NMS 和轨迹关联 |

[文本与分词器][text] · [几何提示][geo] · [融合 encoder][enc] · [查询 decoder][dec] · [相似度打分][score] · [像素与掩码头][seg] · [图片阈值和坐标还原][processor]

## C · 图片实例与 SAM 交互头

1. **绑定图像特征。** `instance_predictor(state)` 取 A 的 tracker FPN，在 72² 图像嵌入上加 `no_mem_embed`。同图多个 ID 共用这份嵌入及两级高分辨率跳连。
2. **编码对象提示。** 把该对象的点和框换算到模型坐标。框拆成左上、右下两点，标签为 2、3，前景点和背景点标签为 1、0。PromptEncoder 对坐标做随机傅里叶位置编码，再加标签 embedding，得到 256 维稀疏 token；无掩码提示时，学习到的 `no_mask_embed` 广播为稠密提示。
3. **让提示与像素交互。** `MaskDecoder` 拼入对象分数 token、IoU token、4 个 mask token 和稀疏提示。2 层、8 头的 TwoWayTransformer 在每层执行 token 自注意力、token 读图、token MLP、图读 token，末端 token 再读图。图像特征经两次 stride-2 转置卷积，分别加上 144²、288² 跳连，得到 `[O,32,288,288]`（图片服务逐对象解码时 `O=1`）。
4. **生成并选择掩码。** 每个 mask token 经独立的 hypernetwork MLP 得到 32 维权重，和上采样后的像素矩阵相乘。IoU 头预测各候选质量；另一个头给出对象存在 logit，供 tracker 使用。单掩码模式使用专用 token，并可在低稳定度时回退；`multimask=True` 返回三个候选，服务按同一对象内的质量 `argmax` 选一个。
5. **还原输出。** 对候选 logits 插值到 `H×W` 并以 0 为阈值，服务输出所选二值掩码、调用方 ID 和质量分。实例框由掩码的非空行列求出，右、下端取最大索引加 1，空掩码返回零框。

仓库的双车轮样例可用于核对这一流程。原图为 1800×1200，两个 ID 各带一个框和一个前景点，各产生三个候选。两个对象都选中下标 2，质量分分别为 0.8984375 和 0.94140625，最终掩码形状为 `[2,1200,1800]`。[参考输入][wheels-in] · [已保存的 GPU 结果][wheels-out]

[实例特征绑定][image] · [坐标与候选后处理][inst] · [PromptEncoder][prompt] · [双向注意力][twoway] · [MaskDecoder][mask] · [服务端候选选择][runtime]

## D · 视频逐帧传播与记忆

**场景与种子。** 服务将每个场景作为左闭右开区间 `[start,end)`。概念提示在场景起点提交，初始示例框以归一化 XYWH 传入，再转为模型的 CXCYWH。实例提示按关键帧分组：点调用原生对象点入口，掩码按原尺寸二值化或解码 RLE 后写入，实例框先走 C。首个实例种子在场景中间时，先反向补到场景开头，再从种子正向传播到下一个关键帧或场景末尾。无种子的实例场景输出空帧；切换场景重新建轨。导出按绝对帧号升序。[种子适配][videoops] · [场景与方向调度][run]

| 每帧的数据流 | 视频概念（full） | 视频实例（已登记 ID 的 partial） |
| --- | --- | --- |
| 取帧与图像特征 | detector 编码帧、复用文本缓存，得到候选及该帧的 tracker FPN | 命中则取帧特征缓存；单卡未命中只跑 ViT 和 tracker neck |
| 当前掩码 | 已有对象从历史记忆传播；检测器提供这一帧的概念候选 | 从种子或此前记忆传播指定对象，生成掩码及 object pointer |
| 对象更新 | 检测候选按分数过滤，做基于两两 mask IoU 的 NMS；将检测 mask 与传播 mask 对齐尺寸，计算检测×轨迹的 IoU 矩阵，确定匹配、新 ID、未匹配和重复轨迹。结合遮挡、热启动及周期性重新条件化更新状态 | 服务设置 `force_tracker_propagation=True`，对已登记的 ID 执行 tracker 传播；关键帧可以新增或修正 ID。原生 predictor 另有 full 和取缓存的分支，强制传播且无已登记 ID 时回退 full |
| 输出与记忆 | 根据关联与抑制结果决定输出和写入的掩码，保留跨帧 ID；热启动缓冲可延迟交付 | 提示帧写条件状态，传播帧读写非条件状态。剔除空或被抑制的可见结果，输出带原 ID 的掩码 |

**一次 tracker 更新。** 当前帧像素和历史记忆是两个不同的输入。模型在原始 72² 视觉特征上写记忆，在读过记忆的 72² 特征上预测当前掩码。

| 环节 | 张量与算子 |
| --- | --- |
| 读记忆 | 在条件帧及传播方向上的非条件帧中选取可用记忆，加入时间位置编码，展平空间记忆并拼接对象指针。配置 `num_maskmem=7`，非条件历史最多取 6 个位置；条件帧另由 `max_cond_frames_in_attn=4` 选择，实际序列长随可用帧而变。256 维 pointer 可拆为 4 个 64 维 token |
| 融合与预测 | 4 层 memory attention；每层当前 256 维图像 token 做单头 RoPE self-attention，再对 64 维历史记忆做 cross-attention，接 2048 维 FFN，恢复 `[O,256,72,72]`。无历史的初始条件帧可直接加 `no_mem_embed`。交互头 C 输出低分辨率掩码、IoU、存在分和由 mask token 投影出的 pointer。显式掩码种子走 `_use_mask_as_output`，按给定轮廓生成 mask logits，并调用 SAM 头取得 pointer |
| 写记忆 | 点产生的条件掩码可硬阈值化，其余预测用 sigmoid，按配置缩放和平移。掩码插值到 1152²，经过 4 个 stride-2 的 3×3 卷积降至 72²；与原始帧特征的 1×1 投影相加。两个 CXBlock（7×7 depthwise Conv、LN、逐点 MLP、残差）融合，1×1 投影到 `[O,64,72,72]`，附空间位置编码。对象指针和帧状态一并供下一次读取 |
| 发布帧结果 | 原生输出 `out_binary_masks/out_obj_ids/out_probs/out_boxes_xywh`。服务把归一化 XYWH 换成原图像素 XYXY，保持原生掩码和对象分数。视频 `out_probs` 来自对象级 `obj_id_to_score`，概念轨迹取新建时的检测分，手动种子的初值为 1.0；逐帧 tracker 存在分另存，用于跟踪判断 |

默认视频构造器的检测分数阈值为 0.5，检测 NMS 的 IoU 阈值为 0.1，`assoc_iou_thresh=0.1`，`new_det_thresh=0.7` 用于已有轨迹时判断未匹配检测能否新建。没有已有轨迹时直接以保留检测初始化。是否接纳新检测还受当前帧的提示控制：有文本或该帧有几何提示时允许新检测；仅在起点给视觉框时，后续无提示帧依靠已有轨迹传播。启用时间消歧时，热启动延迟配置为 15 帧，每 16 帧可用高置信匹配重新条件化。视频请求的 `threshold` 会传给外层 predictor，当前视频模型按原生阈值执行。[视频构造参数][builder] · [检测、关联与更新][vbase] · [传播与输出][vinf] · [记忆选择与 SAM 头][tracker] · [记忆写入][memory]

卧室视频的已保存样例给出了另一条核对路径：输入为 960×540 的 200 帧视频，实例框先初始化 ID 1（记录为 `image_instance_to_mask`），请求的前 16 帧均返回了这个 ID。[视频参考输入][bedroom-in] · [视频参考结果][bedroom-out]

## 按算子定位实现

下表按数据在模型中的用途索引。形状表示模块边界的逻辑张量；同一注意力表达式的实际 kernel 由设备、dtype 和后端选择。

| 算子族 | 典型计算及出现位置 | 源码 |
| --- | --- | --- |
| 卷积、转置卷积、分组卷积 | ViT patchify 用大步幅卷积；双 neck 和 SAM head 用转置卷积升采样；PixelDecoder 用 3×3；记忆写入用 stride-2 与 depthwise 卷积 | [ViT][vit] · [Neck][neck] · [掩码头][mask] · [Memory][memory] |
| 投影、GEMM、激活与残差 | QKV、输出投影、框回归、超网络及各 FFN。ViT 前馈第一层通过 `addmm_act` 调用 `aten._addmm_activation` 融合线性层与 GELU；融合 encoder 和检测 decoder 的 FFN 用 ReLU | [融合实现][fused] · [查询解码][dec] |
| 注意力 | ViT 的窗口/全局 SDPA；文本带因果 mask 的 MHA；几何、融合和查询层的交叉注意力；SAM 头的双向注意力；tracker 对历史 K/V 的 RoPE 注意力。标准 SAM3 builder 默认 `use_fa3=False` | [ViT][vit] · [文本][text] · [融合][enc] · [SAM attention][twoway] |
| 位置与归一化 | 绝对位置 embedding、二维 RoPE、FPN 正弦位置、框相对偏置、点坐标傅里叶编码、记忆时间编码；Transformer 用 LayerNorm，像素头用 GroupNorm，掩码上下采样还用 LayerNorm2d | [位置编码][pos] · [查询解码][dec] · [点提示][prompt] · [像素头][seg] |
| 区域与尺度变换 | 示例框走 RoIAlign；几何编码器也实现点的 `grid_sample` 分支，服务实例点走 SAM PromptEncoder。PixelDecoder 用 nearest；掩码还原、关联对齐和记忆写入用 bilinear | [几何编码][geo] · [掩码预测][seg] · [记忆写入][memory] |
| 点积、归约与筛选 | 概念分数用 masked mean、matmul、clamp、sigmoid；概念掩码用 einsum；SAM 候选用 batched matmul、质量 argmax。后处理还包括比较、布尔索引、index_select、行列 any 与非空边界提取 | [分数][score] · [概念掩码][seg] · [实例掩码][mask] · [实例结果][runtime] |
| 重排与状态组装 | `flatten/permute/reshape` 在 BCHW 与序列布局间转换；`cat/stack/expand` 组装提示、候选、记忆与 pointer；缓存用帧号和 ID 索引 | [图像特征][image] · [Tracker][tracker] |
| 视频后处理 | 二值掩码展平后用 `torch.mm(A,Bᵀ)` 算两两交集，按行求面积并算并集、IoU；随后做 NMS、检测与轨迹匹配、非重叠约束、按条件清理小孔洞与小连通域。CUDA NMS 可选扩展或 Triton，CPU 走排序抑制实现 | [Mask IoU][iou] · [NMS 分派][nms] · [轨迹更新][vbase] · [连通域][cc] |
| 数据编码与导出 | BPE、媒体解码、归一化坐标变换、COCO RLE、按对象/帧序列化。它们决定模型的输入输出契约，可与网络前向分别定位 | [Tokenizer][bpe] · [视频适配][videoops] · [结果写出][output] |

接口字段与实图见[服务接口](../api.md)，各阶段的已有实测耗时见[性能对比](../performance.md)。

[pipeline]: ../../../../python/sglang/multimodal_gen/runtime/pipelines/sam3_pipeline.py
[runtime]: ../../../../python/sglang/multimodal_gen/runtime/sam3/runtime.py
[run]: ../../../../python/sglang/multimodal_gen/runtime/sam3/inference.py
[videoops]: ../../../../python/sglang/multimodal_gen/runtime/sam3/video_ops.py
[output]: ../../../../python/sglang/multimodal_gen/runtime/sam3/outputs.py
[builder]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model_builder.py
[processor]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/sam3_image_processor.py
[vit]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/vitdet.py
[neck]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/necks.py
[vinf]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/sam3_video_inference.py
[image]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/sam3_image.py
[text]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/text_encoder_ve.py
[bpe]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/tokenizer_ve.py
[geo]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/geometry_encoders.py
[enc]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/encoder.py
[dec]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/decoder.py
[score]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/model_misc.py
[seg]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/maskformer_segmentation.py
[inst]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/sam1_task_predictor.py
[vbase]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/sam3_video_base.py
[tracker]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/sam3_tracker_base.py
[memory]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/memory.py
[pos]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/model/position_encoding.py
[prompt]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/sam/prompt_encoder.py
[twoway]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/sam/transformer.py
[mask]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/sam/mask_decoder.py
[fused]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/perflib/fused.py
[iou]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/perflib/masks_ops.py
[cc]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/perflib/connected_components.py
[nms]: ../../../../python/sglang/multimodal_gen/runtime/sam3/upstream/perflib/nms.py
[wheels-in]: ../../../../resources/sam3/reference/gpu/truck_two_wheels_multimask/case.json
[wheels-out]: ../../../../resources/sam3/reference/gpu/truck_two_wheels_multimask/result.json
[bedroom-in]: ../../../../resources/sam3/reference/gpu/bedroom_instance_box/case.json
[bedroom-out]: ../../../../resources/sam3/reference/gpu/bedroom_instance_box/summary.json
