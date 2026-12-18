# 多模态注意力图谱

**[浏览与搜索](index.html)　·　[可编辑总图](atlas.excalidraw)　·　[带书签的 PDF](atlas.pdf)　·　[逐图源码](SOURCES.md)　·　[本地清单](LOCAL.md)**

截至 2026-12-15，图册收录 **36 个主题、144 张带源码的机制图解**。总图有 47 个画板，包含导览、三个专题和七页本地清单。编号从 00 开始。

下载到本地后，在浏览器打开 `index.html`，输入图号、中文名、模型或类名。按左右方向键翻页，按 `/` 搜索，点击图面可放大。可用 [Excalidraw](https://excalidraw.com/) 打开总图或 [单页文件](pages/)。在 PDF 中，点首页分区进入章节，点左上角页码返回。PDF 印刷页码比图号大 1。

## 先看这几处

| 想弄清的问题 | 建议从这里读起 |
| --- | --- |
| 文本和图像在什么地方交换信息 | [05 四类连接](pages/05-fusion.excalidraw) → [06 语言模型接入](pages/06-bridge.excalidraw) → [07 少量查询](pages/07-query.excalidraw) |
| 同样读取两路条件，为什么数值不同 | [09 扩散条件](pages/09-diffusion.excalidraw) → [38 手算两个分母](pages/38-softmax-example.excalidraw) |
| 同一张图能否双向看，视频是否能看到未来 | [11 掩码](pages/11-mask.excalidraw) → [14 时空](pages/14-video.excalidraw) → [18 分组因果](pages/18-sensor.excalidraw) |
| 哪些机制出现在换脸路径里 | [10D 混合打包](pages/10-joint.excalidraw) → [37 H3 末层](pages/37-faceswap-h3.excalidraw) → [36 并行](pages/36-parallel.excalidraw) |
| 为什么几种视频稀疏方案不能直接替换 | [29 路由](pages/29-routing.excalidraw) → [30 混合分支](pages/30-sparse.excalidraw) → [39 VSA 和 VSA2](pages/39-vsa-routing.excalidraw) |
| 如何找到当前实现 | [枚举、模型类、执行类](LOCAL.md) 列出路径、行号与符号。模型内部也可能调用封装外的算子。 |

## 一层注意力有多个独立属性

以点积注意力为例，令 Q 有 M 行，K 和 V 有 N 行，d 是每头的键维度。单头输出可以写成 `O = softmax_K(QKᵀ / √d + B + mask) V`。B 是可选偏置。加性掩码在可见处为 0，禁止处为负无穷。每个有效查询应有至少一个可读键，全屏蔽行要按具体实现处理。[原始 Transformer](https://arxiv.org/abs/1706.03762)

1. **先查数据来源。** 谁生成 Q，谁生成 K/V，输出回写谁。查询行数决定输出行数，键值长度决定每行的候选数。
2. **再查归一化。** 一次联合注意力中不同模态共用分母。若有两次交叉注意力，分别归一后再加权，会得到另一种函数。图 38 取相同的三个零分数和三个值 2、4、9。联合结果为 5，两路相加为 12。
3. **检查可见区域。** 矩阵纵轴是 Q，横轴是 K。有色格表示可读，灰格表示屏蔽，联合图中的绿色格是跨模态区域。块、邻域和概率柱状图为示意，实际尺寸看配置。箭头沿数据流，分支也可能表示按配置择一，见各卡说明。
4. **检查头与位置。** MHA、MQA、GQA 说明头怎样共享 KV。MLA 引入低秩内容分量。RoPE、相对位置偏置等影响匹配。它们可以和不同融合结构组合。
5. **最后查执行。** SDPA 是调用接口。稠密 FlashAttention 以分块在线归一化执行，数学上保留合法配对，浮点结果可能有差异。量化会改变操作数，筛块会改变参与计算的连接。线性层和混合层还可能需要专门训练的权重。[FlashAttention](https://arxiv.org/abs/2205.14135)

## 看换脸代码时

图 37 对应当前工作区的 LightX2V `ref2av` 和 SGLang 换脸单卡 `full` 兼容分支。输入按文本、可选引导、参考、目标音频、目标视频排列。只有最后一层且布局检查通过时，才在全量投影后截取目标查询，保留全部 K/V。一般情况下，前层条件行会继续参与后续计算。

在[已有的 90 帧样例](../add_new_mode/add_faceswap/LOSSLESS.md)中，从 N = 33,739 行保留 M = 15,852 行。最后一层少算 (N−M)/N ≈ 53.0% 的查询。若 50 层原本等长，总配对减少 (N−M)/(50N) ≈ 1.06%。数字只描述该示例的配对数量，本次没有重新测量耗时或画质。图 30B 和 30C 是另两种 H3 机制，启用条件分别依赖路由配置和模型权重。

## 范围与证据

图册按[多模态 Transformer 综述](https://arxiv.org/abs/2206.06488)涉及的融合问题组织，并补充后续生成、三维、音频、线性与稀疏实现。主题包含多模态专用结构、可复用的通用骨干、视觉与语音特征门，以及执行策略。144 是图解数量，多个图解可以描述同一层的不同属性。领域持续变化，公开文献和私有实现没有可核验的全球总清单。

本地全量清点限定在 [LOCAL.md](LOCAL.md) 所列目录、类名条件与后端枚举，包含抽象类和元数据。关键函数和调用分支另列在 [SOURCES.md](SOURCES.md)。外部入口经源码文件核对，部分采用第三方参考实现，图 39 的 VSA2 一侧为[论文示意](https://arxiv.org/abs/2609.32882)。未据此推断本仓库已实现 VSA2。

## 全部画板

| 可编辑画板 | 画面内容 |
| --- | --- |
| [00 多模态注意力图谱](pages/00-map.excalidraw) | 从计算关系到模型源码，再到当前换脸链路。 |
| [01 分数从哪里来](pages/01-score.excalidraw) | 缩放点积、加性注意力、双线性交互、余弦注意力 |
| [02 分数、权重与门控](pages/02-weights.excalidraw) | 分数软截断、可学习吸收项、差分注意力、逐元素输出门 |
| [03 查询头怎样共享键和值](pages/03-heads.excalidraw) | 多头注意力、多查询注意力、分组查询注意力、多头潜在注意力 |
| [04 位置怎样影响匹配](pages/04-position.excalidraw) | 相对位置分桶、线性距离偏置、旋转位置编码、多轴旋转编码 |
| [05 跨模态连接的四种基本形状](pages/05-fusion.excalidraw) | 模态内自注意力、单向交叉注意力、双向协同注意力、拼接后自注意力 |
| [06 视觉怎样接入语言模型](pages/06-bridge.excalidraw) | 双塔后期匹配、视觉词元注入、插层门控交叉、共享瓶颈词元 |
| [07 少量查询读取长输入](pages/07-query.excalidraw) | 潜在阵列、查询变换器、潜变量重采样、探针池化 |
| [08 从视觉位置到对象和区域](pages/08-object.excalidraw) | 对象查询、掩码交叉注意力、槽竞争、可学习分组 |
| [09 扩散模型怎样读条件](pages/09-diffusion.excalidraw) | 串行自注意与跨读、解耦图像提示、图生视频双条件、双流联合注意力 |
| [10 图像、文本与音视频生成](pages/10-joint.excalidraw) | 单流并行投影、联合缓冲区、音视频双向交叉、混合模态打包 |
| [11 哪些位置互相可见](pages/11-mask.excalidraw) | 全双向、因果自注意力、双向前缀、图像块内双向 |
| [12 长序列怎样保留远处信息](pages/12-long.excalidraw) | 因果滑窗、局部与全局交替、滑窗与全局词元、随机块稀疏 |
| [13 视觉窗口与下采样](pages/13-windows.excalidraw) | 移动窗口、分窗与全图层、滑动邻域、空间降采样 |
| [14 时空展开、分解与流式更新](pages/14-video.excalidraw) | 联合时空注意力、先时间后空间、轴向注意力、流式缓存读取 |
| [15 声音序列怎样汇聚](pages/15-audio.excalidraw) | 语音解码跨读、相对时间打分、分块与重叠上下文、注意力统计池化 |
| [16 音画对齐与多源融合](pages/16-av.excalidraw) | 逐帧音频注入、逐帧探针池化、变长音频分段、局部全局融合 |
| [17 从二维采样到三维坐标](pages/17-geometry.excalidraw) | 多尺度可变形、多相机空间跨读、鸟瞰时序融合、点云向量注意力 |
| [18 雷达扫描与动作生成](pages/18-sensor.excalidraw) | 环形空间邻域、沿扫描时间读取、因果时空联合、视觉语言动作分块 |
| [19 提示、区域和文本怎样对齐](pages/19-grounding.excalidraw) | 双向提示交互、共用跨模态分数、自引导交叉、对象门控注入 |
| [20 注意力层内外的复用](pages/20-variants.excalidraw) | 跨层共享键值、头间混合、深度方向残差、双条件插值 |
| [21 视觉与声音的通道重标定](pages/21-gates.excalidraw) | 通道挤压与激励、通道与空间串联、高效通道注意力、坐标注意力 |
| [22 空间关系、通道关系与尺度选择](pages/22-maps.excalidraw) | 非局部块、通道交叉协方差、三轴交互门、选择性卷积核 |
| [23 像素级空间关系](pages/23-pixels.excalidraw) | 十字交叉、膨胀局部窗口、位置关系图、无参神经元门 |
| [24 把分数映射成权重](pages/24-distribution.excalidraw) | 逐对激活、单纯形投影、稀疏概率映射、硬选择与直通梯度 |
| [25 用特征映射或状态代替逐对读取](pages/25-linear.excalidraw) | 非负特征映射、随机特征近似、带遗忘门的线性层、门控增量更新 |
| [26 低秩近似与内容分桶](pages/26-approx.excalidraw) | 序列低秩投影、地标近似、局部敏感哈希、聚类路由 |
| [27 混合层和压缩历史](pages/27-hybrid.excalidraw) | 交替线性与全注意力、原生稀疏三分支、高压缩历史、索引压缩历史 |
| [28 固定时空结构的稀疏读取](pages/28-tiles.excalidraw) | 滑动瓦片窗口、网格块窗口、径向稀疏、邻近块加锚点 |
| [29 根据视频内容和头选择候选](pages/29-routing.excalidraw) | 时空头分类、语义重排、低分辨率预判、视频块混合 |
| [30 视频稀疏与线性补偿](pages/30-sparse.excalidraw) | 视频稀疏注意力、混合段视频稀疏、窗口与补集、稀疏线性融合 |
| [31 从块级估计到执行计划](pages/31-block.excalidraw) | 自适应块稀疏、子块路由、立方块路由、重排与池化筛选 |
| [32 视觉词元数量和权重](pages/32-pyramid.excalidraw) | 类别查询、多尺度池化、可学习词元选择、按合并规模校正 |
| [33 图像编辑与生成时控制](pages/33-control.excalidraw) | 交叉权重干预、扰动注意力引导、联合注意力加图像提示、同帧参考约束 |
| [34 稠密注意力怎样执行](pages/34-kernel.excalidraw) | 统一调用接口、在线分块归一、变长打包、分页缓存读取 |
| [35 低精度与运行时近似](pages/35-precision.excalidraw) | 量化注意力、每头 FP8、量化加筛块、运行时跳过 |
| [36 多卡怎样计算同一张注意力图](pages/36-parallel.excalidraw) | 序列换头、环形注意力、二维序列并行、按头切权重 |
| [37 MiniMax H3 换脸如何保留全部条件](pages/37-faceswap-h3.excalidraw) | LightX2V ref2av  ·  单卡 full 命中末层优化  ·  90 帧、1024 × 576 的已有示例  ·  每头配对数 |
| [38 同一个查询，为什么会得到 5 或 12](pages/38-softmax-example.excalidraw) | 固定一个图像查询，两个文本键和一个图像键的打分全为 0。V 为标量，省略输出投影、门和残差。 |
| [39 从固定预算到按查询分配预算](pages/39-vsa-routing.excalidraw) | 对照源码与论文中的路由粒度。色块仅示意保留的 KV，分数和数量均为教学例子。 |
| [40 SGLang  ·  30 个注意力后端枚举项](pages/40-backends.excalidraw) | 按 AttentionBackendEnum 的声明顺序排列。右侧给出代表实现或用途，实际设备路由还要看平台和配置。 |
| [41 模型类名索引    /    1  共 4 页](pages/41-models-1.excalidraw) | runtime/models 下类名含 attention 或 attn 的顶层类，忽略大小写。橙色为元数据、上下文或辅助结构。 |
| [42 模型类名索引    /    2  共 4 页](pages/42-models-2.excalidraw) | runtime/models 下类名含 attention 或 attn 的顶层类，忽略大小写。橙色为元数据、上下文或辅助结构。 |
| [43 模型类名索引    /    3  共 4 页](pages/43-models-3.excalidraw) | runtime/models 下类名含 attention 或 attn 的顶层类，忽略大小写。橙色为元数据、上下文或辅助结构。 |
| [44 模型类名索引    /    4  共 4 页](pages/44-models-4.excalidraw) | runtime/models 下类名含 attention 或 attn 的顶层类，忽略大小写。橙色为元数据、上下文或辅助结构。 |
| [45 SGLang  ·  内核与后端实现](pages/45-impl.excalidraw) | runtime/layers/attention/backends 下以 Impl 结尾的顶层类，包含橙色抽象基类。一个枚举可关联多个设备实现。 |
| [46 LightX2V  ·  注意力调用封装](pages/46-lightx2v.excalidraw) | lightx2v/common/ops/attn 下类名含 Weight 的顶层类，含橙色模板。代码存在不代表当前请求选择了该路径。 |

## 文件与使用环境

所有图形和文字均为原生 Excalidraw 元素，可独立编辑。总图按画板组织，单页按机制分组。使用 Excalidraw 0.18.1 重新导入总图和各分图，检查元素、分组引用、文字与连接线。浏览页和 PDF 使用同一批场景导出。浏览页包含 Noto Sans SC 字体及随附许可。

在线源码需要网络连接。本地链接按本工作区两个相邻仓库的目录结构生成。单独解压图册时仍可离线看图和查符号，恢复相对链接需把图册放回 `sglang/docs_always/attention_atlas/`，并保留相邻的 `faceswap/lightx2v/` 源码。
