# 热门形状的离线编译与部署引擎计划

目标是缩短新 worker 的首次编译时间，或提高某一段 GPU 计算的热态速度。先从已由[区域编译实验](compile_cuda_graph_plan.md)证明有价值的一个子模块开始。AOTInductor、Torch-TensorRT 均为待适配方案。第一轮保留原权重、BF16 和当前卸载策略，避免精度、内核与权重驻留同时变化。

## 选择能独立计时的子图

| 候选 | 输入和输出约定 | 最小验证 |
| --- | --- | --- |
| VAE 内部卷积子模块 | 固定一个常规解码 tile 的 shape、dtype、stride。需要历史张量时，把上一份缓存作为输入、下一份缓存作为输出，释放和回存仍由原调度完成。 | 同一 tile 连续两步和两个 tile 交替逐步比对，确认每个 tile 只更新自己的历史。测固定缓冲复制和工作区。 |
| DiT FFN | 先只覆盖一个常见 token chunk，再加入最后一块的真实长度。记录权重是否内嵌到工件，对 40 层统计实际工件体积及设备内存。 | 用两个同形状层、不同权重和不同输入交错运行，逐层对照。若打包复制了整模型权重而显存装不下，缩小范围或优先选择常驻 VAE 子段。 |
| CLIP 图像编码器 | 当前入口形状固定。只在启动或整片分析显示值得优化时验证整模块。 | 检查服务使用的倒数第二层输出、图像 token 次序和 dtype，核算每窗一次调用对整片的贡献。 |

## 实施与停止条件

1. **生成冻结样例和输入约定。** 在目标版本采集横屏常规形状、尾块、另一分辨率桶，以及各自的参考输出。先验证抽出的普通 PyTorch 子模块与原实现一致，记录单次耗时、显存和在整片的调用数。[DiT 实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/transformer_wan.py) · [VAE 实现](../../../../../python/sglang/multimodal_gen/runtime/wan21_vsr/autoencoder_kl_wan.py)
2. **导出与编译各做一组。** 比较当前路径、已预热的区域编译和一个事先构建的工件。AOTInductor 先验证同版本运行时能加载导出的模块；Torch-TensorRT 先检查可转换的算子和分区。记录回落到 PyTorch 的段数、跨段格式转换、引擎构建时间、工件大小与 workspace。引擎间切换或复制耗尽算子收益时停止扩大范围。[AOTInductor 部署机制](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_aot_inductor.html) · [Torch-TensorRT 分区](https://docs.pytorch.org/TensorRT/user_guide/compilation/unsupported_ops.html)
3. **验证可部署性。** 先在实验镜像核对实际可用版本，记录目标 GPU、驱动、运行库、代码与权重摘要、构建选项、精度和形状范围。按这些字段匹配工件；工件缺失、版本不符或输入越界时选原实现。对权重更新、旧工件、只读目录和新进程首次加载各跑一次。记录新增构建依赖和镜像增量。
4. **用服务入口决策。** 除阶段耗时，还要比较空缓存启动、带工件启动、首片和连续热片；把加载工件、转换、额外复制全部计入。逐层、逐窗与编码前 RGB 通过对应精度档验收后，再考虑作为可选配置。若主要收益来自缩短冷启，用节点重启频率评估离线构建成本；若热片更快，以端到端配对计时和内存预算决定启用。[统一验收](benchmark_plan.md)
