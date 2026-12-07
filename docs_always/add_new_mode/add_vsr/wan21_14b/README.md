# Wan2.1-I2V-14B 自回归视频超分迁移

将 `SwiftVR/vsr-diffuser-3` 的指定纯 DMD student 超分推理迁移到 SGLang Diffusion，保留连续因果 VAE、自回归历史前缀、3步 bridge Euler 和媒体输出语义。模型与输入以[源 docker.md](/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3/docs_always/docker.md)为准：`dmd_v4_euler_step300/lora` + 指定 teacher merged 底座，输入 `test-data-v1`；teacher 是加载依赖，不代表同时交付 teacher 独立推理。

迁移实现及本轮验证已完成。R1 完整输出和重复请求精确对齐；R0 按相同请求顺序精确复现源实现，但源与迁移版均存在首次完整请求和后续请求结果不同的问题，重复稳定性门禁未通过。完整结论见[验证报告](wan21_14b_results.md)。

首阶段范围为指定 student 的 Python/CLI、HTTP 及结果对齐，PP 后置。常规 2K（R0）与 VAE 分块解码（R1）分别建立参考、分别验收。需求和环境文档保留调研时的基线记录，后续实测结果见验证报告；范围确认记录见需求文档 §15 的 D01/D02。

- [完整需求文档](requirements.md)：源码基线、推理流程、现有实现差异、功能与接口要求、资源与并行要求、验收矩阵、分阶段交付和待实测项。
- [环境与部署准备](env.md)：已核实的镜像、容器、软件版本、GPU 映射、模型与配方、参考推理命令，以及待创建的迁移开发容器布局。
- [实施记录](wan21_14b_implementation.md)：迁移边界、实现方案和预先冻结的验收门禁。
- [使用说明](wan21_14b_usage.md)：Python、CLI、HTTP 入口及部署命令。
- [验证报告](wan21_14b_results.md)：数值与媒体对齐、重复稳定性、资源占用、性能和验证证据。
- [Dockerfile](Dockerfile.wan21_14b) 与 [额外运行依赖](wan21_14b_runtime_extra.txt)：构建路径和用法见使用说明。

本项目与 [旧 VSR 迁移](../add_vsr/requirements.md) 分开维护。旧实现是 Wan2.2 TI2V-5B 单步空间 tile 超分，不能直接套用到本项目。SGLang 接入方式同时参考 [VideoEdit 方案](../add_videoedit_diffusers/README.md)，具体复用边界见需求文档。

当前开发调整与验证：[组件复用验证](component_reuse.md)。

后续 R1 性能测试默认只运行 SGLang，复用 2026-12-01 冻结的 SwiftVR 热态基线 **695.08 秒/片**。[基线记录](opt/swiftvr_r1_baseline.json) · [运行命令](opt/lossless_r1_20261201.md#后续-r1-测试)

2026-11-30 的双实现镜像、同卡完整输出对照和性能数据见[单卡测试报告](dual_image_20261130.md)。

[单卡流程优化](flow_optimization_20261130.md)记录了初始化、逐窗口和逐层复用的改动，以及 121 帧全片的性能和精度结果。

DiT 的第二轮优化测量了 2K 窗口的 Q/K 旋转位置编码，并用同卡整片复跑验证收益和逐帧一致性。[RoPE 优化实测](rope_optimization_20261130.md)
