# Wan2.1 VSR 八阶段推理与对齐验证

```mermaid
flowchart TD
    A[Prepare 确定尺寸和窗口] --> W{还有窗口}
    W -->|有| G{本窗 LQ latent 已齐}
    G -->|缺少| B[Read 读取和预处理一组帧]
    B --> C[Encode 连续 VAE 编码]
    C --> G
    G -->|已齐| D[Condition 构造前缀、mask 和 CLIP 条件]
    D --> E[Denoise 初始化、三步 DiT / Euler 和保存 HQ 历史]
    E --> F[Decode 连续 VAE 解码新增区间]
    F --> H[Write 裁剪、校色、量化和写帧]
    H --> W
    W -->|全部完成| Z[Finalize 封装视频和音轨]
```

请求状态持有独立的 encoder / decoder cache。读帧、编码交替执行，CLIP 帧和颜色统计取自对应的预处理像素。Denoise 在一次调用内完成该窗口的采样，沿用每步回填前缀、逐帧 timestep、FP32 噪声以及历史 latent 的原有处理。Decode 仅消费新增 latent，Write 只写有效帧。

## 验证方法

原算法通过 verify_suite.py 的 reference 分支直接导入 scripts_wan21/infer_sr_ar.py。SGLang 通过 native 分支、restore CLI 和 HTTP 请求驱动同一 pipeline。正式输入为 test-data-v1/wechat_20260806_140526.mp4（121 帧），使用指定 DMD student、2K 桶、bf16、seed 42 和独立的 R0 / R1 参考。compare.py 同时核对事件指纹与逐帧编码前 RGB；媒体比较另行核对 MP4 解码帧、流属性、音频包内容和时间戳。

## 2026-11-29 实测

八阶段编排接入后 Wan21 单测 31 项通过。正式运行用了独立的单卡 L40S 进程。源入口 SHA256 为 `664333ba1756dea611de1eb1434e9818268ae2d44183d167676b7811ae1f99d5`。

| 入口和模式 | 对照本轮原算法 | 已完成范围 |
| --- | --- | --- |
| Python R1 分块解码 | 278 个共同采集点精确相同 | 117/121 帧编码前 RGB 精确相同 |
| HTTP R1 分块解码 | 214 个共同采集点精确相同 | 89/121 帧编码前 RGB 精确相同 |
| Python R0 常规解码 | 98 个共同点中 10 个不同，首处分歧为首窗 VAE 解码 | 33 帧中索引 1–8 的 RGB 最大绝对差为 1 |
| CLI R0 常规解码 | 84 个共同点中相同的 10 个不同 | 首窗 33 帧结果与 Python 一致 |

R0 首次运行时，VAE pad 申请 3.96 GiB，余量为 3.83 GiB。窗口条件产出后将 FP32 CLIP 权重移回 CPU，下一窗提取条件前重新加载至 GPU，首窗解码成功。Python R0 已完成的 98 个点全部匹配仓库冻结的原算法参考，但与本轮原算法的首窗解码仍有上述差异。差异发生前的 DiT 预测、bridge 更新均相同。

15:14 UTC 左右，本机全部八张 L40S 同时失去设备句柄，宿主机和容器均无法重新初始化 CUDA。R1 源程序已完成 121 帧，R1 候选和 R0 双方均中断。正式候选 MP4、音轨和全片零误差验收待完成。仓库保存了[部分比较与差异索引](../../../../output_results/vsr_wan21_14b/eight-stages-20261129/partial-comparison.json)、[运行日志及参考产物](../../../../output_results/vsr_wan21_14b/eight-stages-20261129/)。

CLIP 驻留调整后，已通过四个变动 Python 文件的 AST 解析。设备故障后复跑单测在收集阶段遇到 NVML Unknown Error；31 项通过记录来自故障前的八阶段版本。

### 对两份原算法参考的独立复核

直接对照本次源运行与冻结源运行的事件指纹和编码前 RGB 原始字节。R0 已完成的 278 个点中 268 个相同，第一处分歧为首窗 VAE 解码；随后为该窗校色和零起始帧索引 1–8。117 帧共有 45,058 个通道值相差 1，其余通道值相等。当前八阶段候选对冻结源参考在已覆盖区间逐点一致。源实现自身在两次运行间就能产生同一组差异，现有记录不足以确定具体卷积执行计划。恢复 GPU 后需在同一张卡、同一镜像和相同请求顺序下串行复验。

R1 两份原算法参考的全部 286 个点、121 帧编码前 RGB、121 帧 MP4 解码结果、媒体属性和 220 个音频包精确一致。可用这份完整参考继续验收八阶段候选。[源运行指纹与 RGB 比较](../../../../output_results/vsr_wan21_14b/eight-stages-20261129/source-to-source.json) · [R1 源成品媒体比较](../../../../output_results/vsr_wan21_14b/eight-stages-20261129/r1-source-media.json)

本机内核日志在 15:14:34 UTC 为八个 GPU PCI 地址分别记录了 Xid 79（GPU has fallen off the bus）。后续检查中宿主机仍无法取得任一卡的设备句柄。[内核事件](../../../../output_results/vsr_wan21_14b/eight-stages-20261129/xid79.log)

使用相同的项目依赖在独立 CPU 容器复跑当前代码的 Wan21 单测，29 项通过，2 项 CUDA 逐层卸载用例按条件跳过。[CPU 复验日志](../../../../output_results/vsr_wan21_14b/eight-stages-20261129/cpu-only-unit.log)
