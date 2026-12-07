# Wan2.1 VSR 基础组件复用调整

日期：2026-11-26。依据本轮审查及“模型结构外多复用已有基础组件”的要求。

## 实现边界

- `parallel_state.py`、`GPUWorker`、`protocol.py`、`retrieve_video_progress` 恢复至基准 `611b9b427`；不增加 VSR 通信后端或公共响应字段。`server_args.py` 的模型专属默认值分支也已撤回。
- 删除迁入的 `act_offload.py`、`block_offload.py`。自定义 DiT 裁掉训练 checkpoint、activation replay/backward 和 GAN feature tap，保留逐帧条件、STA、dense attention 及推理 FFN 分块。
- DiT 通过 `OffloadableDiTMixin` 接入已有 `LayerwiseOffloadManager`。从 CPU 权重初始化，仅将 block 以外的模块和顶层参数放入 GPU；进入 VAE decode 前及请求清理时调用 `release_all()`。
- 使用已有 `dit_layerwise_offload`、`dit_offload_prefetch_size`、`pin_cpu_memory` 参数。Python facade/专用 CLI 默认逐层卸载、prefetch=1；旧 `dit_offload`、`offload_slots` 不再作为新 pipeline 配置。这里的 prefetch 沿框架语义，不能与源 slots 数值直接互换。
- VAE 的跨窗口因果 cache、每 tile cache 及其 park/load 保留。权重卸载不能代替这些未注册为模型 buffer 的流式状态，也不能在窗口间清空它们。
- 任务提交、查询、百分比进度、下载和回调沿已有协议。模型详情保存在任务记录和输出旁 `.json`；公共 GET/回调不添加 `restoration`、`input_sha256`。原 A04 的 HTTP 阶段/窗口详情透出不再属于本次接口契约，详情仍写入进度文件。
- 本次文档迁入 `docs_always/add_new_mode/add_vsr/wan21_14b/`；保留旧结果作为历史证据，并修正镜像构建路径及结果相对链接。

## 验证

验证环境：现有开发容器 `vsr-wan21-14b-gpu1`，宿主 GPU1（L40S），torch 2.11.0+cu128、diffusers 0.36.0。沿用框架默认 NCCL；不修改其他服务。

单元及接口回归：55 项通过，包含 Wan21 请求/窗口/失败清理、旧 VSR HTTP/参数和 VideoEdit 请求审计。新增小型真实 Wan21 CUDA 测试覆盖 prefetch=1/2、逐帧 timestep、图像/文本条件、FFN 分块、连续执行及 block 异常后清理重试；相对 GPU 常驻权重输出零误差。

真实 R0 HTTP 生命周期：15 项全部通过，含健康检查、参数拒绝、坏路径、重复 ID、下载失败/超时、忙碌、取消、推理超时、下一请求恢复、成功下载、本地存储 mock 成功/失败、回调成功及失败隔离。结果：`output_results/vsr_wan21_14b/component-reuse-http-r0-check/results.json`。成功请求的尺寸/帧数/音轨通过实际 MP4 检查，模型详情从输出旁 JSON 读取；公共 GET/回调保持原协议。此项使用 320×576/33 帧，不能替代完整 2K 验收。

运行命令（容器内仓库根目录）：

```sh
python -m pytest \
  python/sglang/multimodal_gen/test/unit/test_wan21_vsr.py \
  test/registered/multimodal_gen/vsr/test_server_api.py \
  test/registered/multimodal_gen/vsr/test_request_parameters.py \
  python/sglang/multimodal_gen/test/unit/test_videoedit_request_audit.py -q

python python/sglang/multimodal_gen/runtime/wan21_vsr/verify_suite.py \
  native --decode decode --cases smoke,full \
  --output /output/component-reuse-r1
```

GPU1 首次验证：小尺寸 33 帧完成，70 个采集事件与源参考零误差一致。完整 R1 已写出 117 帧，在第 5 窗口编码时 OOM；报错记录同卡其他服务进程占用 14.05 GiB（测试开始时约 1 GiB），本 worker 占用 29.26 GiB，余量约 912 MiB，申请 3.96 GiB 失败。该次不计完整通过。已完成的 251 个共同事件与对应完整源参考一致，见 `output_results/vsr_wan21_14b/component-reuse-r1/partial-comparison.json`。

完整 R1 转至 GPU3 重试，保留 GPU1 原失败记录；不改变尺寸、帧数、解码模式或通信后端。2026-11-25 的 Gloo/源卸载器结果不能作为当前实现验收。

`source_manifest.json` 保留迁移来源快照的哈希，包含已裁掉的源文件；它不是当前交付文件清单。参考验证器仍使用源程序的 `--dit_offload block`，不将源命令误改为 SGLang 参数。
