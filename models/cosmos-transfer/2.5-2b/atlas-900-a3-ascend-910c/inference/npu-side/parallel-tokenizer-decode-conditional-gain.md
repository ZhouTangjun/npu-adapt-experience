---
type: Experience
kind: optimization
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/parallel-tokenizer-decode-conditional-gain
title: CP 下并行 tokenizer 分摊 VAE decode：4 die 720p/35 步 268→234 s，但 CP8 与 480p 可回退
summary: Cosmos-Transfer2.5-2B 在 CP 推理时各 rank 仍各自做全量 VAE decode；启用 --enable_parallel_tokenizer 让 Wan tokenizer 按空间网格并行后，4 die 720p/35 seg E2E 从 268→234 s、峰值 29.32→23.76 GiB/rank，质量同档；但 CP8 从 187→199 s、480p/35 几乎不变，是依赖档位的条件型优化。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: reproduced
tags: [cosmos-transfer2.5, parallel-tokenizer, vae-decode, context-parallel, latency, conditional]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 2/4/8 dies)
stack_os: unknown
stack_python: unknown
stack_cann: 8.5.1
stack_driver: 26.0.rc1
stack_torch: "2.7.1+cpu"
stack_torch_npu: "2.7.1.post11"
stack_framework: Transformers 4.51.3; Cosmos-Transfer2.5
updated: 2026-12-28
---

## Context

- 场景：Cosmos-Transfer2.5-2B 单视角 CP 推理，720p/35 步 seg、93 帧；已经验证 Ulysses CP 降低采样时间，但完整 E2E 仍包含 VAE decode/后处理。
- 在 CP 模式下，采样按 rank 切分，但 VAE tokenizer/decode 仍在每个 rank 全量做；4 die 时 CP=4 E2E 268 s 中生成 188 s、采样 151 s，decode/其它约 37 s，而加载约 80 s。目标是把 decode 的重复工作分摊，观察它是否值得。
- 约束：这是已有 `--enable_parallel_tokenizer` 开关在 NPU CP 上的适用性实测；不是训练优化，也不改变采样算法。

## Analysis

- CP 只拆 DiT 的注意力序列；Wan VAE tokenizer 的 encode/decode 仍在每 rank 重复，属于 Amdahl 意义下的非采样串行段。并行 tokenizer 用 `use_cp_wan`/`wan_cp_grid` 让 Wan VAE 在 CP 进程间分摊空间块（decode 工作分给各 rank，再汇集），因此会降低 decode 段，但增加进程/通信开销。
- 收益取决于 decode 占比：720p/35 的输出序列大、decode 较贵，4 die 分摊明显；480p decode 本来就小，开销抵消；CP8 的模型加载已占 E2E 约一半（81–100 s），且新增进程间同步/加载波动 ±10 s 会盖过 decode 节省，故不能无条件启用。
- 2 die 的 720p/35 纯 CP E2E 401 s，+tokenizer 约 397 s（几乎无差）；480p/4 CP2 99→78 s 虽显著，但仍慢于单 die 75 s（加载 46→70 s 的增量仍在），说明它是修正 CP 的 decode 放大，而不是让短任务翻盘。
- 本条只报 decode 并行带来的同配置差值；CP 的采样收益已在 CP 条目录，不重复归因。

## Change

- 在 CP 启动命令中启用上游已有开关 `--enable_parallel_tokenizer`，并让 `use_cp_wan`/`wan_cp_grid` 跟随 CP 配置传给 pipeline（`cosmos_transfer2/inference.py` 的既有接线），使用 Wan VAE 的 CP tokenizer 分摊 encode/decode。
- 按档位选择：4 die 720p/35 seg 开启；2 die 720p/35 几乎无益、480p 短任务/8 die 不建议仅凭此开关提升；8 die 仍以纯 CP 的 187 s 为佳（+tok 为 199 s）。
- 保持模型权重、步数、seed、控制输入与采样代码不变，只比较同一 CP 档位加/不加 tokenizer 的 E2E 与质量。

## Verification

- **4 die 720p/35 seg（CP4）**：E2E **268→234 s**（1.15×，省约 34 s）；生成 169 s（采样 151 s + 其它约 18 s）；峰值 allocated **29.32→23.76 GiB/rank**。这是本条主要正向结果。
- **4 die 480p/35 seg**：124→122 s（约 1.02×，视为无实质收益）；峰值约 20.30→17.75 GiB/rank。
- **2 die 720p/35 seg**：401→约 397 s（几乎无差）；2 die 480p/4 depth：99→78 s（decode 段大幅下降，但仍慢于单 die 75 s）。
- **8 die 720p/35 seg**：纯 CP 187 s；加 tokenizer 199 s（回退约 12 s；8 rank 加载波动 ±10 s，且加载占 E2E 43–50%），不能宣传 8 die 的 tok 收益。8 die 480p/35 +tok 122 s，与 CP4+tok 相同（无 E2E 收益）。
- **distilled Edge 720p/4**：100→96 s（1.04×，很小），peak 42.12→34.34 GiB；质量 F1 0.870 vs 0.871、sharp 158.8 vs 158.0、consistency 0.869 vs 0.873。
- **正确性回归**：4 die 720p/35 +tok vs 单 die 输出 PSNR **32.67 dB / SSIM .9610**，sharp 203.6 vs 201.3、F1 .123 vs .115、cons .445 vs .447（同档）；8 die+tok vs 单 die PSNR 30.31/.9523（比无 tok 的33.43/.9667 略低，但代理指标同档）；distilled 720/4 +tok vs 单 die PSNR 34.73/.9709。未做逐位一致/GPU 参考对齐。
- 证据为同一单 die/CP 档位的日志与多帧比较（原始贡献者实测）；状态用 `reproduced`：结果在列出的档位已复现，但收益高度依赖配置，不能推广为所有并行度。

## Limits

- 只在 Ascend 910_9392 单机 2/4/8 die、单视角、BF16、列出的 720p/35、480p/35、480p/4、distilled 720/4 配置验证；其他分辨率、帧数、步数、模型模态/训练未测。
- 优化是条件型的：CP8 回退、480p/35 无收益、短任务仍不如单 die；生产选择必须按 die 数/任务长度重新测。它减少的是 VAE decode 的重复工作，不提高 DiT attention 吞吐，也不减少加载时间。
- `--enable_parallel_tokenizer` 与 CP 拓扑（`wan_cp_grid`）需匹配；非 CP 单 die、其他 tokenizer/VAE 或不同版本可能无此语义。8 die 的数字受加载波动影响，不能与 CP8 纯 CP 的 187 s 混为一个配置。
- 质量用相对单 die 的 PSNR/SSIM/代理指标验证，不是与 GPU 官方参考的精度对齐；未做缓存或 fused-infer 的联合收益归因。
