---
type: Experience
kind: optimization
id: cosmos-predict/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/multiview-per-view-vae-encode-decode
title: 七视角一次性 VAE encode 单die OOM：逐视角 encode/decode 再 cat，480p 峰值降到 45 GB
summary: Predict2.5-2B auto/multiview 7视角在单die上一次把7路都送进VAE encode，720p申请21.95GiB OOM、480p仍申请9.06GiB OOM；在cp_size=1且n_views>1时逐视角encode/decode后cat，数学等价，480p7×29帧4步通过，峰值45.0GB、172s、203帧。
model: cosmos-predict
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: verified
tags: [cosmos-predict2.5, multiview, vae, encode-decode, memory, oom]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 1 die)
stack_os: unknown
stack_python: 3.11.14
stack_cann: 8.5.0
stack_driver: 26.0.rc1
stack_torch: "2.7.1+cpu"
stack_torch_npu: "2.7.1.post11"
stack_framework: Transformers 4.51.3; Diffusers 0.39.0; Cosmos-Predict2.5
updated: 2026-12-28
---

## Context

- 场景：Cosmos-Predict2.5-2B `auto/multiview` 7视角、29帧/视角（总203帧）；单die 64GB、CP=1。模型官方要求至少8张80GB卡；目标是在受限单die上降低 VAE encode/decode 峰值，先跑通480p。
- OOM：720p×7视角 VAE encode 时 `Tried to allocate 21.95 GiB`，已分配约50.5GiB；降到480p仍 `Tried to allocate 9.06 GiB`，已分配51.09GiB。说明不是DiT权重而是VAE一次处理整批7视角超出容量。
- 任务：只改 encode/decode 执行方式，保留相同VAE权重、帧数/视角、输出拼接与时间关系；480p为非官方训练分辨率，只作为单die可运行验证。

## Analysis

- 上游对 `[V frames...]` 的7视角一次 `super().encode(whole_batch)`，VAE的3D卷积激活随 batch×views×frames×空间一起增长，单die峰值过64GB。
- 该模型是逐视角条件、最终沿views维 `cat`；编码/解码对每个视角独立做、再按原顺序 cat，与批量做数学等价（没有跨视角VAE注意力）。限制 `cp_size==1 and n_views>1`：CP>1时分布式切分逻辑不同，不能套用。
- 逐视角会串行多次调用，降低峰值但可能增加调度开销；此条目标是内存可运行，不声称比全batch更快，且仍只有480p，720p单die未解决。

## Change

- 在 `predict2_multiview/models/multiview_vid2vid_model_rectified_flow.py` 的 `encode`/`decode`：当 `cp_size == 1 and n_views > 1` 时拆出每个视角，各自调用父类 `encode`/`decode`，再沿视图维 `cat`；其他情形保持原批处理路径。
- 保持原张量dtype/视角顺序/VAE参数和输出形状；不改CFG/训练权重。运行通过 `COSMOS_NPU_EXP_OVERRIDES="model.config.resolution='480p'"` 选480p、`--context-parallel-size 1`。
- 依赖同批次修复：CP=1组None fallback、多视角attention backend透传、decord真实解码；这些不在本条重复归因。

## Verification

- 修前：单die720p×7视角×29帧4步 OOM；降480p仍 OOM（申请9.06GiB，已分配51.09GiB），无法完成。
- 修后：auto/multiview 480p×7视角×29帧、4步 **exit0、172 s**（约26.85 s/it）、`npu-smi`峰值 **45,025 MB**、输出 **203帧/480×832/30fps**，抽帧结构合理。
- 数值等价性有架构依据（逐视角VAE与batch独立）；未做与“无OOM的全batch480p”数值对照（该基线OOM，无法跑），故不用PSNR/bit-exact假称验证。原始贡献者实测。

## Limits

- 只验证单die CP=1、auto/multiview 480p、4步、4 GPU requirement之外的非官方分辨率；720p单die仍OOM，多卡CP/更高分辨率未测。480p只是能跑通，不是画质/质量结论。
- 逐视角是串行处理，峰值换时间，不保证比原批处理快；框架内存还会受其他进程影响，45 GB不是全局上界。
- cp_size>1、n_views=1、其他变体/训练不触发或未验证；不能把这条视作完整VAE CP优化，也不包含其他并行/缓存收益。代码依赖未裁剪路径注意保持视角顺序与cat轴。
