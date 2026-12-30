---
type: Experience
kind: optimization
id: cosmos-predict/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/empty-cache-before-text-encoder-reload
title: 采样后 TE reload 从 34 s 降到 6–8 s：先 empty_cache 清 allocator 缓存
summary: Predict2.5 在线文本嵌入路径在采样后把约14GB文本编码器搬回设备，reload 有时需34 s；日志显示 allocated 5.77GB、reserved 43.48GB，先 torch.cuda.empty_cache() 后降到 reserved18.44GB、reload 6–8 s，并让任意prompt搭配后续优化从约537降到511 s。
model: cosmos-predict
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: verified
tags: [cosmos-predict2.5, empty-cache, allocator, text-encoder-reload, latency]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 2 dies)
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

- 场景：Predict2.5-2B 720p×93×35 V2W，CP=2、Fused RoPE、fused_infer；使用在线文本嵌入（任意 prompt），采样后上游把 offload 的约14 GB文本编码器重新搬回设备用于后续流程。
- 实测 reload 时段从34 s到51 s不等，总耗时不同批次为537/511/520 s；显存打点显示 allocated 5.77 GB但 reserved 43.48 GB，采样结束后执行TE搬迁突然变慢。
- 目标：查明 post 段 stall 是host内存还是NPU allocator并给出可复验的规避。

## Analysis

- 打点 `before TE reload: allocated=5.77 GB reserved=43.48 GB`，执行 reload 后 `allocated=13.54 GB reserved=18.44 GB`。reserved远大于allocated说明大量已释放的allocator缓存仍被占用；此时申请约14GB大块需要分配器腾挪/重分配，造成34 s级延迟。
- 不是host内存压力（2TB主机约1.7TB空闲）；也不是模型变慢。采样本身约438 s不变，差别在post阶段。
- 在 reload 前调用 `torch.cuda.empty_cache()`（由transfer_to_npu映射到NPU）释放未用缓存块，避免大块分配在碎片化池里腾挪；它不改变张量数值，只改变allocator缓存状态。

## Change

- 在 `video2world.py` 的文本编码器reload前，当 `COSMOS_NPU_TE_RELOAD_EMPTY_CACHE=1` 时调用 `torch.cuda.empty_cache()`；随后执行原有 reload 逻辑。
- 后续不跳过reload的版本（te4）只加此开关，保持权重/seed/步数、CP2+FR+fused_infer与正常两次TE调用。
- 默认环境变量关闭；不改变模型、编码缓存内容或采样算法。

## Verification

- 在线文本嵌入路径（任意 prompt）：无 `empty_cache` 的 te2 537 s；加 cache 的 te3 520 s（batch TE）；继续用正常两次 TE 调用的 te4 **511 s**，reload实测从约34 s降至6–8 s。
- 打点 reserved **43.48→18.44 GB**（allocated 5.77→13.54 GB，reload 后），与更快申请大块一致。
- 后续 te5（te4+fusedRMSNorm）约510 s，te6（加skip reload）493 s；本条的独立改动只是reload前清allocator缓存，输出与对照保持一致（后续te4/te6比较有同SHA）。
- 原始贡献者单机2die、BF16实测；无独立硬件复跑。

## Limits

- 只在 Ascend 910_9392/CANN8.5.0/torch_npu2.7.1.post11、CP2+FR+fused_infer 的720p/35 V2W与在线文本嵌入路径验证；其他offload模式/模型/配置未测。
- empty_cache会丢弃可复用缓存，后续若马上需要大量小块分配可能重新申请；本条只测该采样后reload时序，不能当作通用“每次调用都更快”。收益依赖reserved/allocated比例与分配块尺寸。
- 只验证了post阶段的allocator行为；未证明对所有显存形状/片段都有效，也没有把此收益与fusedRMSNorm或skip reload的独立收益重复计算。
