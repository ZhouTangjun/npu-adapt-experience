---
type: Experience
kind: optimization
id: cosmos-predict/2.5-2b/atlas-900-a3-ascend-910c/inference/cpu-side/precomputed-embedding-skip-te-offload-reload
title: 仅缓存文本嵌入反而更慢；跳过未加载 TE 的 offload/reload 后 CP2 720p/35 V2W 513→500 s
summary: Predict2.5 的预计算文本嵌入加 SKIP_TEXT_ENCODER 只省了加载时间，但 VIDEO2World 的 offload/reload 仍对 meta 占位 TE 做搬运，净结果 516 s 反而慢于 513 s；在 two处 reload 判断加入 not SKIP_TEXT_ENCODER 后 500 s，输出逐位一致。
model: cosmos-predict
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: performance
status: verified
tags: [cosmos-predict2.5, text-embedding-cache, text-encoder, offload, reload, performance]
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

- 场景：Predict2.5-2B V2W 720p×93×35，2 die CP=2，minimal_a2a + Fused RoPE；文本条件固定。文本嵌入只依赖 prompt/negative 与固定编码器权重。
- 目标：避免每次启动加载约7B文本编码器。实测 CP2+FR 基线513 s；加缓存若不跳过整个 TE 生命周期，净收益消失甚至更慢。
- 文本编码前向本身很短，成本主要在加载和加载后的 offload/reload；缓存文件约205 MB（positive/negative各 `(1,512,100352)` BF16）。

## Analysis

- `COSMOS_NPU_TEXT_EMBEDDING_FILE` 读取预计算 positive/negative 后直接喂给 DiT；`COSMOS_NPU_SKIP_TEXT_ENCODER=1` 只跳过了 `init_weights` 加载，模型对象仍以 meta/空占位存在。
- `video2world.py` 的两处 `if self.offload_text_encoder and self.model.text_encoder is not None` 仍执行 offload/reload，把这些占位张量搬来搬去；因此只加预计算嵌入时总时间516 s，反比513 s基线更慢。
- 修复决策不是“任何缓存都能省加载”，而是缓存路径必须真正跳过没被使用的 TE 生命周期；输入必须与缓存完全匹配，没有自动 hash，缓存只对固定 prompt 安全。

## Change

- 在 `cosmos_predict2/_src/predict2/inference/video2world.py` 的 offload/reload 判断增加 `and not _skip_text_encoder_npu`（`COSMOS_NPU_SKIP_TEXT_ENCODER=1` 时为假），跳过空占位 TE 的移动。
- 预计算路径读取 `COSMOS_NPU_TEXT_EMBEDDING_FILE`，转 BF16 放当前设备并设置 negative embedding；缺 negative 时显式失败。保留默认在线计算路径。
- 720p 基线/实验同 CP2+FR、同权重/seed/步数，实验只加预计算嵌入与 skip TE；不改变模型结构。

## Verification

- CP2+FR 基线 **513 s**；仅预计算嵌入（未跳过 offload/reload）**516 s**，没有净收益；加 skip TE 生命周期后 **500 s**（−13 s，−2.5%）、s/it 12.20，exit 0并保存93帧。
- 与 CP2+FR 基线输出逐位一致（93/93帧、SSIM1.0、同 SHA `0fb01c9f…`）；因此该固定 prompt 条件下没有引入数值差异。
- 原始实测，`status: verified`；没有独立硬件复跑。

## Limits

- 只对固定 prompt/negative、同一编码器权重/dtype、重复运行有效；缓存没有自动内容校验，换 prompt/negative/权重必须重新生成（约205 MB/份），否则会静默用错条件。
- 只验证720p/35 V2W的CP2+FR路径及480p缓存生成/边界；其他模态、dtype、大小/训练未测。不会让单次全新 prompt 更快，也不减少采样 FLOPs。
- 此收益是跳过 TE offload/reload；并不等于所有 offload 都可跳过。若无 `SKIP_TEXT_ENCODER=1`，仍走原在线计算路径；不得把缓存与 FR/CP 的收益重复归因。
