---
type: Experience
kind: optimization
id: cosmos-predict/2.5-2b/atlas-900-a3-ascend-910c/inference/cpu-side/skip-text-encoder-reload-after-online-embedding
title: 在线算出嵌入后跳过无用的 TE reload：任意 prompt 511→493 s，输出逐位一致
summary: Predict2.5 在线文本嵌入路径在采样后仍会把文本编码器搬回设备；配合 COSMOS_NPU_TE_RELOAD_EMPTY_CACHE=1 清allocator，并把empty_cache移到reload判断外再设COSMOS_NPU_SKIP_TE_RELOAD=1，可跳过无用的reload，720p/35 V2W从511→493 s、输出与511 s结果同SHA。
model: cosmos-predict
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: performance
status: verified
tags: [cosmos-predict2.5, text-encoder, skip-reload, arbitrary-prompt, empty-cache, performance]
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

- 场景：Predict2.5-2B 720p×93×35 V2W，CP2+FR+fused_infer+fusedRMSNorm，**任意 prompt** 在线计算正/负嵌入，不使用预计算嵌入文件。
- 采样结束后上游无条件把 text encoder 从CPU/offload重新搬回设备，约511 s配置中 post 段仍含 reload；这一步对继续采样/保存/护栏不必要。
- 目标：在保持结果逐位一致下，跳过采样后的TE reload，并确保allocator清理仍生效。

## Analysis

- 此前 `COSMOS_NPU_SKIP_TE_RELOAD=1` 曾反而到550 s/51 s post：原因是 `empty_cache()` 写在reload分支内部，跳过reload时也跳过清理，allocator reserved仍大。
- 将 `COSMOS_NPU_TE_RELOAD_EMPTY_CACHE=1` 的 `empty_cache()` 移到reload判断之外，让“skip也先清缓存”；此时reload本身不执行，reserved由约15.54GB，post/保存仅约3s。
- 该优化只对在线嵌入的任意 prompt路径有价值；若已有预计算嵌入且跳过整个text encoder，则TE根本不加载，不需要reload。不要重复计算缓存路径收益。

## Change

- `video2world.py` 增加 `COSMOS_NPU_SKIP_TE_RELOAD=1` 时跳过采样后的text encoder reload；同时把empty_cache逻辑移到reload条件之外，确保skip时仍释放allocator缓存。
- 与 `COSMOS_NPU_TE_RELOAD_EMPTY_CACHE=1` 联用；常规默认关闭。输入/权重/seed/步数与511 s基线一致，仅改变post生命周期。
- 保持 online embed 计算与生成逻辑不变；未修改 tokenizer 模型或模型输出。

## Verification

- te4（正常两次TE调用+empty_cache）**511 s**；te6（te4+fused RMSNorm+empty_cache+skip reload）**493 s**，s/it **11.47**，36次迭代。
- 输出与 te5 基线逐位一致：**同 SHA `a3a68144…`、93/93帧**；te5（普通reload+fusedRMSNorm）约510 s。te4→te6 的收益主要是跳过reload，约18 s。
- 无empty_cache时单独skip曾550 s/51 s post，故“直接只打开skip”不是有效推荐；本条明确要求clean cache。
- 原始贡献者单机2die BF16实测；未独立复跑。

## Limits

- 仅CP2+FR+fused_infer+fusedRMSNorm、720p/35 V2W、在线任意prompt路径验证；其他并行/分辨率、预计算嵌入路径、训练未测。
- 需要同时启用empty_cache；只开 `SKIP_TE_RELOAD` 会重现allocator post stall。`empty_cache`本身的独立收益属于另一条，本条只报组合后额外跳过reload。
- 跳过reload可能导致之后依赖已reload文本编码器的操作不可用；本流程在post仅保存/护栏，未测试复用该进程继续调用TE的场景。输入/权重/seed/步数相同才有逐位一致证据。
