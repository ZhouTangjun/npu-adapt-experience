---
type: Experience
kind: optimization
id: cosmos-predict/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/fused-rmsnorm-npu-rms-norm
title: TE RMSNorm 融合为 npu_rms_norm：CP2 720p/35 步 V2W 497→488 s
summary: Cosmos-Predict2.5-2B 的 TransformerEngine RMSNorm shim 默认做 fp32 逐元素 pow/mean/rsqrt；显式启用 COSMOS_NPU_FUSED_RMSNORM=1 后改用 torch_npu.npu_rms_norm，CP2 720p/35 步 V2W 从 497→488 s、s/it 11.87→11.50，输出对 497 s 基线 PSNR 40.80 dB/SSIM .979。
model: cosmos-predict
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: operator
status: verified
tags: [cosmos-predict2.5, fused-rmsnorm, npu-rms-norm, transformer-engine, operator]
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

- 场景：Cosmos-Predict2.5-2B 单视角 V2W，720p×93 帧×35 步，2 die CP=2、minimal_a2a，BF16。基线已经是 CP2+Fused RoPE+fused_infer_attention+预计算嵌入+skip TE，E2E 497 s。
- `transformer_engine` 在 NPU 上 missing，适配层用纯 torch shim；其 `RMSNorm` 作用在 DiT 的 q_norm/k_norm 大张量及 t_embedding_norm 上。默认实现做 fp32 cast、pow、mean、rsqrt、乘以 weight 多个逐元素 kernel，是除 attention 外可融合的一段。
- 目标：用 NPU 原生 RMSNorm 替换这段数值等价的逐元素组合，不改变 attention/权重/采样。

## Analysis

- shim 的 `RMSNorm.forward` 当前是 `x.float() → pow(2) → mean → rsqrt → * weight`，保持 `weight` 和 `_extra_state` 状态字典。原生接口 `torch_npu.npu_rms_norm(x, weight, eps)` 返回归一化结果；使用同一 eps 和 weight，避免改变数学定义。
- 因为是 operator 替换，需做数值回归和整模型代理验证：NPU fused 路径可能与逐元素/舍入顺序不同，不能宣称 bit-exact。
- 原 TE 算子不可用，fused 是 shim 内部的可选优化；异常或未启用的环境仍应走纯 torch，默认行为不被强制改变。

## Change

- 在 `npu_compat/shims/transformer_engine/pytorch/__init__.py` 的 `RMSNorm.forward`：`COSMOS_NPU_FUSED_RMSNORM=1` 时调用 `torch_npu.npu_rms_norm(x, weight, eps)[0]`；否则保留纯 torch 实现。
- 保持输入/输出 dtype、weight、eps 与 `_extra_state` 行为；不修改模型定义或上游层数。
- 基准同配置只加该环境开关；`COSMOS_NPU_FUSED_RMSNORM` 需显式设置。

## Verification

- **同配置 720p/35 V2W（CP2+FR+fused_infer+嵌入+skip TE）**：基线 497 s、s/it **11.87**；fused RMSNorm 后 **488 s**、s/it **11.50**（−3.1%），正常保存 93 帧。
- **正确性**：与 497 s 基线输出 93 帧比对，PSNR **40.80 dB / SSIM .979 / mean_abs_diff 1.32**；不是逐位一致，属于可接受的数值差异档；未做 GPU 官方参考对齐。
- 单机单卡2die、BF16、真实 NPU 执行；原始贡献者实测，未做第二硬件复跑。

## Limits

- 只验证 Ascend 910_9392 单视角 BF16、720p/35 V2W 的 CP2 组合；其他分辨率/步数/模型变体、fp32、训练未测。E2E 有约 ±10 s 波动，488 与 497 的3%收益应结合 s/it 与实测批次看。
- 原生算子可能改变数值舍入，PSNR/SSIM 为相对单机基线，不是无误差保证；输出差异没有被证明对所有 seed 可忽略。
- 这是 operator shim 的可选融合，不代表 TransformerEngine 安装在 NPU 上；未启用或异常时仍回退纯 torch，性能收益只对启用路径成立；不重复归因于 CP/Norm 之外的其他优化。
