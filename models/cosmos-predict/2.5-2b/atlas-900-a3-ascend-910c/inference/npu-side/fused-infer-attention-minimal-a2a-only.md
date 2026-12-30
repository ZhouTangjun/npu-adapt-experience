---
type: Experience
kind: optimization
id: cosmos-predict/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/fused-infer-attention-minimal-a2a-only
title: fused_infer_attention 只对 minimal_a2a 生效：torch 后端“无收益”是测错路径，CP2 500→497 s
summary: Cosmos-Predict2.5-2B 的 COSMOS_NPU_FUSED_INFER_ATTN 补丁挂在 networks/attention.py，torch 后端的 torch_attention_op 绕过它，早期“无收益”是死代码；minimal_a2a CP2 才经过该入口，测到 s/it 12.20→11.87、总耗时 500→497 s，PSNR 42.07 dB/SSIM .980。
model: cosmos-predict
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: operator
status: reproduced
tags: [cosmos-predict2.5, fused-infer-attention, minimal-a2a, torch-npu, measurement-correction]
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

- Cosmos-Predict2.5-2B，720p×93 帧×35 步 V2W，BF16，CP=2（`minimal_a2a`），基线已含 Fused RoPE、预计算文本嵌入并跳过 TE 重载，总耗时 500 s。
- 目标是在 `networks/attention.py` 的注意力入口使用现成 `torch_npu.npu_fused_infer_attention_score` 快路径。
- 早期在单 die `torch` 后端测得“6.25 vs6.26 s/it 无收益”并删除了补丁；后来发现 torch 后端走 `torch_attention_op`/`F.scaled_dot_product_attention`，根本不经过这个入口，因此那次测量是无效应答。

## Analysis

- CP=2 必须使用 `minimal_a2a`，其 `MinimalA2AAttnOp` 会调用 `attention()`；同一补丁在 torch 单 die 路径不会生效。把“同一开关没效果”归因为 fused_infer 在模型里没收益是测错调用路径。
- 算子微基准（S=37440,H=16,D=128，BF16）：torch SDPA 约160.8 TFLOPS，`npu_fused_infer_attention_score` BNSD 约171.0 TFLOPS（独立三次约171–172）；CP2 每 rank 形状换算类似。它是可用 API 中较快的入口，但不代表已接近理论峰值。
- 需要保留原 SDPA 作为回退；融合 operator 的舍入不同，不保证逐位一致。此前“单 die + torch 无收益”不是无效，而是不能否定 CP/minimal_a2a 路径。

## Change

- 在 `cosmos_predict2/_src/predict2/networks/attention.py` 的 `attention()` 增加 env 门控 `COSMOS_NPU_FUSED_INFER_ATTN=1`：BF16/满足布局时优先调用 `torch_npu.npu_fused_infer_attention_score`，参数含 `num_heads`、`scale=D**-0.5`、BNSD；异常/torch 路径回退原 SDPA。
- 只在 `minimal_a2a` 的 CP2 配置启用，保持权重、seed、步数、控制输入、Fused RoPE 和嵌入路径两侧相同。
- 不改 DiT 的 attention 数学定义，不把它当作已验证的 torch 后端单 die 优化。

## Verification

- **CP2+FR+嵌入+skip TE，720p/35 V2W**：加 fused_infer 前 500 s、s/it 12.20；后 **497 s**、s/it **11.87**（采样约 −2.7%）。E2E 波动约 ±10 s，3 s 的净 E2E 收益未定论，主要报采样指标。
- **质量**：与 500 s 基线 93 帧比对 PSNR **42.07 dB / SSIM .980 / mean_abs_diff 1.29**，非逐位一致，差异与 CP 自身级差不冲突。
- 算子微基准约171 vs SDPA160.8 TFLOPS；预测结果在真实 CP2 路径生效。原始贡献者单机实测，未独立复跑，状态 `reproduced`。

## Limits

- 仅 CP2/minimal_a2a + BF16/720p/35 V2W、CANN8.5.0+torch_npu2.7.1.post11 验证；单 die torch 后端不经过此补丁，不能据此宣称那里有收益或没有。
- 只测了 fused_infer BNSD；其他布局/API、其他并行度、训练、其他模型变体未验证。异常回退存在但未逐项验证全部错误路径。
- E2E 噪声大于3 s差值，不能宣传确定墙钟加速；PSNR/SSIM 是相对同主机基线，不是 GPU 官方参考或 bit-exact。
