---
type: Experience
kind: optimization
id: cosmos-predict/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/fused-rope-npu-rotary-mul
title: BF16 RoPE 改走 npu_rotary_mul：CP2 720p/35 步 V2W 总耗时 544→513 s，输出逐位一致
summary: Cosmos-Predict2.5-2B 的 TE RoPE shim 默认用逐元素 torch 运算；将 BF16 bshd 的 RoPE 显式切到 torch_npu.npu_rotary_mul 后，CP2 720p/35 步 V2W 从 544→513 s（−5.7%），480p/4 步 V2W 从 6.27→6.04 s/it，两组输出均与基线 93/93 帧相同。
model: cosmos-predict
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: operator
status: verified
tags: [cosmos-predict2.5, fused-rope, npu-rotary-mul, bf16, operator, performance]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 1/2 dies)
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

- 场景：Cosmos-Predict2.5-2B 单视角 Video2World，BF16，`bshd` 张量；实测配置为 480p×93 帧×4 步单 die（CP1）与 720p（704×1280）×93 帧×35 步 2 die CP2。两组 baseline 都使用纯 torch RoPE，其余模型/权重/seed/步数不变。
- `npu_compat` 的 TransformerEngine RoPE shim 在 NPU 上替代了不存在的 `te.pytorch.apply_rotary_pos_emb`。默认路径先做 fp32 半切旋转再 cast 回输入 dtype，功能正确但每层有多次逐元素运算；在 Predict 的 DiT blocks 中频繁执行。
- 目标：使用 NPU 现成的融合旋转算子，在保持输出一致的前提下降低 RoPE 的开销；不改变旋转数学、不使用低精度近似。

## Analysis

- 上游调用形态是 `apply_rotary_pos_emb(q, rope_emb, tensor_format="bshd", fused=True)`；`rope_emb` 为 fp32、两半角度相同，对应 half-split RoPE。
- shim 提供三档：默认 `COSMOS_NPU_FUSED_ROPE=0` 走纯 torch；`=1` 仅在输入 fp32 时启用 `torch_npu.npu_rotary_mul`；`=2` 才允许把 cos/sin 降到 BF16/FP16 后调用融合算子。本条的实测是 BF16 模型配 `=2`，因此必须显式选择，不能把 `=2` 当默认行为。
- 融合算子要求 `tensor_format=="bshd"`（`sbhd`未测）；若调用失败或出现异常，shim 捕获异常并回退纯 torch 路径，保证不会因算子不可用直接中断。
- 精确性需要分两层看：在独立算子对照中，BF16 强制融合路径相对 fp32 参考的最大差约 0.031（舍入量级，shim 文档记录）；但在本条两组真实模型的固定输入测试中，最终 93 帧视频与默认纯 torch 基线逐位相同。因此结论限定为这两组配置的端到端一致性，不外推为所有输入严格等价。

## Change

- 在 `npu_compat/shims/transformer_engine/pytorch/attention/rope.py` 的 `apply_rotary_pos_emb` 实现融合分派：读取 `COSMOS_NPU_FUSED_ROPE`，仅在 `tensor_format=="bshd"` 且模式允许对应输入 dtype 时，调用 `torch_npu.npu_rotary_mul(t, cos, sin)`。
- 给 `npu_rotary_mul` 准备可广播的 cos/sin（按 B 扩展），保留调用方给定的 `tensor_format` 语义；模式 `=2` 时把 cos/sin 降到输入 dtype（本条为 BF16）；模式 `=0` 或 dtype/format 不满足时不启用；融合调用异常回退 `_torch_half_rope`。
- 启动配置增加 `COSMOS_NPU_FUSED_ROPE=2`；不改权重、seed、attention backend 或采样流程。480p 基线为单 die/torch backend；720p 的基线与实验均为 CP2/minimal_a2a，因此该比较只归因 RoPE。

## Verification

- **480p×93 帧×4 步 V2W（单 die，torch）**：baseline s/it **6.27**、总耗时约 92 s；`FUSED_ROPE=2` 后 **6.04 s/it**（−3.7%）、总耗时约 91 s。E2E 仅差约 1 s，属墙钟波动；可复验的收益是迭代计时/采样段。
- **720p×93 帧×35 步 V2W（2 die，CP2/minimal_a2a）**：CP2 baseline 总 **544 s**、s/it **12.58**；加 FUSED_ROPE 后总 **513 s**（−31 s，−5.7%）、s/it **12.18**（36 次迭代）。两轮均在约 7 分钟采样后正常保存视频。
- **正确性**：480p FUSED_ROPE vs baseline 的 93 帧 `frames_identical=93`、`max_abs_diff=0`、PSNR∞、SSIM=1、SHA256相同；720p CP2 的 FUSED_ROPE vs CP2 baseline 同样 93/93帧、max_abs_diff=0、SSIM=1、SHA256相同（原始比较 JSON 记录）。不是靠单张目视判断。
- 证据来自原始贡献者的单机实测、日志 s/it 与逐帧比较；没有独立第二台复跑。

## Limits

- 仅在 Cosmos-Predict2.5-2B BF16、`bshd`、上述 480p/4 单 die 与 720p/35 CP2 配置验证；FP16、fp32、`sbhd`、其他分辨率/步数/模型变体、训练未测。`COSMOS_NPU_FUSED_ROPE=2` 是 opt-in，不保证默认安全。
- 算子层 vs fp32 参考的 max_abs_diff≈0.031 属 BF16 舍入；虽然两组端到端输出逐位一致，不能据此保证任意 seed/形状都 bit-exact，也不能声称与 GPU/官方参考数值对齐。
- E2E 受加载/保存波动约 ±10 s 影响；480p 总耗时只差约1 s，不能单独当收益证据。720p 的 544→513 s 是 CP2 内相对比较，**不包含**第二个 die 带来的基线下降；不把它写成单 die 优化。
- 只有 `tensor_format=="bshd"` 走融合，其他格式或调用异常会退回纯 torch，性能收益不成立；没有提供自定义 NPU kernel，也没有改变 RoPE 的数学定义。
