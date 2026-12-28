---
type: Experience
kind: fix
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/attention-backend-not-forwarded-transformer-engine
title: I2V 交叉注意力未透传 backend，默认 TransformerEngine 在 NPU 网络构建时失败
summary: 单视角 image-context 实验里 I2VCrossAttentionFull 构造未传 backend，缺省 transformer_engine 在 NPU 上不可用；补 backend=backend 并把注意力后端切到 torch SDPA，同时为硬 import 的 TE 基础算子提供等价 shim 后，四模态单视角推理跑通。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: operator
status: verified
tags: [cosmos-transfer2.5, transformer-engine, sdpa, attention-backend, npu, compatibility]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 1 die)
stack_os: unknown
stack_python: unknown
stack_cann: 8.5.1
stack_driver: 26.0.rc1
stack_torch: "2.7.1+cpu"
stack_torch_npu: "2.7.1.post11"
stack_framework: Transformers 4.51.3; Cosmos-Transfer2.5
updated: 2026-12-27
---

## Context

- 场景：Cosmos-Transfer2.5-2B 单视角推理，默认 image-context 配置构建 DiT 与 I2V 交叉注意力时在 NPU 上报错：`RuntimeError: transformer_engine DotProductAttention 在 NPU 上不可用`。
- 环境：Ascend 910_9392 单 die，CANN 8.5.1，torch 2.7.1+cpu、torch_npu 2.7.1.post11、Transformers 4.51.3；上游无 TransformerEngine（TE）的 NPU 实现。
- 目标：在保持上游 attention 数值语义的前提下，选一条 NPU 实际可执行的后端并补齐模块级硬 import。

## Analysis

- 触发分支：默认单视角 image-context 实验走 `I2VCrossAttentionFull`；其构造调用没有传 `backend`，因此该实例回落默认值 `transformer_engine`，而不是全局配置所选的后端。
- 这条链路上游同时硬 import `transformer_engine`（模块加载不止一处），其中 `te.pytorch.RMSNorm` 与 `apply_rotary_pos_emb` 为各 attention 后端共用；只改后端开关无法绕过模块级 import。
- `minimal_a2a` 在 NPU 上会进入 `sdpa_kernel(EFFICIENT_ATTENTION)` 分支且未验证。因此适配层默认显式注入 `atten_backend='torch'` 使用纯 SDPA，并用最小 TE shim 顶替硬 import 的基础算子，而不是声称 TE 在 NPU 可用。

## Change

- 一行上游接线修复：在 `cosmos_transfer2/_src/transfer2/networks/minimal_v4_lvg_dit_control_vace.py` 的 `I2VCrossAttentionFull(...)` 构造中传入 `backend=backend`（约 :172），让 image-context 分支真正遵循全局所选后端。
- `npu_compat.bootstrap` 在 NPU 模式下把 Hydra 覆盖项 `atten_backend='torch'`（通过 `COSMOS_NPU_ATTEN_BACKEND`）注入；真实 TE 缺失时由 `npu_compat/shims/transformer_engine` 提供最小 `te.pytorch.RMSNorm`、`apply_rotary_pos_emb`、distributed/module/optimizer 桩，真实包存在时不遮蔽。
- `npu_compat.enable()` 先通过 `torch_npu.contrib.transfer_to_npu` 接管 `.cuda()`/`device="cuda"` 等设备调用；shim 只提供单视角推理用到的语义，未知调用显式报错而非静默。

## Verification

- 报错对照：未传 `backend` 时构造走到 TE 并在 NPU 上报 `RuntimeError: transformer_engine DotProductAttention 在 NPU 上不可用`；补 `backend=backend` 且配置 `torch` 后网络构建通过。
- 数值 self-test（真实 NPU）：TE shim 的 RMSNorm 与仓库实现 `max_abs_diff=0.0`，state_dict 含 `weight` + `_extra_state`；RoPE 与参考 `max_abs_diff=0.0`，融合 `npu_rotary_mul` 路径同样 0.0；`npu_shim_selftest.py` **21/21 passed**。
- 端到端（同单 die）：depth/edge/seg/vis 四个模态的 480p×93 帧×4 步全部 **exit 0**（分别约 72/81/75/71 s，峰值 allocated 29.81 GiB）；depth 720p×93 帧×4 步 exit 0（132 s，38.84 GiB）。
- 这些结果证明 torch SDPA + shim 路径能构建网络、完成真实权重推理；并非将 TE 内核搬到 NPU。

## Limits

- 只验证单视角、单 die、BF16、`atten_backend='torch'`；`minimal_a2a`/TE 原生后端在 NPU 上未验证。TE shim 仅覆盖单视角推理路径所需的 RMSNorm/RoPE 与 import 桩，不等于完整 TransformerEngine 等价实现；训练/优化器路径未测。
- `fla`/FlashAttention 的另两个 NPU/Transformers 问题分别处理，不包含在本条 change 中；本条的独立触发错误是网络构建的 TE 后端选择。
- `backend=backend` 的上游修复与 `npu_compat` 注入是配套的：只切全局配置而不补透传时，image-context 分支仍回默认 TE；只补透传而不提供 torch 后端配置/兼容 shim 仍可能在 import 或后续算子处失败。
