---
type: Experience
kind: fix
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/transformers-npu-flash-attn-missing-softmax-scale
title: Transformers 的 NPU flash-attn 包装透传 softmax_scale=None，Qwen2.5-VL 文本编码器前向报 scale 类型错误
summary: Transformers 4.51.3 的 Ascend 集成把 Qwen2.5-VL 未传入的 softmax_scale=None 直接交给 torch_npu.npu_fusion_attention，NPU 要求 float；在 npu_flash_attn_func 与 varlen wrapper 中为 None 补默认 1/sqrt(head_dim) 后，真实文本编码器在 NPU 上正常前向并完成四模态推理。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: operator
status: verified
tags: [cosmos-transfer2.5, transformers, npu-fusion-attention, softmax-scale, qwen2.5-vl, attention]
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

- 场景：Cosmos-Transfer2.5-2B 单视角推理的文本编码器是 Qwen2.5-VL-7B（Cosmos-Reason1）。在解除 import 门控后，真实权重第一次前向立即在 NPU 注意力算子参数检查处失败。
- 原始报错：`RuntimeError: Expected a value of type 'float' for argument 'scale' but instead found type 'NoneType'`。
- 环境：Ascend 910_9392 单 die，CANN 8.5.1，torch 2.7.1+cpu、torch_npu 2.7.1.post11、Transformers 4.51.3；模型是官方 BF16 权重，单视角 text encoder 使用 NPU 注意力集成。

## Analysis

- Transformers 4.51.3 检测到 `torch_npu` 后，把 `flash_attn_func` / `flash_attn_varlen_func` 分派到 `transformers/integrations/npu_flash_attention.py` 的 `npu_flash_attn_func` / `npu_flash_attn_varlen_func`，后者调用 `torch_npu.npu_fusion_attention(..., scale=softmax_scale)`。
- Qwen2.5-VL 的 `_flash_attention_forward` 调用没有传 `softmax_scale`，包装层收到 `None` 并原样透传；`torch_npu.npu_fusion_attention` 的 `scale` 形参只接受 float，因此在进入实际 NPU kernel 之前就抛出参数类型错误。
- SDPA 与 flash-attn 的缺省缩放为 `1/sqrt(head_dim)`。应在 NPU 包装层只在调用方没有给值（`None`）时补这个默认；明确传入的 `softmax_scale` 必须原样保留。

## Change

- 在 `npu_compat/bootstrap.py` 的 `_patch_transformers_npu_flash_attention()` 中同时包装 `npu_flash_attn_func` 与 `npu_flash_attn_varlen_func`：若 `softmax_scale is None`，设为 `q.shape[-1] ** -0.5`；其余签名与参数透传，显式 scale 不改。
- 当 `transformers.modeling_flash_attention_utils.flash_attn_func` / `flash_attn_varlen_func` 原本指向这两个 NPU wrapper 时，一并替换为修正后的函数，避免不同入口绕回未修复实现。
- 只在 Transformers 自带 NPU 集成存在时安装该补丁；它是推理栈入参适配，不改动模型权重、attention 数学定义或 NPU 算子实现。

## Verification

- **修前**：真实 Qwen2.5-VL-7B 文本编码器在 NPU 前向报上述 `scale` 类型错误，位置对应 `npu_flash_attention` 包装向 `npu_fusion_attention` 原样传 `None`。
- **修后**：`npu_compat.enable()` 的 patch 记录包含 `transformers npu_flash_attention: softmax_scale=None -> 1/sqrt(head_dim)`；文本编码器在真实 `torch_npu.npu_fusion_attention` 路径上完成前向，不再报参数错误。
- 同一单 die 环境走官方权重完成 depth / edge / seg / vis 四个模态的 480p×93 帧×4 步推理，全部 exit 0（71–81 s，峰值 allocated 29.81 GiB）；depth 720p×93 帧×4 步 exit 0（132 s，38.84 GiB）。这些端到端结果证明 NPU 文本编码器路径进入并可运行。
- 同时存在的 import 门控由另一个 Transformers 可用性补丁修复；本条的独立触发错误是文本编码器前向的 `scale` 类型错误。

## Limits

- 只验证 Transformers 4.51.3 的 NPU wrapper 与 Qwen2.5-VL `_flash_attention_forward` 路径；其他 Transformers 版本若签名/默认值变化，应重新确认，不能假定仍需同一 monkeypatch。
- 默认 `1/sqrt(head_dim)` 是 SDPA/flash-attn 的通用缩放；若调用方有意传非 None 的 `softmax_scale`，本补丁保留原值。未单独做修复前后同一 embedding 的数值误差表，因此结论限于前向可执行、真实权重出片和端到端流程；数值精度不等于独立验证的逐位一致。
- 运行时显式依赖 Transformers 的 Ascend 集成与 `torch_npu.npu_fusion_attention`；只测单 die、BF16 单视角推理。训练/多视角、其他精度或其他注意力后端未测。
