---
type: Experience
kind: fix
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/cpu-side/transformers-flash-attn-availability-on-torch-cpu
title: NPU 的 torch+cpu 使 Transformers 判定 FlashAttention 不可用，文本编码器 import 被 assert 阻断
summary: Cosmos-Transfer2.5-2B 的文本编码器模块级断言 is_flash_attn_2_available()；transformers 4.51.3 还要求 torch.version.cuda 非空，而 NPU 栈是 torch+cpu（该值为 None），因此即使 torch_npu 可用也在 import 期失败；仅在 shim 生效时让检测器识别该兼容层后导入通过。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: environment
status: verified
tags: [cosmos-transfer2.5, transformers, flash-attention, torch-npu, import, compatibility]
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

- 场景：Cosmos-Transfer2.5-2B 单视角推理，加载 Qwen2.5-VL-7B 文本编码器（Cosmos-Reason1）时在模块 import 阶段中止。
- 原始报错：`AssertionError: flash_attn_2 not available`；触发点是 `reason1/networks/qwen2_5_vl.py:68` 的模块级 `assert is_flash_attn_2_available()`，此时还未进入任何一次 NPU kernel 计算。
- 环境：Ascend 910_9392 单 die，CANN 8.5.1，torch 2.7.1+cpu、torch_npu 2.7.1.post11、Transformers 4.51.3。该 torch 构建的 `torch.version.cuda` 为 `None`，但设备栈实际是 NPU。

## Analysis

- Transformers 4.51.3 的 `is_flash_attn_2_available()` 不只看 `flash_attn` 包能否 import 及版本，还要检查 `torch.version.cuda` 非空；在 `torch+cpu` 的 NPU 安装里后者恒为 `None`，所以它在进入 NPU 路径前直接返回 False。
- Cosmos 的文本编码器把这个 helper 当成模块级硬断言；即使 `torch_npu` 可用并且 transformers 本身已有 Ascend 注意力集成，也会在 import 期被拦住。
- 此外 `importlib.metadata` /依赖检查会解析 `flash_attn` 的版本。为了让上游 import 与版本判定成立，本适配层同时提供最小 `flash_attn` 兼容模块及 `flash_attn-2.7.3.dist-info/METADATA`；真正重要的不是伪装 CUDA 可用，而是只在**原判定为 False 且本兼容层确实生效**时让 Transformers 知道可用性。

## Change

- 在 `npu_compat/shims/` 提供最小 `flash_attn` 包（包含 `flash_attn_func`、`flash_attn_varlen_func`、`layers.rotary`、`bert_padding` 等上游 import 所需语义）以及 `flash_attn-2.7.3.dist-info/METADATA`，由 `npu_compat.enable()` 在真实包缺失时通过 `sys.path` 启用。
- 在 `npu_compat.bootstrap._patch_transformers_flash_attn_detection()` 包装 `transformers.utils.is_flash_attn_2_available`：保留原判定结果；仅当原判定为 False 且 shim 已生效时返回 True，避免在 CUDA/真实 flash-attn 环境改变语义。
- 该补丁只负责解除 import/可用性门控，不把 CUDA 的 flash-attn 内核搬到 NPU。文本编码器真正在 NPU 上执行注意力还需要另一个缩放参数修复（见 Limits）。

## Verification

- 修前：真实权重加载 Qwen2.5-VL-7B 文本编码器在 import 时稳定报 `AssertionError: flash_attn_2 not available`，与 `torch.version.cuda=None`、helper 返回 False 的源码路径一致。
- 修后：`npu_compat.enable()` 报告 `mode=npu`，`flash_attn: shim` 生效，patch 记录包含 `transformers.utils.is_flash_attn_2_available=shim-aware`；模块级断言不再阻断，完整模型 import 链约 **10.4 s** 通过。
- 在同一 NPU 容器运行 `scripts/npu_shim_selftest.py`：**SELFTEST 21/21 passed**，覆盖 `flash_attn` varlen 两段 causal 与逐段 SDPA 数值 `max_abs_diff=0.0`、unpad/pad 往返、rotary half-split 等；加入检测补丁后自检仍全过。
- 真实权重随后在 NPU 上完成文本编码器前向，4 个模态 480p/93 帧/4 步端到端 exit 0（71–81 s，峰值 allocated 29.81 GiB）。其中文本编码器前向还依赖另一个 NPU wrapper 的 `softmax_scale` 修复；本条的独立证据是断言不再阻断、shim 自检通过，不把共同结果单独归功于检测补丁。

## Limits

- 仅针对 Transformers 4.51.3、torch 2.7.1+cpu、torch_npu 2.7.1.post11 的 `is_flash_attn_2_available` 逻辑；升级 Transformers 后该 helper 可能改动，应先重新确认条件，不要无条件返回 True。
- 本修复不是让 CUDA FlashAttention-2 内核可在 NPU 运行。实际 NPU 文本编码器使用 transform_to_npu/Transformers Ascend 集成路径；该路径的 `softmax_scale=None` 问题需要单独修复后前向才能成功。
- 动态加载 shim 只在真实包缺失且原检测为 False 时生效；不能把「绕过安装依赖」作为推荐用法，应安装真实可控的依赖或使用该兼容层。
- 只验证了单 die、预计算控制信号的文本编码器加载与前向；训练、多视角和其他依赖 `flash_attn` 的数据集解码不在本条范围。
