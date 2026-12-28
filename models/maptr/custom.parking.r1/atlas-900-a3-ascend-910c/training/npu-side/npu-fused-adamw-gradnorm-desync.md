---
type: Experience
kind: optimization
id: maptr/custom.parking.r1/atlas-900-a3-ascend-910c/training/npu-side/npu-fused-adamw-gradnorm-desync
title: 用 NpuFusedAdamW 避免 AdamW 每步 2044 次逐参数标量读取
summary: 在 MapTR 定制训练中，AdamW 单张量更新路径每步调用 2044 次 `.item()`。切换到 `NpuFusedAdamW` 后，profiling 中不再出现这组逐参数读取，组合优化后的 loss 曲线与基线对齐。
model: maptr
version: custom.parking.r1
target: atlas-900-a3-ascend-910c
stage: training
side: npu-side
category: performance
status: verified
tags: [optimizer, adamw, npufusedadamw, profiling, mmcv, maptr, architecture-related, bevdepth]
stack_npu: Atlas 900 A3 / Ascend 910C（单机 8 卡 16 die，profiling 场景）
stack_os: unknown
stack_python: "3.11.14"
stack_cann: "8.5.0"
stack_driver: unknown
stack_torch: "2.1.0"
stack_torch_npu: unknown
stack_framework: mmdet3d 1.0.0rc4 + mmcv 1.5.2~1.8.0 + mx-driving 1.0.0
updated: 2026-12-28
---

## Context

泊车地图预标注工程采用 MapTR 风格的地图预测头和 BEVDepth 系视角变换，未确认直接派生自 MapTR。单机 8 卡 16 die 训练使用 MMCV 注册的 `AdamW`。基线 profiling 中主步耗时 1417.4 ms，`Optimizer.step` 相关的设备空闲时间为 46.9 ms。

## Analysis

本次训练走 PyTorch 2.1 的 AdamW 单张量路径。更新时逐个读取参数对应的 `step`，`_get_value(step)` 在该路径上调用 `.item()`。本工程有 2044 个参与更新的参数张量，每步观察到 2044 次此类调用。

逐参数读取会增加主机端操作。仅凭调用次数无法确定发生了多少次 NPU 同步，还需核对 `step` 所在设备和时间线。也无法把 46.9 ms 全部归因于这些调用。

## Change

在 MMCV 构建优化器前导入注册模块。以下为 NPU 分支的配置骨架，沿用原有学习率、权重衰减和参数分组。

```python
from mmcv.runner.optimizer.builder import OPTIMIZERS
from torch_npu.optim import NpuFusedAdamW

if OPTIMIZERS.get("NpuFusedAdamW") is None:
    OPTIMIZERS.register_module(module=NpuFusedAdamW)

optimizer["type"] = "NpuFusedAdamW"
```

共用入口在非 NPU 环境跳过这段注册和配置，保留原来的 AdamW。

## Verification

原始贡献者在同机、同数据和相同训练配置下对比了改动前后的单步 profiling。

- 基线 AdamW 每步读取 2044 次步数标量。换用 NpuFusedAdamW 后，未再观察到这组逐参数读取。
- 同轮训练还降低了梯度范数的记录频率，见 `./mmcv-grad-norm-log-interval.md`。训练按计划收敛，loss 曲线与基线对齐。
- 端到端对比还包含 `_parse_losses` 优化。在两端共有的迭代范围内排除首步后，NPU 平均 1.4 s/iter，GPU 平均 1.8 s/iter。该对比无法量化单独更换优化器的收益。

## Limits

仅在上述定制工程、PyTorch 2.1.0 和 CANN 8.5.0 上验证。未提供更换优化器后的单项空闲时间，未在原版 MapTR 上复验。融合更新可能改变浮点运算顺序，本次未逐参数比对权重。迁移时先用 profiling 确认原优化器仍有逐参数读取。
