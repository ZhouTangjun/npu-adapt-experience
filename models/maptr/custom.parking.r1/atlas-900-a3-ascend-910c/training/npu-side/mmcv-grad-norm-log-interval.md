---
type: Experience
kind: optimization
id: maptr/custom.parking.r1/atlas-900-a3-ascend-910c/training/npu-side/mmcv-grad-norm-log-interval
title: MMCV 每步裁剪梯度，每 50 步记录一次 grad_norm
summary: MMCV 的 OptimizerHook 在裁剪后每步执行 `float(grad_norm)`。自定义 NpuOptimizerHook 保持每步裁剪，仅在写日志时读取梯度范数，将每 50 步的标量转换从 50 次降至 1 次。
model: maptr
version: custom.parking.r1
target: atlas-900-a3-ascend-910c
stage: training
side: npu-side
category: performance
status: verified
tags: [grad-norm, grad-clip, host-sync, optimizer-hook, mmcv, maptr, architecture-related, bevdepth]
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

泊车地图预标注工程采用 MapTR 风格的地图预测头和 BEVDepth 系视角变换，未确认直接派生自 MapTR。单机 8 卡 16 die 训练使用 MMCV `OptimizerHook`，每步按 L2 范数裁剪梯度，阈值为 25。基线 profiling 中，梯度裁剪与 `aten::_foreach_norm` 相关的设备空闲时间为 13.7 ms。

## Analysis

`OptimizerHook.after_train_iter` 每步执行 `clip_grads`，返回范数后用 `float(grad_norm)` 更新 `LogBuffer`。当范数位于 NPU 时，主机读取标量需要等待设备结果。裁剪本身每步都要执行，日志可以按需采样。13.7 ms 是这段链路的观测值，未单独测量标量转换耗时。

## Change

派生并注册 `NpuOptimizerHook(OptimizerHook)`，保留原有的反向传播、异常参数检测和优化器更新逻辑。将以下片段放在反向传播之后、优化器更新之前，使用构造参数 `log_interval` 控制日志采样。

```python
if self.grad_clip is not None:
    grad_norm = self.clip_grads(runner.model.parameters())
    if (grad_norm is not None and self.log_interval > 0
            and self.every_n_iters(runner, self.log_interval)):
        runner.log_buffer.update(
            dict(grad_norm=float(grad_norm)), runner.outputs["num_samples"]
        )
```

训练配置保留原有的裁剪参数。

```python
optimizer_config = dict(
    type="NpuOptimizerHook",
    grad_clip=dict(max_norm=25, norm_type=2),
    log_interval=50,
)
```

## Verification

原始贡献者在同机、同数据和相同训练配置下对比了改动前后的单步 profiling 与日志。基线每步裁剪并记录一次范数。改动后仍每步裁剪，每 50 步才执行一次 `float(grad_norm)` 并写入新值。

同轮训练还更换了优化器，见 `./npu-fused-adamw-gradnorm-desync.md`。组合改动后训练按计划收敛，loss 曲线与基线对齐。未单独测量日志降频后的设备空闲时间或端到端耗时。

## Limits

本工程的 `LogBuffer` 在两次采样之间可能重复上次的值，不能用于逐步异常诊断。排查异常时设 `log_interval=1` 恢复逐步记录，设为非正数则关闭范数记录。仅验证了上述定制工程的普通优化器 Hook，未在原版 MapTR 上复验。
