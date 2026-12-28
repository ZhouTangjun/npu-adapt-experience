---
type: Experience
kind: fix
id: pi05/0.5+custom.dualarm.r1/atlas-900-a3-ascend-910c/training/cpu-side/accelerate-num-processes-global-semantics
title: π0.5 双机训练只启动 16 个进程：将 Accelerate 的 --num_processes 设为全局总数 32
summary: 两台 910C 节点各有 16 个 die。沿用单机进程数导致每机只启动 8 个进程，全局批量从预期 128 降到 64。改为全局 32 个进程后，拓扑检查通过并完成两步训练。
model: pi05
version: 0.5+custom.dualarm.r1
target: atlas-900-a3-ascend-910c
stage: training
side: cpu-side
category: launcher
status: verified
tags: [accelerate, multi-node, num-processes, topology-guard]
stack_npu: Atlas 900 A3 / Ascend 910C（双机 2×8 卡 32 die）
stack_os: Ubuntu 22.04 aarch64
stack_python: "3.10"
stack_cann: "8.5.1"
stack_driver: 26.0.rc1
stack_torch: "2.7.1"
stack_torch_npu: 2.7.1.post2
stack_framework: lerobot 0.3.4（定制版）+ accelerate 1.14.0
updated: 2026-12-26
---

## Context

基于 openpi π0.5（pi05_base）的双臂定制训练工程使用 Accelerate 启动。单机 8 卡、16 个 die，每个 die 一个进程。扩展到双机时，每进程微批量从 8 调为 4，梯度累积仍为 1，预期全局批量保持 128。

训练脚本的自定义拓扑检查在启动后报错并终止训练。以下为去掉工程标识后的报错片段。

```text
world=16/32, max_mb=4/4, schedule=(4,), global_batch=64/128
```

## Analysis

启动器沿用了单机的 `--num_processes=16`。在本次 Accelerate 多机配置中，该参数指定全局进程数，两台机器各启动了 8 个进程。实际全局批量为 16 × 4 × 1 = 64，只有预期的一半。

## Change

两台机器使用相同的总进程数和主节点地址，分别将 `MACHINE_RANK` 设为 0 和 1。在原有启动器中按下列方式设置参数，保留原训练入口和其余参数。

```bash
NUM_MACHINES=2
accelerate launch --num_machines "$NUM_MACHINES" --machine_rank "$MACHINE_RANK" --main_process_ip "$MAIN_PROCESS_IP" --num_processes "$((NUM_MACHINES * 16))" "$TRAIN_SCRIPT" "$@"
```

将训练脚本中预期的全局进程数同步设为 32。上例中 `TRAIN_SCRIPT` 为训练入口，`MAIN_PROCESS_IP` 为主节点地址。

## Verification

贡献者双机实测，拓扑检查返回 `world=32`、`max_mb=4`、`global_batch=128`。前两步 loss 分别为 1.208 和 1.262，第二步梯度范数为 1.574。训练正常退出，第 2 步的 checkpoint 通过工程校验。

## Limits

仅在上述定制工程完成双机两步冒烟测试，未验证长期收敛或吞吐收益。每机 16 个进程取决于本次可用 die 数和进程映射。自定义拓扑检查的报错格式只适用于该工程。
