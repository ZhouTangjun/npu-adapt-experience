---
type: Experience
kind: fix
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/cpu-side/multidie-env-script-resets-visible-devices
title: 共享 env.sh 把 ASCEND_RT_VISIBLE_DEVICES 重置为 0，多 die rank1 报 Invalid device ID
summary: 容器已暴露两个 NPU die 且在 torchrun 外层设置 ASCEND_RT_VISIBLE_DEVICES=0,1，但 inner 启动脚本 source 共享 env.sh 后又被改回 0；必须在 source 之后重新 export 多 die 列表，否则 rank1 报 Invalid device ID，无法启动 CP=2。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: launcher
status: verified
tags: [cosmos-transfer2.5, ascend-rt-visible-devices, multi-die, torchrun, env-script, launcher]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 2 dies)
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

- 场景：Cosmos-Transfer2.5-2B 用 `torchrun --nproc_per_node=2 --standalone` 做 2 die 推理/上下文并行。容器已挂载两个 die，外层也设置了 `ASCEND_RT_VISIBLE_DEVICES=0,1`。
- 启动后 rank1 在绑定设备/初始化阶段报 `Invalid device ID`，只有 rank0 正常工作；内存与逻辑都未进入多卡计算。
- 目标：确认是容器/设备数量不足，还是启动脚本内环境被覆盖。

## Analysis

- 该适配工程提供一个共享环境脚本供所有推理入口 `source`，其中为了单 die 可复现固定写了 `export ASCEND_RT_VISIBLE_DEVICES=0`。
- `torchrun` 的每个 rank 会重新执行 inner 启动脚本；脚本 `source` 这个环境文件时把进程继承的 `0,1` 覆盖成 `0`，因此两个 rank 都只看到一个逻辑 die，rank1 绑定本地设备 1 时越界报 Invalid device ID。
- 根因是启动配置的设置顺序，而非容器设备映射、torch_npu 或 CP 算子；容器级 `-e` 的优先级也低于脚本内 export。多 die 入口必须在最后一次 source 之后设置可见设备，并确认该值覆盖到实际运行 python 的进程。

## Change

- 修改 2 die 的 inner 启动脚本：在 `source` 共享环境脚本之后再次 `export ASCEND_RT_VISIBLE_DEVICES=0,1`（实际列表按容器映射/需要的 rank 数设置），再调用 `torchrun`/python；不修改共享 env 的默认单 die 值，避免影响其他入口。
- 启动模板：

```bash
source /path/to/env.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1   # 必须在 source 之后覆盖
python -m torch.distributed.run --nproc_per_node=2 --standalone ...
```

- 同时使用该 venv 的 `python -m torch.distributed.run`，避免系统 python 的 `torchrun` 缺少适配依赖；该点的独立故障不在本条证据范围内。

## Verification

- 修前：容器内可见 2 个 die，`torchrun` 2 ranks，但 inner source 后实际进程环境为 `ASCEND_RT_VISIBLE_DEVICES=0`；rank1 报 `Invalid device ID`。把导出改到 source 之后，即 `source ...; export ASCEND_RT_VISIBLE_DEVICES=0,1`，两个 rank 才能同时看到两个逻辑 die。
- 修后：同样单视角 720p/35 步 seg 的两进程 CP=2 完成端到端 **401 s**（单 die 对照 684 s），输出 93 帧；480p/4 深度的 CP=2 也完成。
- 同一轮 CP=2 输出与单 die 的 93 帧比较 PSNR 33.83 dB / SSIM 0.9680（720p/35 seg），说明不是只启动了进程而输出为空；性能细节和 CP 优化收益归属另一条优化经验。
- 该修复为启动脚本环境顺序，直接可复现；没有修改 NPU 驱动或容器拓扑，无独立第二台机器复跑。

## Limits

- 只在当前容器的逻辑 die 映射下验证 2 个 die、2 ranks；可见设备列表必须与实际容器映射/rank 数一致，不能盲目 export。
- 共享环境脚本的默认 `=0` 仍保留给单 die；其他多 die 入口若也 source 同一脚本，需要独立检查自己的导出顺序，不能假定容器 `-e` 最终生效。
- 本条只解决设备可见性/多 rank 启动失败，不是 CP 的性能收益证明；未见更多 die 或错误设备列表的容错行为未验证。
