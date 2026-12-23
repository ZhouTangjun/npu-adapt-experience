---
type: Experience
kind: fix
id: flora/v1/atlas-900-a3-ascend-910c/inference/cpu-side/child-launchers-overwrite-device-visibility
title: Rewarder 并行脚本覆盖外层设备选择，DEV_BASE/LIST 已让首轮运行可用但驱动与补跑仍未统一
summary: 子进程写死 ASCEND_RT_VISIBLE_DEVICES=0..N−1 会覆盖外层排除坏 die 的设置；新增 FLORA_DEV_BASE/FLORA_DEV_LIST 后 base=1 或列表 0,2..7 的 7 副本达到 111/111、零补跑。但生产驱动与补跑仍不传/不认这些变量，暂为 draft。
model: flora
version: v1
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: launcher
status: draft
tags: [rewarder, ascend-visible-devices, device-selection, launcher, repair, draft]
stack_npu: Ascend 910_9392 (A3 / 910C; 7–8 logical dies)
stack_os: Ubuntu 22.04 aarch64
stack_python: "3.11.14"
stack_cann: 8.5.0
stack_driver: 26.0.rc1
stack_torch: "2.11.0"
stack_torch_npu: "2.11.0"
stack_framework: Transformers 5.22.1
updated: 2026-12-23
---

## Context

- 场景：Rewarder 并行脚本在容器内为每个副本设置 `ASCEND_RT_VISIBLE_DEVICES`。有人先在外层导出 `ASCEND_RT_VISIBLE_DEVICES=1,...,7` 以避开 local0/die0，但脚本仍给子进程写死 `0..N−1`，把外层选择覆盖。
- 结果：被排除/占用的 die 仍被用作副本，8 副本中一个因 51 GiB Rewarder 加载 OOM，触发缺片与补跑；这类故障在运行输出里混入，浪费了整轮墙钟。
- 目标：让每个副本的设备由显式 base 或允许列表选择，并与外层设备可见性一致。

## Analysis

- 两层都设置 `ASCEND_RT_VISIBLE_DEVICES` 时，内层脚本的赋值覆盖外层；仅靠容器 `-e` 传环境变量不够。此外补跑路径另起设备变量，若仍用 `% N`，会重新打到已排除的设备。
- 需要的抽象是统一 `pick_dev(i)`：base 模式下取 `base+i`，list 模式下取第 i 个允许 id；主启动和补跑共用同一函数，并对长度/格式不合法 fail fast，而不是让空字符串变成“看到所有 die”。
- 这是 CPU 侧 launcher 的设备枚举缺陷，不归因到 NPU 算子或模型数值。

## Change

- `tools/rewarder_parallel.sh` 新增 `FLORA_DEV_BASE`（默认 0）与 `FLORA_DEV_LIST`（逗号分隔）；`pick_dev()` 按 base+i 或列表索引得到 local die，子进程用 `ASCEND_RT_VISIBLE_DEVICES=$devs` 启动。
- 验证用法：

```bash
# 跳过 local0，使用 local1..7 组成 7 个副本
FLORA_DEV_BASE=1 ... rewarder_parallel.sh
# 或排除已占用的 local1，显式列出其余 7 个 local die
FLORA_DEV_LIST=0,2,3,4,5,6,7 ... rewarder_parallel.sh
```

- 原始脚本的首轮已可用新变量；但本修复尚未让整个驱动/补跑一致，见 Limits。

## Verification

- `FLORA_DEV_BASE=1`、7 副本：terminal **78 s、111/111、零补跑**；dense(bf16) **720 s、111/111、零补跑**。
- `FLORA_DEV_LIST=0,2,3,4,5,6,7`、7 副本：**80 s、111/111、零补跑**（另一次 12-15 晚 terminal 阶段记录）。
- 作为对照，干净 8 副本基线为 terminal 76 s、dense 628 s；包含 die0 故障注入的 16:00 左右数字更慢，不能归为正常性能。该改动证明的是设备选择生效，不是新的 NPU 加速。
- 证据为原始贡献者的启动/墙钟记录与脚本；未做独立复跑。主启动可用，但残留下列路径使状态只能为 `draft`。

## Limits

- `tools/pipeline_end2end.sh` 仍只设置容器级 `ASCEND_RT_VISIBLE_DEVICES=$REWARD_DEVS`，未把 `FLORA_DEV_BASE/LIST` 传给 `rewarder_parallel.sh`；从这个入口直接启动会被内层覆盖。
- `pipeline_end2end.sh` 的 `retry_missing` 是另一套补跑，使用 `FLORA_RETRY_DEV`（默认 1）且 `--devices 1`；单 die 补跑本身能用，但不读 `FLORA_DEV_BASE/LIST`。
- `rewarder_parallel.sh` 内部补跑仍用 `repair_round % N` 和固定 `--devices 1`，才是直接不遵守 base/list/每副本 die 数的那条路径；两者不要混称同一函数。
- `FLORA_DEV_LIST` 长度不足 N 时不报错，`pick_dev` 可能产生空项/尾逗号；未 trim 空格。这些输入的行为未验证，可能非法或落回 local0；需要先补校验与全链传递，才能作为通用的已验证规避。
- 因此标记 draft；不要将其描述为“任意设备列表都能稳定运行”，也不要把该修复外推到其他并行脚本。
