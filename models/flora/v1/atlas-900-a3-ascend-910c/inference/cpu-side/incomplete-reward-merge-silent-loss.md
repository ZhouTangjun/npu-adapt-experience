---
type: Experience
kind: fix
id: flora/v1/atlas-900-a3-ascend-910c/inference/cpu-side/incomplete-reward-merge-silent-loss
title: Rewarder 并行合并只产出 98/111 却 exit 0，按期望 ID 补跑已生效但仍有覆盖残洞
summary: 某个副本因设备占用 OOM 没产出分片时，旧合并直接跳过缺片并打印 98/111、errors 0、exit 0；新驱动按 order.txt 校验期望 ID、缺 13 条自动补跑并到 111/111。但旧 error 行可覆盖补跑成功、非缺件合并失败仍可能 exit 0，故本条只标 draft。
model: flora
version: v1
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: data
status: draft
tags: [rewarder, parallel, completeness, silent-loss, repair, draft]
stack_npu: Ascend 910_9392 (A3 / 910C; 7–8 replicas x 1 die)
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

- 场景：Rewarder 并行驱动按 shard 启动多个副本，再合并 `out*.jsonl`。一次 8 副本 111 条任务中，replica 0 的 die 被外部作业占用约 22.5 GB，加载 51 GiB Rewarder 时 OOM，没有 `out0.jsonl`。
- 旧 `do_merge` 只数存在的分片，结果打印 **`merged 98/111, errors 0` 且进程 exit 0**；缺失的 13 条（全在 replica0）没有进入补跑。表面上成功结束，但数据已经静默丢失。
- 目标：用订单期望 ID 集校验合并完整性，而不是只数输出文件；缺项自动在可用副本补跑，仍不完整必须非零退出。

## Analysis

- 分片文件存在/记录的 `errors=0` 不等于覆盖了全部输入；只要某 replica 在启动阶段失败，它就会缺失整个 out 文件。当旧合并把“看到的错误行数”为 0 当成功，就制造了静默丢单。
- 完整性不变量应是：最终 ID 集合（来自稳定 `order.txt`）减去成功记录 ID 集合为空。缺失的 ID 应从期望订单重新取原任务，不能在合并阶段用文件数推断。
- 旧错不在 NPU 生成，而在主控侧的合并/退出码/对账。只修“缺件补跑”也不足以写 verified：下面 Limits 列出的后处理顺序与设备选择仍可能让成功记录被覆盖或补跑用错 die。

## Change

- `tools/rewarder_parallel.sh` 新增 `order.txt` 期望集与 `out*/repair*` 实际成功 ID 集的差集检查；缺失打印 `!! INCOMPLETE` 并以 **exit 3** 报缺，非 resume 启动时清理旧 `repair*/missing.txt`。
- 对缺失 ID 用原订单任务启动单副本补跑，`repair_round` 轮换设备，最多 N 轮，墙钟包含补跑；仍缺则 **exit 4**。正常分片合并后也与期望 ID 对账。
- 这是截至 12-15 的脚本状态（§39 的修复在 12-11、§42 的设备基址在 12-15）；以下残洞未在本条 PR 中修复，不能当“完整性已完全修复”。

## Verification

- 故障注入 run：terminal 8 副本从 98/111、缺 13 条 → 补跑 13 条 → **111/111、exit 0、145 s**；dense 同路径缺 13 → **111/111、exit 0、1118 s**。
- 12-15 另一轮 7 副本 96/111 补 15 条、8 副本 98/111 补 13 条、dense 96/111 补 15 条，均到 111/111；12-15 晚的 8 副本 97/111 补到 111/111（111 s）；设备列表排除 local1 的 7 副本 80 s、111/111、零补跑。
- 这些数字证明“有期望 ID 差集且缺片可补”的主路径有效；不代表当前脚本所有失败模式安全。证据为原始控制台/补跑日志与报告，无独立复跑。

## Limits

- **仍会静默丢分**：`do_merge` 先把成功记录写 OUT，再将所有原始 error 行追加到末尾；同一 job 补跑成功后旧 error 行仍在后。下游 `_index` 使用后行覆盖前行的字典推导，会把该 id 最终记为 error/None；此时可能打印 `merged 111/111, errors 1` 却 exit 0。
- 非缺件型的合并失败（如 order 缺失、OUT 不可写）可能跳过补跑分支并使 `rc` 最终仍为 0；需要单独修控制流和回归。
- 补跑仍用 `repair_round % N` 与 `--devices 1`，不遵循 `FLORA_DEV_BASE/LIST` 或 `DIES_PER_REPLICA`；`FLORA_JOBS_PER_REPLICA` 的 `--limit` 只作用于首轮主流程，补跑不传 `--limit`，因此 smoke 上限可被补跑绕过。
- resume 模式会保留旧 `repair*.jsonl`/`missing.txt`，而合并 glob 会把旧 repair 一并纳入；启动清理只在非 resume 分支执行，这是另一条待补的恢复残洞。
- 因此本条只标 draft，适合作为未来“完整性不变量修复”的经验骨架；不应被视为已解决，也不应把 `merged 111/111` 当完整成功。
