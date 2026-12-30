---
type: Experience
kind: fix
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/cpu-side/attention-flops-missing-factor-two
title: Attention FLOPs 漏乘 2：应为 4·S²·H·D，旧算力/MFU 全部少算一半
summary: 用 2·S²·H·D 计算全序列 attention 只数了 QKᵀ 一次矩阵乘，漏掉 AV 的第二次；改为 4·S²·H·D 后，Cosmos-Transfer2.5-2B 720p BF16 的单层 attention 从误报约80改为约160 TFLOPS，整模型约290 TFLOPS/MFU 40%，旧值82 TFLOPS/MFU24%必须撤回。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: evaluation
status: verified
tags: [cosmos-transfer2.5, flops, attention, throughput, mfu, evaluation, correction]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 1/2 dies)
stack_os: unknown
stack_python: unknown
stack_cann: 8.5.1
stack_driver: 26.0.rc1
stack_torch: "2.7.1+cpu"
stack_torch_npu: "2.7.1.post11"
stack_framework: Transformers 4.51.3; Cosmos-Transfer2.5
updated: 2026-12-28
---

## Context

- 场景：Cosmos-Transfer2.5-2B 的 720p/35 步注意力 profiling 需要把单层时间换成 TFLOPS 和整模型有效算力/MFU，用来判断 NPU 利用率与 H100 PCIe 的差距。
- 初始统计把 attention 的 FLOPs 写成 `2·S²·H·D`，于是同一份实测时间得到 attention 约 **82 TFLOPS**、整模型约 **173 TFLOPS / MFU 24%**。这些数字后来被用于描述优化空间和硬件对照。
- 目标：核对 attention 的矩阵乘次数和 FLOPs 口径，修正所有引用，并明确旧结论中哪些仍成立、哪些必须撤回。

## Analysis

- 标准 scaled dot-product attention 对每个 head 做两次主要矩阵乘：`QKᵀ` 与 `softmax(...)·V`。`QKᵀ` 为 `S×D` 乘 `D×S`，约 `2·S²·D` FLOPs；`softmax·V` 为 `S×S` 乘 `S×D`，再加 `2·S²·D`；合计 `4·S²·D`，乘 head 数 H 即 **`4·S²·H·D`**。
- 原式 `2·S²·H·D` 只算了一次矩阵乘，漏掉 AV，导致所有以该公式计算的 attention TFLOPS 和模型有效算力被**系统性少算 2 倍**；不是硬件变快，也不是 profiler 时间变化。
- 用正确公式复核：
  - 单 die 全序列形状 `B=1,S=63360,H=16,D=128` BF16：单层 `4·S²·H·D≈32.9 TFLOP`，实测约0.205 s → 约160 TFLOPS（旧口径误写80）。
  - CP2 每 rank `H=8`：单层约16.4 TFLOP，实测0.0999 s → 约164.6 TFLOPS（旧口径误写82）。
- 时间与计数分开：0.205/0.0999 s 是实际测量；4 倍系数是数学定义修正。修正后单 die attention 约160、CP2每rank约164.6、fused_infer BNSD约171–172 TFLOPS（另条优化），都在364 TFLOPS标称峰值的44–47%档。
- 整模型有效算力按修正后的总 FLOPs重新汇总：约 **290 TFLOPS / MFU 40%**；H100 PCIe同口径约346 TFLOPS / MFU46%，原有“效率约差15%”的结论保持，但旧值173/24%与207/27%不能再引用。

## Change

- 把分析/评测中的 attention FLOPs 公式从 `2·S²·H·D` 改为 `4·S²·H·D`，并同步重算单层 FLOPs、单层/算子 TFLOPS、整模型有效算力与 MFU 的所有引用处。
- 对旧报告中的误报值做明确撤回/更正：attention 82→约165 TFLOPS、整模型173→290 TFLOPS、MFU24%→40%；同时把H100 PCIe参考从207→346 TFLOPS、MFU27%→46%。
- 不改变运行时、模型权重、计时器或 profiler 记录；这是评测口径修复，不是性能优化。修正后继续用同样的 `torch.npu.synchronize()` 分段计时、形状与硬件规格复核。

## Verification

- 公式复核：`QKᵀ` 与 `AV` 各 `2·S²·D`，乘 H 得 `4·S²·H·D`；代入 `S=63360,H=16,D=128` 得每层约32.9 TFLOP（原16.4）；CP2每rank H=8约16.4 TFLOP（原8.2）。用实际0.205 s/0.0999 s计时计算分别为约160/164.6 TFLOPS，和旧值正好相差2倍。
- 标称峰值核对：Ascend 910_9392 单 die 24 AIC ×16³×2×1.85 GHz≈363.7 TFLOPS；修正后 attention约160–172 TFLOPS 对应峰值约44–47%，与原始“约45%”档位一致（旧值约23%是漏乘导致）。
- 整模型：同一组 FLOPs 计数修正后有效算力约290 TFLOPS、MFU约40%；相对H100 PCIe同口径346/46%仍约差15%的效率，不因修正改变方向性结论。
- 该修复为算术/口径核对，不依赖额外 NPU run；实测时间来自已记录的720p BF16单die/CP2 profiling，旧错误数字已明确标记不可再用。

## Limits

- 只计算 attention 两个主矩阵乘的 FLOPs；softmax、mask、投影、bias、通信和内存搬运等未计入，因此该公式是模型 FLOPs 的近似口径，不能直接当硬件吞吐或端到端耗时预测。
- 修正只适用于此全序列 scaled dot-product attention 的标准计数（H 个 head、每个两次矩阵乘）；其他算法/融合实现若改变实际计算量（例如稀疏、低秩、蒸馏）需重新定义，不能把4倍系数盲目套用。
- 这是测量/报告修复，不带来实际性能提升；旧版报告/结论中由少算产生的82 TFLOPS、MFU24%、173 TFLOPS等必须撤回或替换。没有在本文声称的 TFLOPS 之外提供独立计时复跑或 GPU 复测。
