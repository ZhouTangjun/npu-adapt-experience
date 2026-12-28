---
type: Experience
kind: fix
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/cpu-side/sharpness-seed-sensitive-use-multiple-metrics
title: Sharpness 对 seed 极敏感：3 clips×3 seeds 的均值 1599/1654/806，不能单 seed 下质量结论
summary: Cosmos-Transfer2.5-2B Edge 35 步在 3 个真实 clip × seed 0/1/2 上，sharpness 各 seed 均值约1599/1654/806（9样本 sd428.7，约32%），而 edge F1 mean .846 sd .021、consistency .844 sd .020；单 seed 的 sharpness 可把更软的输出误判为模型/步数退化，评测应使用多指标和多 seed。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: evaluation
status: reproduced
tags: [cosmos-transfer2.5, sharpness, seed-variance, evaluation, edge-f1, consistency]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 1 die)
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

- 场景：Cosmos-Transfer2.5-2B Edge 单视角生成，35 步、480p、3 个真实输入 clip（同一模型/权重/硬件）。在比较 seed 对质量指标影响时，最初只看 seed0 的 sharpness 容易认为模型/步数变化改变了细节；需要确认这是模型质量差还是采样随机性。
- 目标：在 3 clips × seed 0/1/2 上同时测 sharpness、edge F1、consistency、warp，确定哪些指标能稳定用于模态/步数比较，避免用单 seed 的单个指标做结论。
- 输入/配置相同，仅 seed 改变；所有 clip 都在同一单 die Ascend 910_9392、BF16 下生成，35 步、93 帧。

## Analysis

- 扩散采样 seed 会改变高频纹理/细节强度，sharpness（图像梯度类统计）没有与参考对齐，可能把「输出更软/更平滑」直接当成质量下降；它不是语义/控制忠实度的充分统计。
- 结果确实分化：sharpness 在 seed0/1 接近，但 seed2 明显更低（约一半），单个 seed 的差异远大于不同 clip 的差异；edge F1 与 consistency 的 seed 间波动小（约0.02），且三种 seed 的平均接近 seed0，seed0 不是 cherry-pick。
- seed2 的 warp 更低（更贴输入、更保守）、precision 更高而 recall 更低、F1 略降，说明这是生成风格/保守度变化而非单方面「更差」；不能用一个无参考的锐度数值替代任务指标。
- 评测决策：对步数/模态/并行改动做同 seed 同条件对比，同时报告 F1/consistency（必要时多 seed 均值、方差/范围）；sharpness 只作辅助，不单独用于升格/否定。3 seeds 可估计方差，但仍不是大样本统计。

## Change

- 评测流程新增/补齐 seed 0/1/2 × 3 个真实 clip 的 9 样本矩阵（Edge 35 步），记录每样本的 sharpness、edge precision/recall/F1、consistency、warp；汇总每 seed 均值与跨9样本 mean/sd。
- 撤回仅基于单 seed sharpness 的模态/步数质量结论；后续比较固定 seed 并优先报告 edge F1/consistency 与多指标同档判断，sharpness 仅作细节辅助；不修改模型权重、采样器或评分公式。
- 用同批数据的批量运行摊薄启动开销：9 样本中新增 seed1/2 的6个样本一次批量加载，总 elapsed 1273 s（约212 s/条），s/it 5.51–5.52，peak allocated 30.41 GiB。

## Verification

- **sharpness（3 clip 均值）**：seed0 **1598.6**、seed1 **1653.7**、seed2 **806.0**；9样本 mean≈1353、sd **428.7（约32%）**。每 clip seed0/1约1444–1819，seed2降到752–857，seed2约为seed0/1一半。
- **edge F1（3 clip 均值）**：seed0 0.8555、seed1 0.8597、seed2 0.8218；9样本 mean **0.846**、sd **0.021**；每 clip 三 seed range 0.022–0.065。seed0 只比3seed均值高约0.010。
- **consistency**：seed0 0.8549、seed1 0.8563、seed2 0.8204；9样本 mean **0.844**、sd **0.020**。**warp_err**：seed0 5.53、seed1 4.74、seed2 3.86；mean4.71、sd0.77。
- 样本级证据包含每 clip×seed 的 e_prec/e_rec/e_f1/cons/warp/sharpness（9行），同模型同配置仅 seed 变化；表明 sharpness 变化幅度远大于 F1/consistency，且 seed2 更保守。该模式在3个clip上均出现，不是单个离群 clip。
- 状态 `reproduced`：单 die 原始实测、9样本结果已复现；未做多硬件/更多seed独立复跑，不外推到其他模态/步数/分辨率。

## Limits

- 只验证 Edge、35 步、480p、3 个 clip、seed0–2 的9样本；不证明 sharpness 对所有模型/分辨率都同样方差，也不将 seed2 一概判为更差（它更贴输入、recall更低但precision更高）。
- sharpness 是无参考细节代理，不能替代 edge F1/consistency 或人工/下游任务评价；多 seed 仍只覆盖随机性，不能消除输入分布偏差。不要据此宣称某个 seed 的样本质量绝对最好。
- 这是评测方法/结论的修正，不是模型或算子优化，不带来生成加速；9样本耗时只用于说明数据采集规模，不能当作优化收益。其他并行/缓存实验的同 seed 比较不代表多 seed 统计。
