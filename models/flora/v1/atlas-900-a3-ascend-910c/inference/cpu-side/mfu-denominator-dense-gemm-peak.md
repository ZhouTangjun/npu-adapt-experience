---
type: Experience
kind: fix
id: flora/v1/atlas-900-a3-ascend-910c/inference/cpu-side/mfu-denominator-dense-gemm-peak
title: MFU 分母误用 prefill 形状峰值 337 TFLOPS，改实测稠密 GEMM 319.3 后 terminal 为 26.6%
summary: 旧报告把 prefill M=4096 的单个 in_proj_qkv 算子测值 337 TFLOPS 当作本卡 GEMM 峰值；实测 bf16 稠密 GEMM 8192³=295.4、16384³=319.3，采用最高中位 319.3 作代理分母，terminal MFU 由 25.2% 改为 26.6%。这是归一化纠正，不是性能提升，工具链仍有旧值故 draft。
model: flora
version: v1
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: performance
status: draft
tags: [mfu, performance, gemm, denominator, benchmark, metrics, draft]
stack_npu: Ascend 910_9392 (A3 / 910C; 1 die GEMM peak, 4 replicas terminal)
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

- 场景：Flora 适配报告用 MFU 表示 Rewarder terminal 相对硬件上限的比例。MFU 的分子是估算模型 FLOPs、分母是“峰值算力 × 时间”，峰值来源必须与 dtype/形状口径一致。
- 旧 `CHANGES §30` 称“本卡实测峰值 337 TFLOPS（8192³ GEMM）”；但同文件另一处记录 8192³ 稠密 GEMM 约 300，337 实际来自 prefill M=4096 的单个 `in_proj_qkv` 算子。问题在分母的来源/适用范围被误标，不是 337 从未测到。
- 目标：找一个可复核的 bf16 稠密 GEMM 代理峰值并重算 MFU，避免把算子形状峰值当硬件峰值。

## Analysis

- 原始摘要 `peak.json`（单 die、bf16）给出三个稠密 GEMM 形状的中位：8192³ **295.4 TFLOPS**（p10 290.4 / max 302.8），4096³ 302.3，16384³ **319.3**（p10 318.6 / max 319.7）。常规 warmup/计时说明来自补采记录文字；该 JSON 不含 warmup 字段，且 16384³ 的 `iters=10` 与文字称计时30次不一致。主报采用三个形状中的最高中位数 319.3，不是单次最大值 319.7。
- terminal 的模型 FLOPs 估算：`N≈27.36B`（由约 50.97 GiB bf16 权重反推），prompt 合计 979203 token、decode 300 token；`FLOPs=2×27.36e9×(979203+300)=5.35984e16`。按 `wall_s=158 s` 得聚合 339.23 TFLOPS、每 die 84.81 TFLOPS。
- 所以旧 337 分母给 **25.2%**；换成 319.3 给 **26.6%**（若并列 8192³ 的 295.4 口径则 **28.7%**）。分子/墙钟完全没变，不能写“优化后吞吐提升”。

## Change

- 报告的 §1.6、§4.6.2 与后续标注线指标把 MFU 分母从 337 改为实测稠密 GEMM 最高中位 **319.3 TFLOPS**，terminal/rubric 主报改为 26.6% / 1.5%，并把 8192³ 口径的 28.7% 作为附表。**只是报告文字把 R13 标为已关闭**；机器可读产物/生成脚本未闭环。
- 回退/使用建议：所有引用必须写明“相对自测 bf16 稠密 GEMM 代理峰值、估算稠密 FLOPs / 端到端 wall”，不能泛称“本卡真实 MFU”。
- 这次只改了报告文字与部分派生产物；原生成脚本/旧 JSON/旧交付副本尚未全部同步，故不能把它当作已完整部署的度量修复。

## Verification

- `peak.json` 可复核到三个形状中位：8192³ 295.4、4096³ 302.3、16384³ 319.3 TFLOPS；原始 16384³ 记录 `iters=10`，而补采记录文字称三形状计时30次，未找到逐次原始日志/基准脚本，需补齐。
- terminal 原始输入/输出为 300 条、prompt 979203、decode_steps 300；以 wall158 得聚合 339.23 TFLOPS、每 die84.81，算得 25.2%/26.6%/28.7% 三个分母口径。`run.log` 打印 wall157 s、指标 JSON 取158 s，1 s 差异仍未解释。
- 证据为 `peak.json`、原始 terminal 指标与报告重算；属于单次聚合与实测摘要，无独立复跑或 profiler 硬件计数器。

## Limits

- 仍然只是估算：FLOPs 未计 attention O(S²)（报告称<2%，非 profiler 计数），wall 158 s 含加载/合并/CPU 空转；不是 INT8 峰值利用率、厂商标称峰值或稳态纯计算效率。
- 319.3 只是三个形状里的最高中位 BF16 稠密 GEMM 代理，不是绝对硬件极值；terminal 实际部署是 W8A8 MLP+单 token 约束解码，分子/分母口径需随之注明。
- 整改未闭环：`metrics_terminal.json` 仍是 `0.252/337.0`，rubric JSON 是 `0.014/337.0`，`collect_metrics.py` 默认 337 且帮助文字仍说 8192³，若干旧报告/CHANGES 仍保留旧值；16384³ 迭代数不一致。
- 因此本条 `draft`，先同步生成脚本/JSON/文档并补原始逐次基准，再升格；不能说“MFU 提升了 1.4 个百分点”。
