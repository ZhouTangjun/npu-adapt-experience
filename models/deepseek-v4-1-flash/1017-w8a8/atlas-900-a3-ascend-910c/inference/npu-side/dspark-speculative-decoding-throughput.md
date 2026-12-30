---
type: Experience
kind: optimization
id: deepseek-v4-1-flash/1017-w8a8/atlas-900-a3-ascend-910c/inference/npu-side/dspark-speculative-decoding-throughput
title: 开启 DSpark 投机解码（k=5）将 8 并发吞吐提升 55%–74%、TPOT 降 42%–47%
summary: 在 Atlas 900 A3 单机 16 Die、DP4×TP4×EP16 且其余启动参数不变的条件下，仅为 vLLM 增加 DSpark 投机解码（k=5，draft eager）后，conc8×256 三档输入的系统输出吞吐由 261.08–280.15 tok/s 升至 426.45–460.69 tok/s（+55.1%–74.2%），TPOT p50 由 27.73–29.52 ms 降至 15.72–16.07 ms（-42.4%–46.7%）。
model: deepseek-v4-1-flash
version: 1017-w8a8
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: verified
tags: [deepseek-v4.1-flash, vllm-ascend, dspark, speculative-decoding, w8a8, throughput, tpot]
stack_npu: Ascend 910_9391 (Atlas 900 A3 / Ascend 910C; 8 cards / 16 dies, 64 GiB HBM/die, HCCS_SW)
stack_os: openEuler 22.03 LTS-SP4 (aarch64, kernel 5.10.0-216.0.0.115.oe2203sp4.aarch64)
stack_python: 3.12.13
stack_cann: "9.2.0"
stack_driver: "26.1.3"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: vLLM 0.30.0; vLLM-Ascend 0.30.0rc2; Transformers 5.14.1; Triton 3.6.0; flash-linear-attention-npu-a3 26.9.1
updated: 2026-12-30
---

## Context

- 场景：DeepSeek-V4.1-Flash（1017-w8a8）已在单机 8 × Ascend 910C 上完成推理部署。SOC 为 ascend910_9391，每卡 2 Die，共 16 Die；单 Die 64 GiB HBM，Die/卡间 HCCS_SW 全互联。
- 主机：aarch64 / openEuler 22.03 LTS-SP4，640 逻辑核，约 2 TiB 主机内存。
- 模型：ModelSlim W8A8 量化，`quantization=ascend`；40 层，MoE 384 routed + 1 shared，top-6；Engram 走 CPU offload。
- 权重 `config.json` 自带 DSpark 投机草稿配置：`dspark_block_size=5`，`target_layer_ids=[37, 38, 39]`。
- 部署：单机 16 Die，vLLM-Ascend 0.30.0rc2 + vLLM 0.30.0，DP4 × TP4 × EP16，无 PD 分离。
- 服务参数：`max-model-len=150000`，`max-num-seqs=32`，`max-num-batched-tokens=8192`。
- 图与开关：`cudagraph_mode=FULL_DECODE_ONLY`，`enable_npugraph_ex=true`，`enable_fused_mc2=1`，`enable_static_kernel=false`，`enable_dsa_cp=false`，`VLLM_USE_V2_MODEL_RUNNER=0`。
- 基线未开启投机解码，且保持 `enable_dsa_cp=false`。
- 基线在 conc8×256 下，系统输出吞吐三轮中位为 short 264.41 / medium 280.15 / long 261.08 tok/s。
- 同一口径下，基线 TPOT p50 中位为 short 28.26 / medium 27.73 / long 29.52 ms。
- 目标：在其余部署参数不变时开启权重内置的 DSpark 投机解码，提高 8 并发系统输出吞吐并降低 TPOT。
- 本条只比较这一项开关前后的同口径吞吐与 TPOT，不把其他未改动的部署参数计入收益。

## Analysis

- 解码阶段逐 token 串行前向，每步只产出 1 个 token。
- 该路径下访存与 MoE 权重读取分摊不足，单请求 TPOT 约 28–30 ms，与基线 conc8×256 的 27.73–29.52 ms 一致。
- 权重已内置 DSpark 草稿头：`dspark_block_size=5`，对应 layers 37–39。
- 因此具备单步草稿多 token、再由目标模型并行验证的条件，无需另训草稿模型。
- 基线已能稳定跑通，瓶颈落在 decode 每步只出 1 token，而不是服务无法启动或图模式未打开。
- 本次保持 target 模型使用 `FULL_DECODE_ONLY` ACL Graph，仅让 draft 走 eager（`enforce_eager: true`）。
- 这样可以避免草稿模型额外引入图捕获复杂度，以及显存或捕获边界风险。
- 为把吞吐和 TPOT 变化归因到 DSpark，其余并行切分、DSA 开关和 Model Runner 版本保持不动。
- 投机解码的实际收益取决于接受长度。本次记录 mean accept length 约 2.95，即 `1 + accepted/drafts`。
- 其中 accepted/draft 约 1.95，accept_rate 约 0.39。该组数字只描述本次压测中的接受情况。
- 接受长度大于 1，说明单步验证后平均能留下多于基线的 1 个 token，与吞吐上升、TPOT 下降方向一致。
- 不能仅凭接受率把收益外推到未测的 k 值、并发或上下文长度。

## Change

- 最小单变量改动：在 `vllm serve` 启动参数中仅新增投机解码配置。

```bash
--speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}'
```

- `method=dspark` 使用权重内置的 DSpark 草稿头，不替换 target 权重。
- `num_speculative_tokens=5` 与 `dspark_block_size=5` 对齐。本次未测其他 k 值。
- `enforce_eager: true` 只作用于 draft；target 仍走 `FULL_DECODE_ONLY`。
- 其余参数保持完全不变：
  - DP4 × TP4 × EP16，无 PD 分离
  - `enable_dsa_cp=false`
  - `VLLM_USE_V2_MODEL_RUNNER=0`
  - target `cudagraph_mode=FULL_DECODE_ONLY`
  - `enable_fused_mc2=1`
  - `enable_static_kernel=false`
  - `enable_npugraph_ex=true`
  - `max-model-len=150000`，`max-num-seqs=32`，`max-num-batched-tokens=8192`
- 不改量化方式、MoE 结构、Engram CPU offload 或压测口径。
- 回滚只需从启动参数中移除 `--speculative-config` 并重启服务，即可恢复基线行为。

## Verification

- 压测矩阵：short / medium / long 三档输入 × `max_tokens` 128/256 × 并发 1/2/4/8。
- 输入长度：short 为 485 prompt tokens / 700 chars；medium 为 2765 prompt tokens / 4500 chars；long 为 9665 prompt tokens / 16000 chars。
- 每轮 24 档共 120 请求，`temperature=0`，`ignore_eos=true`。连续跑 3 轮，取各档指标中位数。
- 核心对照口径为 conc8×256（每档 8 并发请求）的 `sys_out_tok_per_s` 与 `tpot_p50_ms`。
- 吞吐对比（conc8×256 三轮中位，`sys_out_tok_per_s`）：
  - short：264.41 → 460.69 tok/s（+74.2%；三轮原值 460.69 / 462.74 / 404.05）
  - medium：280.15 → 434.50 tok/s（+55.1%；三轮原值 441.49 / 432.46 / 434.50）
  - long：261.08 → 426.45 tok/s（+63.3%；三轮原值 426.45 / 413.92 / 427.98）
- 时延对比（conc8×256 三轮中位，`tpot_p50_ms`）：
  - short：28.26 → 16.07 ms（-43.1%）
  - medium：27.73 → 15.98 ms（-42.4%）
  - long：29.52 → 15.72 ms（-46.7%）
- 三档输入在同一 conc8×256 口径下吞吐均上升、TPOT p50 均下降；收益幅度随输入档变化，不能写成单一固定加速比。
- short 档开启后三轮吞吐为 460.69 / 462.74 / 404.05 tok/s，中位取 460.69，第三轮低于前两轮，仍高于基线 264.41。
- 投机健康度：mean accept length 约 2.95（`1 + accepted/drafts`，其中 accepted/draft 约 1.95，accept_rate 约 0.39）。
- 稳定性：三轮压测均 120/120 成功、fail=0，无 OOM/FATAL。
- 正确性回归：启动后通过 6 条 `temperature=0` 确定性用例，涵盖算术、常识、颜色识别、字符串反转、月份与代码生成。
- 6/6 输出正确，无空答或乱码。该回归只覆盖这 6 条确定性用例，不是大规模公开评测集分数。
- 证据级别：原始贡献者单机 16 Die 实测，无独立第三方复跑。

## Limits

- 仅在 Atlas 900 A3（8 × Ascend 910C，16 Die）、CANN 9.2.0、vLLM-Ascend 0.30.0rc2 上验证。
- 模型与并行范围限于 DeepSeek-V4.1-Flash 1017-w8a8、DP4×TP4×EP16、`enable_dsa_cp=false`、MRV1（`VLLM_USE_V2_MODEL_RUNNER=0`）。
- 依赖模型权重内置的 DSpark 草稿头（`dspark_block_size=5`）。不含 DSpark 权重或不同 k 值的模型/配置未验证。
- 开启投机解码后，单步验证需要 `(k+1) × 并发` 的 decode token 容量。
- 若部署中手动收紧 `cudagraph_capture_sizes` 上界，且该上界小于 `max_num_seqs × (k+1)`，可能导致 ACL Graph 覆盖不足并退回 eager。
- 高并发时需确保图捕获尺寸与并发上限匹配，否则本条吞吐和 TPOT 收益不能直接沿用。
- 正确性回归为 6 条确定性 `temperature=0` 用例与三轮稳定性验证，未覆盖大规模公开 benchmark（如 MMLU/GSM8K/长文评测集）。
- 32k/64k 超长上下文 Prefill TTFT，以及高于 8 并发、PD 分离、V2 Model Runner 等场景未在本次对比中验证。
- 本条核心对照只报告 conc8×256 的系统输出吞吐与 TPOT p50；矩阵中其他并发和 `max_tokens=128` 档未作为本条收益结论。
- 回滚方式简单：移除启动参数中的 `--speculative-config` 并重启服务即可恢复基线行为。
