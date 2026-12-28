---
type: Experience
kind: optimization
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/fused-infer-attention-bnsd-fast-path
title: CP attention 改用 npu_fused_infer_attention_score BNSD：采样 9.03→8.78–8.80 s/it，E2E 净收益未定
summary: 在 Ulysses CP 的 TorchCPAttentionOp._self_attention 中优先调用 torch_npu.npu_fused_infer_attention_score（BNSD，scale=D**-0.5），异常回退 SDPA；CP2 720p/35 缓存配置的采样步耗时 9.03→8.78–8.80 s/it（3 次一致，−2.6%），算子微基准约 164–166→171–172 TFLOPS，但 E2E 374–387 s 对 384 s 波动大，不宣称确定端到端收益。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: operator
status: reproduced
tags: [cosmos-transfer2.5, fused-infer-attention, bnsd, torch-npu, sdpa, context-parallel, operator]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 2 dies)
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

- 场景：Cosmos-Transfer2.5-2B 单视角 720p/35 步 seg，2 die Ulysses CP（CP=2）且启用预计算文本嵌入；上下文并行已经把单条采样从单 die 的 17.85 s/it 降至约 9.03 s/it，attention 仍是主要成本（后续直接计时约 70.4% 采样）。
- 目标：在 torch SDPA 的 CP attention 上尝试 NPU 现成的高吞吐算子入口，只改算子选择/布局，不改模型权重、步数、seed 或控制输入。
- 已测多种 torch_npu attention API/布局（SDPA、npu_fusion_attention、v3、prompt_flash、fused_infer，BSND/BNSD/BSH/SBH/TND 等）；选择的是在该形状下稳定最快且能回退到 SDPA 的 fused_infer BNSD。

## Analysis

- CP2 时每 rank 的注意力形状约为 `[1, 63360, 8, 128]` BF16；SDPA 微基准约 **163.9–165.6 TFLOPS**，`npu_fused_infer_attention_score` 的 BNSD 布局约 **171–172 TFLOPS**，即约 +4–5%，并非早先单次 run 声称的 +18%。
- 早先「SDPA 非连续 view 比连续慢 13%」在独立复测中不复现（163.9 vs 165.6），已撤回；因此优化原因仅是换用更快的 fused_infer BNSD 入口，不归因于“把输入变连续”。
- 其他 API/布局没有超过 fused_infer BNSD：`npu_fusion_attention` BNSD约166、prompt_flash BNSD约159、v3 BSND约146；fp16/head-as-batch/query 分块等也未带来更好稳定收益。CANN 9.x 暂无已确认的长序列提速可用。
- 采样步耗时降低可归因到算子层；端到端还含加载（约100 s）、decode/写盘等，run-to-run 波动 ±20 s 大于采样节省，因此不宣称确定 E2E 加速。

## Change

- 在 `minimal_v4_dit.py` 的 `TorchCPAttentionOp._self_attention` 增加快路径：把 q/k/v 转为 BNSD 连续布局后调用
  `torch_npu.npu_fused_infer_attention_score(q_bh, k_bh, v_bh, num_heads=H, scale=D**-0.5, input_layout="BNSD")`，输出 permute 回原布局；保留原 SDPA 路径，调用异常时回退 SDPA。
- 只在已启用的 CP torch attention 路径使用该快路径；单 die/无 CP 的原 `torch_attention_op` 保持不变。配合既有 CP2 启动与预计算嵌入，固定模型/样本做同配置对照。
- 该改动是注意力算子入口选择，不是模型结构/算法变更；不改变 FLOPs 计数公式（修正后的公式见独立的评测口径条目）。

## Verification

- **算子微基准（同一形状，4 reps，独立 repro）**：SDPA 连续/非连续约 **163.9–165.6 TFLOPS**；fused_infer BNSD **171.0、172.2 TFLOPS**（另两次 run），提升约 **4–5%**；其他现成 API 138–166 TFLOPS。
- **模型内 CP2 720p/35 seg + 缓存**：同配置 s/it **9.03 → 8.78–8.80**（3 次 run 一致，约 **−2.6%**）；采样循环约 **316→308 s**（省约 8 s）。E2E 374–387 s，对比基线 384 s；波动 ±20 s，净 E2E 收益**未定论**，不报确定端到端加速。
- 正确性/稳定性：fused_infer BNSD 实际完成 93 帧生成并保存视频，多次运行均正常退出；数值上沿用同一 attention 数学（scale=D^-0.5），算子异常时回退 SDPA。**未记录** fused_infer 输出与 SDPA 输出之间的 PSNR/SSIM/代理指标，也没有独立 GPU 参考对齐；因此本条仅 `reproduced`，不宣称 verified 的质量无损。
- 与基线比较时没有同时启用 tokenizer 并行；缓存是两边共同的配置，仅用于固定文本条件、隔离算子差异；CP 本身的收益已在 CP 条目录，不重复归因。

## Limits

- 只验证 Ascend 910_9392、2 die CP2、720p/35 步 seg、BF16、缓存固定 prompt 的模型内配置，以及单算子微基准；未验证 1/4/8 die 的 fused_infer 组合、其他分辨率/步数/模态、训练。
- **没有 fused_infer 与 SDPA 的完整输出质量对比**；仅证明可运行、多次采样步耗时一致改善。需要质量验收的场景应先补 PSNR/SSIM/任务指标回归，再升格为 verified。
- E2E 净收益不明确（374–387 vs 384 s），不能把 s/it −2.6% 换算为确定端到端加速，也不应引用已撤回的“+18%”或“非连续慢13%”结论。
- 该快路径依赖 `torch_npu.npu_fused_infer_attention_score` 的 BNSD 参数/布局和当前 CANN 8.5.1；其他 CANN/torch_npu 版本需重新核对 API，异常回退只能保证 SDPA 可运行，不等价于已测试所有错误路径。
- 不包含 CANN 内核修改/自定义 tiling（另属上游贡献，未作为本仓库优化）；也不宣称达到 H100/B200 性能。
