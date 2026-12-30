---
type: Experience
kind: fix
id: cosmos-predict/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/multiview-cp1-none-group-fallback
title: 单进程多视角 CP=1 时 CP 组为 None：encode/decode 的 get_process_group_ranks 报 KeyError
summary: Predict2.5 的 auto/multiview 在单进程（CP=1）下 get_context_parallel_group() 返回 None，但 encode/decode 直接拿它调用 get_process_group_ranks(None) 报 KeyError；遇到 None 时把 cp_size 回退为1，并同步generate路径，七视角480p单die运行通过。
model: cosmos-predict
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: collective
status: verified
tags: [cosmos-predict2.5, multiview, context-parallel, process-group, single-process, fallback]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 1 die)
stack_os: unknown
stack_python: 3.11.14
stack_cann: 8.5.0
stack_driver: 26.0.rc1
stack_torch: "2.7.1+cpu"
stack_torch_npu: "2.7.1.post11"
stack_framework: Transformers 4.51.3; Diffusers 0.39.0; Cosmos-Predict2.5
updated: 2026-12-28
---

## Context

- 场景：Cosmos-Predict2.5-2B auto/multiview（7视角），以 `--context-parallel-size 1` 在单 die、单进程运行；不属于 torchrun 分布式。
- 启动在 VAE encode/decode / generate 路径报 `KeyError`：CP组查询结果 None 被传给 `get_process_group_ranks()`；模型加载、VAE前向本身没有报错。
- 目标：让单进程无CP组时按CP=1处理，同时不改变真正分布式CP的语义。

## Analysis

- 上游 encode/decode（普通与 `_cp` 入口共4处）及 `generate_samples_from_batch` 通过 `get_process_group_ranks(get_context_parallel_group())` 求 cp_size。
- 单进程分支没有初始化 CP 通信组，`get_context_parallel_group()` 返回 None；`get_process_group_ranks(None)` 无法查 world，直接 KeyError。这里不是NPU HCCL组损坏，而是 CP=1 默认回退未覆盖。
- 语义上无CP组意味着并行度1；用条件 `group is not None else 1` 恢复，不影响传入真实CP组时的rank数。

## Change

- 在 `cosmos_predict2/_src/predict2_multiview/models/multiview_vid2vid_model_rectified_flow.py` 的 encode/decode（含 `_cp`）及 `generate_samples_from_batch`：当 `get_context_parallel_group()`/process_group 为 None 时，cp_size 取1，不调用 `get_process_group_ranks(None)`；有真实组时保留原逻辑。
- 该修复只覆盖单进程找CP组的分支，不改CP=2的all-to-all计算、模型权重或VAE数学。
- 同时通过 `COSMOS_NPU_EXP_OVERRIDES="model.config.resolution='480p'"` 选择小分辨率进行单die验证；不需要为此引入分布式环境。

## Verification

- 修前：CP=1 的非torchrun单进程在encode/decode/生成处因 None 组触发 KeyError，不能开始/完成推理；修后 auto/multiview 7视角×29帧、480p、4步 **exit0、172 s、npu-smi peak 45,025 MB**，输出203帧。
- 这是同一单 die 运行全链路的证据；未改变模型参数/步数且输出结构（480×832、30fps）正确。该次运行同时用了逐视角VAE与4步，仅用于证明CP fallback与整链可运行。
- 原始贡献者实测，无独立硬件复跑。

## Limits

- 只在单进程CP=1的auto/multiview480p×4步验证；真正CP>1的多视角、720p仍单die OOM、训练未测。480p是非官方训练分辨率，只证明能跑，不是画质结论。
- 该修复不是CP并行优化，也不保证所有 `get_process_group_ranks(None)` 调用已被找到；只覆盖已验证的encode/decode/generate路径。
- 依赖上游 `get_context_parallel_group()` 在无组时返回None的语义；如果其他版本改为抛异常或返回别的哨兵，需要相应适配。不是bit-exact/性能保证。
