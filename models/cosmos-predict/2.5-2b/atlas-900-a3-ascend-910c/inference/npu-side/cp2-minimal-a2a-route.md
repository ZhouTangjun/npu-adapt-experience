---
type: Experience
kind: optimization
id: cosmos-predict/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/cp2-minimal-a2a-route
title: Predict 的 CP=2 必须走 minimal_a2a：单条 720p/35 步 V2W 以 2 die 从 978 降至 544 s
summary: Cosmos-Predict2.5-2B 的序列并行由上游 MinimalA2AAttnOp 实现，必须选 minimal_a2a 后端并接通真实 CP 组；用同一张卡的 2 个 die、torchrun=2、unoptimized 启动后，720p/93 帧/35 步 V2W 从单 die 978 s 降至 544 s（总 1.80×、采样约 2.00×），但 4 步短任务输出差异大，不是 bit-exact。
model: cosmos-predict
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: reproduced
tags: [cosmos-predict2.5, context-parallel, minimal-a2a, hccl, two-die, latency]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 1/2 dies)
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

- 场景：Cosmos-Predict2.5-2B base 单视角 V2W，720p（704×1280）×93 帧×35 步、guidance=7、guardrails off、offload text encoder、BF16。单个 die 基线约 978 s。
- 目标：同一张卡的第二个 die 参与同一条样本的上下文并行（CP=2），降低单条延迟；不是数据并行（两份样本），也不把第二个 die 的收益声称为软件优化。
- 运行前确认单机两 die 可见，`torchrun --nproc_per_node=2 --standalone`，`context_parallel_size` 取 world size。

## Analysis

- Predict 的 CP 实现是上游 `MinimalA2AAttnOp`：attention 在 head/序列维度做 all-to-all；`torch` 后端使用的 attention op 没有 `set_context_parallel_group` 实现，只会 no-op，不能承载这条 CP 路径，必须设置 `COSMOS_NPU_ATTEN_BACKEND=minimal_a2a`。
- HCCL 上初始化、all_reduce、all_to_all_single（sync/async）、broadcast 与 torch.cuda.Stream 的映射均先经测试通过；对单个算子 `MinimalA2AAttnOp`，S=1024/8192 BF16 与全量 attention 对应片段 maxdiff=0，说明算子切分正确。
- 上游 `distributed.init` 的 NVML/PYNVML affinity 与 `libcudart.so` 调用需要容错；`transfer_to_npu` 将 nccl/cuda 映射到 HCCL/NPU。megatron `parallel_state` shim 需真正 `dist.new_group` 建 CP 组并向模型返回 size/rank。
- CP 的采样工作量减半，但多进程加载和 torchrun 启动增加固定开销，短任务可能不划算；不同 CP 的归约顺序导致非逐位一致。

## Change

- `cosmos_predict2/_src/imaginaire/utils/distributed.py`：对 `pynvml.nvmlInit` / Device affinity 与加载 `libcudart.so` 的代码块 try/except；保留 `torch.cuda.set_device` 与 `init_process_group(backend="nccl")` 由 `transfer_to_npu` 接管为 NPU/HCCL。
- `npu_compat` 的 megatron `parallel_state` shim：`initialize_model_parallel(context_parallel_size=N)` 在 `torch.distributed` 已初始化且 N>1 时用 `dist.new_group(ranks=range(world))` 建真实 CP 组、保存 CP_SIZE/CP_RANK；`get_context_parallel_group/world_size/rank` 返回真实值；`destroy_model_parallel` 清空；`cp_size_t` 的 `hasattr` 读取保持兼容。
- 启动设置 `COSMOS_NPU_ATTEN_BACKEND=minimal_a2a`，`torchrun --nproc_per_node=2`，不修改 DiT 算法、权重、seed或步数。

## Verification

- **720p/35 步 V2W**：单 die 978 s（s/it 25.21、采样约 907 s）；CP=2 **544 s**、s/it **12.58**、采样约 **452 s**（采样约 2.00×、总 1.80×），正常退出并保存 93 帧。
- **其他档位**：480p×4 步 V2W 单 die 89 s → CP=2 89 s（仅持平/略快）；样本越短固定开销占比越高，CP=2 不是普遍加速。
- **质量（CP1 vs CP2）**：T2W 480p 1 步 PSNR40.28 dB/SSIM .9599；4 步 T2W 24.75/.8426；4 步 V2W **21.68/.7529**；35 步 V2W 720p **40.65 dB/.9783**、mean_abs_diff 1.36。短步数输出差异明显，只有35步收敛到接近；不是 bit-exact。
- **算子核对**：`MinimalA2AAttnOp` 与整段 attention 的对应片段 maxdiff=0（S=1024、8192），差异来自多 rank 归约/舍入，不是算子算错。
- 原始实测，单机单卡2die；未做 CP4/8、训练或另外硬件复跑，`status: reproduced`。

## Limits

- 该条是同一硬件上的 **2 die 延迟优化**，不能把 978→544 的 1.80× 当作软件效率；每 die 时间基本持平。要吞吐可考虑 DP，要单条延迟才用 CP。
- 仅 720p/35 步 V2W 达到明确收益和较接近的质量；4 步/1 步的输出差异大，不应在短任务/精度敏感场景默认启用。没有 GPU 官方参考对齐、没有 bit-exact 声明。
- `minimal_a2a` 是必需的后端选择；`torch` 后端没有 CP setter，不能靠它做 CP。CP>2、其他模态/模型变体、训练、挂起失败重试未验证。
- 该条不包含 Fused RoPE、RMSNorm、fused-infer 或文本嵌入缓存的收益；也不声称每 die 的吞吐提升。
