---
type: Experience
kind: optimization
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/ulysses-context-parallel-head-all-to-all
title: 按 head 做 all-to-all 的 Ulysses CP：720p/35 步单条延迟 684→401→268→187 s
summary: Cosmos-Transfer2.5-2B 单条 720p/35 步 seg 的采样被注意力瓶颈限制；接通 HCCL/CP 组并把 torch 注意力改为按 head all-to-all 后做全序列 SDPA、再逆变换，2/4/8 die 的 E2E 分别降至 401/268/187 s，PSNR/SSIM 与单 die 同档，但受 16 个 head 可整除性限制。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: verified
tags: [cosmos-transfer2.5, ulysses, context-parallel, all-to-all, hccl, sdpa, latency]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 1/2/4/8 dies)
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

- 基线：Cosmos-Transfer2.5-2B 单视角推理，720p、93 帧、35 步、seg 控制，单 die Ascend 910_9392 的端到端 **684 s**（其中采样约 624 s，17.85 s/it），峰值 allocated 38.84 GiB。
- 瓶颈：后续直接计时显示注意力约占采样的 70.4%；这是长序列单条延迟的主瓶颈，而不是文本编码器（单次仅约 0.22 s）。
- 目标：在不改变生成质量档位的前提下，把同一条样本的注意力序列切到多 die；区别吞吐用的 data parallel（每 die 独立样本）。

## Analysis

- 单 die 时每个 rank 持有全部 token 序列。Ulysses CP 按 head 切分注意力：每个 rank 只算部分 head，通过 all-to-all 把序列拼全、同时把 head 维缩小 `cp_size` 倍；每个 rank 在 `[B, S_full, H/cp, D]` 上做全序列 SDPA，再逆 all-to-all 回到局部序列/原 head 布局。
- 上游 `minimal_a2a` 后端及 `torch` 路径的 CP group 在 NPU 上未接通：上游 `distributed.init()` 会调用 NVML/CUDA runtime，megatron `parallel_state` 的 torch 后端 CP setter 为空操作。只启动 `torchrun` 不会自动得到有效 CP 组。
- CP 大小必须整除注意力 head 数：本模型 heads=16，故可用 1/2/4/8/16；**CP=12 不可行**（16%12≠0，`single_all_to_all` assert）。实际只用 1/2/4/8 die 验证。
- CP 只切单条样本；2 die 的 DP 单条延迟不降（2 条并行各约 699 s），适合吞吐。两者不能混为同一优化收益。

## Change

- 在 `npu_compat.bootstrap._patch_npu_distributed()` 把 imaginaire `distributed.init()` 改为 NPU 路径：`torch.npu.set_device(local_rank)` + `init_process_group(backend="hccl", init_method="env://")`，绕开 `pynvml.nvmlInit()` 和 `libcudart.so`。
- `megatron.core.parallel_state` shim 实现真实 CP：`initialize_model_parallel(context_parallel_size=N)` 在已初始化 `torch.distributed` 时用 `dist.new_group` 建立 CP 组，提供 CP group/size/rank；兼容 `cp_size_t` 走 `AttributeError` 的读取分支，torch 后端不再 no-op。
- 在 `minimal_v4_dit.py` 的 torch attention 路径新增 `TorchCPAttentionOp`：复用 `a2a_cp.single_all_to_all`，`q/k/v [B,S_local,H,D] → [B,S_full,H/cp,D] → SDPA → 逆 a2a → [B,S_local,H,D]`。`pg=None` 时保持原单 die `torch_attention_op` 行为。
- 启动：用 2/4/8 个 NPU die 和同数量 ranks 的 `torch.distributed.run`；`ASCEND_RT_VISIBLE_DEVICES` 必须覆盖全部 ranks（launcher 顺序问题另条记录）。

## Verification

- **单条延迟（同一 720p/35 步 seg 样本、同一单 die 对照，纯 CP、未叠加 tokenizer 或嵌入缓存）**：

| dies / CP | 采样 s/it | E2E | 相对单 die |
|---|---:|---:|---:|
| 1 | 17.85 | 684 s | 1.00× |
| 2 | 9.03 | 401 s | 1.71× |
| 4 | 4.31 | 268 s | 2.55× |
| 8 | 2.19 | 187 s | 3.66× |

- 同配置 CP=2 采样 316 s（对比单 die 624 s，1.97×），E2E 401 s，peak allocated 33.16 GiB（单 die 38.84 GiB）；加速来自单条序列拆分，不是多开一条样本。
- **质量回归（CP 输出 vs 单 die 同配置输出，93 帧）**：PSNR/SSIM 在 CP=2 为 33.83 dB/.9680、CP=4 为 31.81 dB/.9587、CP=8 为 33.43 dB/.9667；代理指标 sharpness/F1/consistency 同档。不是逐位一致（并行归约顺序不同），但无肉眼可见退化/无坏帧。
- **任务尺度边界**：480p/35 seg 单 die 235 s → CP2 157 s、CP4 124 s、CP8 122 s；480p/4 depth 单 die 75 s → CP2 **99 s**（更慢，2 个进程加载/pre/decode 增量超过采样节省）；distilled 720p/4 100→96 s 几乎无收益。小步数、小分辨率不适合直接上 CP。
- **与 DP 的选择**：同一整卡 2 die，DP=2 跑 2 条各 699 s，吞吐约 10.3 条/h（1.96×）而单条延迟不降；CP=2 单条 401 s（8.98 条/h）。要单条延迟用 CP，要离线吞吐用 DP。

## Limits

- 表中的 187/143 s 等组合数字不能都归给 CP：187 s 是 CP8 纯 CP；叠加 `--enable-parallel-tokenizer` 后 199 s（回退），再加文本嵌入缓存才到 143 s。本条的 CP 收益只取纯 CP 档，缓存和 tokenizer 分别记录。
- CP 需要 `heads % cp_size == 0`；本模型 16 heads，上限 8 实际已测；16 die 未测。通信依赖 HCCL/可用 die 数，容器 visible devices 与 ranks 必须对齐。
- 质量用相对单 die 的 PSNR/SSIM 与代理指标核对，不是与 GPU/官方参考的精度对齐，也不是 bit-exact；PSNR 31.81–33.83 dB 的差异未做逐项误差归因，不声称数值完全等价。
- 只验证单视角、BF16、单条样本、720p/35 seg 等列出的配置；训练、后训练、多视角和更小 batch/其他分辨率需重新测。缓存、tokenizer、fused-infer、CFG 并行是独立优化，不应叠加进本条的 CP 数字。
