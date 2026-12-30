---
type: Experience
kind: optimization
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/cfg-parallel-two-die-cond-uncond-split
title: 2 die CFG 并行把 cond/uncond 分给两个 rank：720p/35 步 E2E 684→411 s，略慢于 CP=2
summary: 对需要 guidance 的 base 模型，在 2 die 上让 rank0 算 cond、rank1 算 uncond，保留 cfg_parallel 标记并只关闭 context-parallel split；720p/35 seg E2E 684→411 s（1.66×）、s/it 17.85→8.96、PSNR 55.04 dB，但 CP=2 约401 s更快且4步短任务反而变慢，因此是可验证的替代路线而非最优方案。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: reproduced
tags: [cosmos-transfer2.5, classifier-free-guidance, cfg-parallel, two-die, latency, alternative]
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

- 场景：Cosmos-Transfer2.5-2B **base** 单视角推理，guidance=3；720p/35 步 seg 与 480p/4 步 depth。Base 每步要分别计算 cond 与 uncond 再合成 guidance，单 die 时这部分重复前向约占采样的一半。
- 硬件：单机 Ascend 910_9392 两个 die。目标：用两张 die 分别做 cond/uncond，降低单条延迟；与数据并行（每条各算两份 CFG）及上下文并行（拆序列）区分。
- Distilled Edge 不适用：其 guidance 被忽略、CFG 已蒸馏进权重，没有两份 CFG 前向可拆。

## Analysis

- CFG guidance=3 时需要 `cond + guidance*(cond-uncond)`；把 cond 放 rank0、uncond 放 rank1，各自持完整样本并计算一份 DiT 前向，通信后由 rank0 合成/落盘。理想情况下采样计算量减半，但每步多一次跨 rank 通信，加载也变成两个进程。
- 上游 torch 路径没有可直接用的 CFG 并行组：`broadcast_split_for_model_parallelsim` 在启用 CP 时会调用 `disable_context_parallel()`，这会把 `cfg_parallel` 标记清掉，rank 仍重复计算；需要为 cfg_parallel + cp_size=1 的路径保留标记、只关闭 CP split/gather。
- `parallel_state` 必须为 CFG 模式建 singleton CP 组（每个 rank 自己一组，CP_SIZE=1、DP=world），让每 rank 持有完整样本；否则 attention 会按 CP 错误切序列。只 rank0 应落盘/走护栏，避免两进程写同一输出。
- 还有一条实现坑：实际 rectified-flow 类走 `text2world_model_rectified_flow.py` 的实现；首版只改 `text2world_model.py`，CFG 没生效（s/it 仍 4.88），补到 rectified-flow 对应方法后才生效（约 2.51 s/it）。两处同类逻辑需保持一致。

## Change

- 入口：`COSMOS_NPU_CFG_PARALLEL=1` 时 `ControlVideo2WorldInference(cfg_parallel=True)`，并在 `cosmos_transfer2/inference.py` 记录 `self.device_rank = distributed.get_rank()`；仅 rank0 保存/后处理，避免两 rank 覆盖输出。
- `npu_compat` 的 megatron `parallel_state` shim 在 CFG 模式建立 per-rank singleton CP 组（`dist.new_group([r])`）、CP_SIZE=1、DP=world。
- 在 `text2world_model.py` 与 `text2world_model_rectified_flow.py` 的 `broadcast_split_for_model_parallelsim` 中，若 `cfg_parallel` 且 `cp_size==1`，保留 `self.net.cfg_parallel=True` 并只置 `_is_context_parallel_enabled=False`，不要走会清掉 cfg_parallel 的 `disable_context_parallel()`。
- 启动用 2 die `python -m torch.distributed.run --nproc_per_node=2 --standalone ...`，固定权重/seed/步数/控制输入；不改变 guidance 数学，不做训练。

## Verification

- **720p/35 步 seg（guidance=3）**：单 die s/it 17.85、生成 644 s、E2E **684 s**、peak allocated 38.84 GiB；CFG 并行（2 die）s/it **8.96**（1.99×）、生成 346 s、E2E **411 s（1.66×）**、peak **33.15 GiB**。
- **480p/4 步 depth**：单 die s/it 4.87、生成 29 s、E2E **75 s**、peak 29.81 GiB；CFG 并行 s/it **2.51**（1.94×）、生成 23 s、E2E **84 s（更慢）**、peak 24.12 GiB。采样几乎减半，但加载/固定开销使短任务净变慢。
- **正确性回归（vs 单 die 同配置）**：720p/35 seg PSNR **55.04 dB / SSIM .9933**；480p/4 depth PSNR **52.59 dB / SSIM .9959**。代理指标：720p sharp 201.4 vs 201.3、F1 .116 vs .115、consistency .447 vs .447；480p sharp 180.7 vs 180.7、F1 .137 vs .137、consistency .461 vs .462。数值几乎一致，但不是逐位证明。
- **与其他并行比较**：720p/35 E2E CP=2 401 s，CFG 411 s（CP 快约 10 s）；480p/4 CFG 84 s vs CP2 99 s（CFG 快约 15 s），但两者都不如单 die 75 s。4 die 的 CFG+CP（两组 CP=2）约 268 s，与直接 CP=4 相同，因此4 die 下 CP 更简单。
- 证据来自同一单 die/2 die 配置的实测、输出 PSNR/SSIM 和代理指标；状态用 `reproduced`：性能/质量已复现，但这是特定2 die/guidance 配置的替代路线，不声称最优或普适。

## Limits

- 仅验证 base 模型、guidance=3、2 die、720p/35 seg 与 480p/4 depth 的配置；distilled Edge/guidance 忽略场景不适用。其他 guidance 值、分辨率/步数/模态/更多 die 的纯 CFG 并行未测。
- 不是普适加速：4 步短任务 E2E 变慢（75→84 s），720p 长任务也略慢于 CP=2（411 vs 401 s）。吞吐目标仍应比较 DP，单条延迟通常 CP 更优；4 die CFG+CP 未优于 CP=4。
- 必须同时保留 cfg_parallel 标记并让 CP 组退化为 singleton；只改全局开关或只补一个模型实现会导致 rank 重复计算/不生效。仅 rank0 落盘/护栏，若改入口须保留这一约束。
- PSNR/SSIM 相对单 die，非 GPU 官方参考，也非 bit-exact；代理指标同档。此条不重复计算 CP/tokenizer/cache 的收益，也不把 PSNR 55 dB 当作真实世界质量绝对保证。
