---
type: Experience
kind: fix
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/cpu-side/distilled-edge-experimental-checkpoint-loading
title: Distilled Edge 配置在 NPU 上加载失败：experimental 枚举、teacher stub 与 FP32 t-embed 策略
summary: Cosmos-Transfer2.5-2B 官方 distilled/general/edge（4 步）在 NPU 上依次遇到未枚举、import 期下载 teacher 权重（uvx 缺失）及 checkpoint 包装下 FP32 t_embedding 断言失败；开放 experimental 枚举、给 teacher 路径做 asset-map stub、覆盖 use_wan_fp32_strategy=False 后可运行。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: launcher
status: verified
tags: [cosmos-transfer2.5, distilled-edge, experimental-checkpoint, teacher-stub, fp32-strategy, launcher]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 1 die)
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

- 场景：Cosmos-Transfer2.5-2B 单视角 Edge 生成。官方提供 `distilled/general/edge` 的 4 步蒸馏权重；base 模型默认需要 35 步。已有一个 4.72 GB 的官方 distilled BF16 `.pt` 文件，希望在单 die Ascend 910_9392 上加载并验证质量/时延。
- 启动形式：`--model edge/distilled --checkpoint-path <distilled.pt>`。上游并非在所有配置下默认接受该模型，且在 NPU 上连续出现三个不同的阻断点；目标是把 distilled Edge 真正跑通，同时核对其与 base 35 步的质量档位。

## Analysis

- 枚举门：上游把 distilled 归为 experimental checkpoint；未设置 `COSMOS_EXPERIMENTAL_CHECKPOINTS=1` 时 `edge/distilled` 不在模型枚举里，因此在加载前即被拒绝。
- import 期 teacher 下载：`registry_transfer2p5.make_config()` 会 import 全部实验注册模块；其中 `experiments_dmd2_ac_predict2p5.py` 的 `_build_no_s3_run()` 在模块顶层调用 `get_checkpoint_path(teacher_load_path)`。这条权重路径指向 action-conditioned teacher，上游用 `uvx hf download` 获取；NPU 容器无 `uvx`，报 `FileNotFoundError: 'uvx'`。实际推理 `load_teacher_weights=False`，不会真正读取 teacher 权重，因此可以只把该 URI 映射到一个存在的本地目录作为 stub，避免 import 期下载。
- dtype 断言：实验模型 interactive 配置在 `checkpoint_wrapper` 内走 FP32 t-embedding 策略；NPU 上包装内 `torch.amp.autocast` 的结果变为 BF16，触发 `minimal_v4_dit.py` 的 `assert emb_B_T_D.dtype == torch.float32`。而同环境单独探针的 `torch.amp.autocast('cuda', dtype=torch.float32)` 本身可返回 fp32，因此疑似与 checkpoint 包装组合有关，未定位到更底层。现成规避是把 `model.config.net.use_wan_fp32_strategy=False`，让 t_embedder 按 BF16 路径构造；该改动是否无损未独立证明，只做质量回归。

## Change

- 启动时设置 `COSMOS_EXPERIMENTAL_CHECKPOINTS=1` 并把 `--model` 设为 `edge/distilled`，`--checkpoint-path` 指向本地官方 distilled Edge BF16 checkpoint。
- 在 `COSMOS_NPU_ASSET_MAP` 的 JSON 中，为 action-conditioned teacher 路径添加一条子串键（唯一标识 `cosmos_predict2_action_conditioned/.../cosmos_predict2p5_2B_reason_embeddings_action_conditioned`），值指向一个已存在的本地目录作为 stub；因为推理不加载 teacher，这只满足 import 期的路径解析，不引入 teacher 权重或下载。
- 启动参数/环境增加实验性覆盖：`COSMOS_NPU_EXP_OVERRIDES="model.config.net.use_wan_fp32_strategy=False"`，使 distilled 的 t-embedder 走 BF16 策略，避开上面的 FP32 断言。
- 以上均为运行配置/映射工作，不改模型权重、不训练蒸馏。该 recipe 只针对官方 `distilled/general/edge`；其他模态没有对应 distilled 权重。

## Verification

- 逐步对照：未设 experimental 时 `edge/distilled` 不可枚举；设置后首次尝试在 import 期因 `uvx` 缺失失败（`distilled_edge_480_s4_attempt1.log`）；加 teacher stub 后第二次尝试在 `assert emb_B_T_D.dtype == torch.float32` 失败（`attempt2`）；设 `use_wan_fp32_strategy=False` 后真实权重运行通过。
- **480p / 4 步 distilled Edge**：生成时间（含 VAE decode/写盘）25 s、E2E（含加载）66 s、peak allocated 42.12 GiB、sharpness 176.3、edge F1 0.881（prec .951 / rec .820）、consistency 0.881、warp 2.59。
- **720p / 4 步 distilled Edge**：生成 54 s、E2E 100 s、peak 42.12 GiB、sharpness 158.0、edge F1 0.871（.936 / .815）、consistency 0.873、warp 2.43。
- **质量对照（同一代理指标，非 GT）**：base 35 步 480p F1 0.894/sharp 174.8、720p F1 0.844/sharp 196.9；distilled 480 F1 差 −0.013 而 sharpness ≈，720 F1 高 +0.027、consistency 高、sharpness 低 39（略软）。说明 distilled 4 步质量大致处于 base 35 步同档，但不能写全面超过或无损；base 4 步的 F1 分别为 0.785/0.682，distilled 4 步优于 base 4 步。
- 时间对比：官方 base 35 步 E2E 480 235 s→distilled 66 s、720 683→100 s，约 3.6×/6.8×；生成时间 183→25 s、644→54 s。各数字来自同一单 die 的实测，不是与 H100 或跨机结论。

## Limits

- 仅在单 die Ascend 910_9392、CANN 8.5.1/torch_npu 2.7.1.post11 上验证，官方 distilled 当时只提供 Edge、只支持 93 帧；超过 93 帧有 warning 且非自回归训练，不能外推到 depth/seg/vis 或训练。
- `use_wan_fp32_strategy=False` 是绕开 FP32 断言的规避，底层 checkpoint wrapper/autocast 交互未定位；是否数值无损未证明，只有上述代理指标的同档比较，没有 GT 质量结论或独立复跑。
- teacher stub 仅因 `load_teacher_weights=False` 才成立；若启用 teacher 条件/训练/蒸馏，必须提供真实 teacher 资产，不能复用这个空 stub。4.72 GB distilled checkpoint 需实际存在且版本正确，本文不提供内部存储路径。distilled guidance 被忽略（CFG 已蒸馏进权重），不可与 base 的 CFG 行为直接混算。
