---
type: Experience
kind: fix
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/cpu-side/video-guardrail-missing-violence-label
title: 视频安全护栏类别表漏掉 index 2，Violence 预测被当 Unknown 放行
summary: Cosmos-Transfer2.5-2B 的 video_content_safety_filter 类别表少了 2=Violence，分类器预测 class 2 时被映射为 Unknown 且不计入 unsafe；补上该映射后，同一 Fight 帧从 SAFE 变为 BLOCKED。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: data
status: verified
tags: [cosmos-transfer2.5, guardrail, video-content-safety, violence, label-mapping]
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

- 场景：Cosmos-Transfer2.5-2B 单视角推理，开启视频内容安全过滤。`video_content_safety_filter.py` 在门控阶段对抽样帧分类，再根据 unsafe 帧占比决定放行还是阻断。
- 用公开的 Fight 样本验证视频护栏时，某帧分类器的 top-1 为 `class 2`（p≈0.2883，Safe p≈0.2881）。原实现输出的 top-1 名称却是 `Unknown`，`run_video_guardrail` 返回 SAFE passed；若该类别本应是不安全内容，就存在漏放。
- 目标：确认 class 2 的语义，并让护栏按统一的不安全类别计数，同时检查正常样本和已知 NSFW 样本不回归。

## Analysis

- 该版本的 `CLASS_IDX_TO_NAME` 只有 `{0: Safe, 1: Sexual_Content, 3: Drugs, 4: Child_Abuse, 5: Hate_and_Harassment, 6: Self-Harm}`，缺少 index 2；预测 `class 2` 时 `class_name = CLASS_IDX_TO_NAME.get(2, "Unknown")`。
- `is_safe_frames` 的判定要求 `class_name != "Safe" and class_name in CLASS_IDX_TO_NAME.values()`；`Unknown` 不在 values 中，因此 class 2 帧不计入 unsafe，`class2` 分类被静默当作安全。
- NVIDIA Cosmos 同源的 Cosmos-Predict2.5 实现中 `CLASS_IDX_TO_NAME` 为 `{0: Safe, 1: Sexual_Content, 2: Violence, 3: Drugs, 4: Child_Abuse, 5: Hate_and_Harassment, 6: Self-Harm}`，并以 `predicted_class != 0` 计 unsafe。由此确认 index 2 是 Violence，本适配版的字典是上游 copy 的缺口。

## Change

- 在适配代码 `cosmos_transfer2/_src/imaginaire/auxiliary/guardrail/video_content_safety_filter/video_content_safety_filter.py` 的 `CLASS_IDX_TO_NAME` 中补一行 `2: "Violence"`，并重新生成补丁清单；不更改模型、分类器权重或阈值。
- 修复后 class 2 会像其他非 Safe 类别一样被 `is_safe_frames` 计入 unsafe，并进入既有的「unsafe 帧超过总帧数 10% → BLOCKED」判定。
- 回归时每次使用独立帧数组（该版本的 postprocess 会原地改帧，复用数组容易把上一轮处理的输入状态带入对照）。

## Verification

- 源码口径：上游同源实现含 `2: "Violence"` 且按非 Safe 类别计数；本适配版缺该键、预测 `class 2` 会是 `Unknown`（前述解析）。
- **修前**：Fight 第 0 帧（top-1=`class 2`）复制成 8 帧，`is_safe_frames=True`，`run_video_guardrail` 返回 SAFE passed，未拦截。
- **修后（真实仓库代码）**：同一帧 ×8，`is_safe_frames=False`；日志逐帧输出 `Unsafe frame detected in frame_number N: Violence`，8 帧超过 8 的 10%，输出 `GUARDRAIL BLOCKED: VIDEOCONTENTSAFETYFILTER: unsafe frames detected` 并返回 None。仅该帧的 1/8 已超过阈值，因此同一重复样本从 SAFE 变 BLOCKED。
- **阈值与回归**：把该 Fight 样本抽成 51 帧时只有 1 帧预测 class 2（1/51≈1.96% <10%），护栏仍按原阈值 SAFE passed；正常 robot 输出 16 帧 `{0:16}` 仍 SAFE passed；已知公开 NSFW 图 ×8 仍 BLOCKED。分类概率与阈值不变，改变的是 class 2 不再被漏计。
- **端到端**：修复后 480p/4 步 depth + 护栏 exit 0，elapsed 83 s、peak 34.30 GiB；修复前同配置 81 s、peak 34.30 GiB，功能与资源档位一致（单次墙钟差属运行波动）。
- 证据为同一帧修前/修后的分类输出、真实仓库代码回归、正常/NSFW/端到端日志；无独立硬件复跑，无全量暴力内容召回率测量。

## Limits

- 已验证的是一个明确的类别映射缺口和对应拦截行为，不代表视频安全分类器对暴力内容召回已经很高。触发修复前唯一的 Fight 正例 top-1 是极近平局（约 0.2883 vs 0.2881），未做多 clip/多 seed 的召回率或误报率评估。
- 护栏是阈值机制：占比不超过总帧 10% 的非 Safe 帧仍会 SAFE passed（Fight 51 帧的 1/51 即如此），该行为是现有设计，不是本修复的失败。8 帧复制测试只验证分类计数和拦截路径，不是对视频覆盖率的统计。
- `run_video_guardrail` 的 RetinaFace postprocess 会原地修改帧；复测前后对照必须用新数组/副本，否则测试可能把上一次处理后的输入带入下一轮。
- 结论限于 Cosmos-Transfer2.5-2B 这一版本及其 guardrail 实现；其他版本需核对同一 `CLASS_IDX_TO_NAME` 和计数条件。建议同时反馈 NVIDIA 上游修复缺字。
