---
type: Experience
kind: fix
id: cosmos-predict/2.5-2b/atlas-900-a3-ascend-910c/inference/cpu-side/action-conditioned-mediapy-ffmpeg-vsync
title: action-cond 画视频因 ffmpeg 9 移除 -vsync 失败：mediapy 改用 fps_mode passthrough
summary: Predict2.5 robot/action-cond 使用 mediapy 1.2.7 写 mp4，其 ffmpeg 参数 -vsync 0/vfr 在 ffmpeg 9 已被移除，且容器最初没有 ffmpeg；用 venv imageio_ffmpeg 提供可执行文件并在独立 mediapy 副本把参数换为 -fps_mode passthrough/vfr 后，官方 basic 示例回0、68 s、37帧20fps。
model: cosmos-predict
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: environment
status: verified
tags: [cosmos-predict2.5, action-conditioned, mediapy, ffmpeg, vsync, environment]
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

- 场景：Cosmos-Predict2.5-2B `2B/robot/action-cond` 官方 basic 示例，256×320、chunk=12、guidance=0、seed0、num_steps默认35（实际流程输出37帧/20fps）；模型前向完成后在写 mp4 的媒体编码阶段失败。
- 容器最初缺少 `ffmpeg` 可执行文件；补齐后 `mediapy 1.2.7` 仍以 `-vsync 0/vfr` 调 ffmpeg，而目标环境的 ffmpeg 9 已移除 `-vsync`，退出非0。
- 目标：让这个模型的 action-conditioned 输出真正落盘且可被 cv2 读回；不改模型权重/动作前向。

## Analysis

- 这是外层媒体I/O依赖不兼容，不是 NPU kernel/模型问题：action-cond 的推理在视频写出阶段失败。
- `imageio_ffmpeg` 已随venv提供可执行文件；先将它软链成PATH中的 `ffmpeg`，解决“找不到二进制”。
- ffmpeg 9用 `-fps_mode passthrough|vfr` 替代旧 `-vsync 0|vfr`。不能修改共享venv安装的mediapy影响其他任务，复制到项目旁路 `pylib/mediapy` 并前置PYTHONPATH，只替换该参数映射，保持其余写视频行为。
- 风险是其他旧ffmpeg版本可能不理解新选项；本条环境是ffmpeg9，需在Limits限制。

## Change

- 容器/任务环境：用venv的`imageio_ffmpeg`二进制建立 `ffmpeg`软链/可执行入口，并将项目旁路库路径前置`PYTHONPATH`。
- 复制`mediapy`到独立目录，把其ffmpeg参数中 `-vsync 0`/`-vsync vfr` 对应替换为 `-fps_mode passthrough`/`-fps_mode vfr`；不改共享venv原件。
- 不改Predict2.5 action-cond代码、权重或模型输出内容；只修复媒体编码启动。

## Verification

- 修前：缺ffmpeg或 `Unrecognized option 'vsync'` 导致视频写盘失败；补齐后可执行但媒体阶段仍报错，说明两者是连续阻塞。
- 修后：action-cond basic示例 **exit0、68 s**，输出 `0_chunk.mp4` **37帧 /256×320 /20 fps**，cv2可读；画面为厨房灶台/锅/红椒等合理结构。
- 模型此前动作条件前向已通过；本修复只验证到媒体写出成功。原始贡献者单机实测。

## Limits

- 仅验证该action-cond basic单样本、默认35步/chunk12、FFmpeg9 + mediapy1.2.7 环境；其他ffmpeg版本（可能仍用-vsync）、其他codec/帧率/分辨率未测，不能无条件替换该参数。
- 只证明能运行且可解码成视频，不是动作质量/任务成功率；robot policy另需模拟器，不在本条。不要把媒体依赖修复写成NPU加速。
- 该修复不改共享venv，靠每任务旁路和PATH；若容器重建，链接/旁路package需重建。输出37帧与chunk12的实际输出长度由上游流程决定，不由本条修改。
