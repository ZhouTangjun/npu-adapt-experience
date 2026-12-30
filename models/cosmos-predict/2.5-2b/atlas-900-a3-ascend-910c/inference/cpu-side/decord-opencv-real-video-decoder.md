---
type: Experience
kind: fix
id: cosmos-predict/2.5-2b/atlas-900-a3-ascend-910c/inference/cpu-side/decord-opencv-real-video-decoder
title: 多视角本地数据集必须真解码：把 decord fail-loud 桩换成 OpenCV 兼容实现
summary: Transfer 的 decord shim 在构造 VideoReader 时即报错，Predict2.5 的 auto/multiview 会实际调用 VideoReader 读7路视频，因此必须在CPU数据侧实现get_avg_fps/get_batch/asnumpy等真实解码；OpenCV版本实测128帧/30fps/720×1280并支撑7视角480p运行。
model: cosmos-predict
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: data
status: verified
tags: [cosmos-predict2.5, decord, opencv, multiview, dataset, fallback]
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

- 场景：Cosmos-Predict2.5-2B 的 auto/multiview 7视角推理，本地多视角资产以 mp4 提供，数据加载代码会调用 `decord.VideoReader` 读取视频、取平均帧率并批量取帧。
- NPU 环境没有 CUDA decord；Transfer2.5 只走预计算控制视频，其 shim 故意在构造时报错，不能被 Predict 的多视角数据路径复用。
- 目标：在不安装 CUDA 依赖的前提下，用 CPU 侧真实视频解码支持该路径并可复验帧数、帧率、像素尺寸。

## Analysis

- 真实调用不是单纯的 import：需要 `VideoReader(...).get_avg_fps()`、`get_batch(indices).asnumpy()`、`len`/index；fail-loud桩会让7视角数据集在数据加载处直接失败。
- OpenCV 读取 mp4 为RGB帧数组即可提供这些接口（bytes/BytesIO/Path 输入）；decord是CPU数据依赖，解码在host完成，不需要NPU算子。
- 该变化只替换不可用的CUDA-only依赖，不改变模型或数据内容；输入视频的真实帧数/宽高/fps需与上游一致。

## Change

- `npu_compat/shims/decord/__init__.py` 从 import/构造报错桩改写为 OpenCV CPU 解码实现：`VideoReader`读入全部帧，提供 `get_avg_fps()`、`get_batch(indices).asnumpy()`、`len`、索引，输入bytes/BytesIO/Path。
- 保持读取RGB、帧序和 fps 的语义；不修改上游数据加载器或视频内容。
- 此 shim 不启用CUDA/GPU解码；不把decord的模拟对象伪装成NPU算子。

## Verification

- OpenCV shim 读取真实本地视频：**128 帧 / 30 fps / 720×1280**，`get_batch` 返回对应像素数组；在 auto/multiview 的7路视频加载中被实际使用。
- 使用该 shim 的 auto/multiview 7视角×29帧/视角、480p、4步运行 **exit 0、172 s**，输出203帧；没有 shim 时在VideoReader构造处失败。
- 自检/运行均同容器真实NPU路径；原始贡献者实测，无独立机器复跑。

## Limits

- 只实现该多视角路径所需的decord API子集，不保证decord全部高级功能/性能；大视频全量读入更耗host内存，未测极长视频。
- 该CPU实现用于本地数据加载，与NPU加速/模型质量无关；480p是模型非官方训练分辨率，本条只证明数据路径可运行，不给画质结论。
- 只验证了列出的128帧/30fps样本及auto/multiview运行；其他编码、分辨率、损坏视频和流式访问未测。必须使用真实输入视频，不应把fail-loud桩当数据读取器。
