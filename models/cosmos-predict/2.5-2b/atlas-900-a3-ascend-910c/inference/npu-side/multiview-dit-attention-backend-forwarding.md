---
type: Experience
kind: fix
id: cosmos-predict/2.5-2b/atlas-900-a3-ascend-910c/inference/npu-side/multiview-dit-attention-backend-forwarding
title: 多视角 DiT 的 Attention/I2VCrossAttention 漏传 backend，回落到不存在的 TransformerEngine
summary: Predict2.5 的多视角与相机 DiT 在 MultiViewCrossAttention、dit_multiview_camera(.ar) 构造 Attention/I2VCrossAttention 时没有传 backend，缺省 transformer_engine 在 NPU 立即报 DotProductAttention 不可用；把调用方的 backend 继续传下去，auto/multiview 与 robot 3视角路径均通过。
model: cosmos-predict
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: operator
status: verified
tags: [cosmos-predict2.5, multiview, camera-dit, attention-backend, transformer-engine, fix]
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

- 场景：Predict2.5-2B 的多视角推理：robot/multiview-agibot 3视角，以及 auto/multiview 7视角。环境无 TransformerEngine（TE）NPU实现，使用适配层的 torch/minimal_a2a 后端。
- 在这些路径构建网络时出现 `DotProductAttention` shim/TE不可用错误；单视角 base 不触发，因此容易被误认为多视角权重/算子问题。
- 目标：让调用方选择的 backend 在所有多视角注意力层一致生效。

## Analysis

- `predict2_multiview/networks/multiview_dit.py` 的 `MultiViewCrossAttention(...)` 未传 `backend`，缺省 `transformer_engine`；
- `camera/networks/dit_multiview_camera.py` 与 `dit_multiview_camera_ar.py` 的 `Attention(...)`/`I2VCrossAttention(...)` 也有同类漏传（image_context_dim分支）。模型构造阶段会创建这些层，即使推理时只走torch路径也会先因默认TE项失败。
- 这是注意力接线 bug，不是TE shim数值错误或NPU缺算子；正确修复是透传已有 backend，而不是为这些调用启用TE或修改权重。

## Change

- `predict2_multiview/networks/multiview_dit.py`：给 `MultiViewCrossAttention` 构造补 `backend=backend`（上层已收到的值）。
- `camera/networks/dit_multiview_camera.py` 与 `_ar.py`：把 `Attention` 与 `I2VCrossAttention` 调用的 `backend=backend`补齐（包括 image_context 分支）。
- 保留非多视角单视角路径不变；不改变模型权重、注意力数学或选定后端。这样 NPU上仍用torch/minimal_a2a，TE仅作为不可用依赖的shim。

## Verification

- 修前：构造多视角网络时走到TE `DotProductAttention` 并报NPU不可用；补backend后同一配置进入 torch/minimal_a2a并完成。
- **robot/multiview-agibot**：720p×93帧×3视角、4步、单die **exit0、872 s**（约196.95 s/it）、输出1280×2112/30fps/93帧；权重加载+三视角网络构建通过。
- **auto/multiview**：7视角×29帧、480p、4步、单die exit0、172 s、203帧；两个不同多视角实现均经过backend修复路径。
- 两段运行是实际NPU输出，不是只 `import` 或 dry-run；原始贡献者实测，无独立硬件复跑。

## Limits

- 只验证以上两个入口和所列配置；其他相机/视频模型配置、训练、TE原生路径未测。robot multiview4步画质偏糊，只有能运行/结构合理结论，不宣称画质。
- 该条是shape/调用链修复，性能数字用于证明完成端到端，不是多视角加速比；不要把它和 Transfer 单视角的I2V backend修复混为同一组证据。
- 若其他版本已在上层默认传backend，补丁可能不再需要；若还有未覆盖的Attention子类，需重新实例化检查。未知后端仍需显式报错而非静默回退。
