---
type: Experience
kind: fix
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/cpu-side/local-asset-map-for-s3-checkpoints
title: 上游配置把 VAE/文本编码器写死在 s3:// 路径，checkpoint_db 优先本地资产映射才能离线加载
summary: Cosmos-Transfer2.5-2B 的推理配置用 s3://bucket/... 指向 Wan VAE、Qwen tokenizer 与 Reason1 文本权重；在离线 NPU 容器里通过 COSMOS_NPU_ASSET_MAP 让 checkpoint_db 的下载入口先返回已有本地路径，真实权重四模态端到端加载通过。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: data
status: verified
tags: [cosmos-transfer2.5, checkpoint-db, asset-map, offline, s3, local-weights]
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

- 场景：Cosmos-Transfer2.5-2B 单视角推理在离线/受限出口的 NPU 容器运行。模型权重、Wan VAE、Qwen2.5-VL tokenizer 和 Cosmos-Reason1-7B 文本编码器已在本地（或由 HF 缓存预置），但上游配置仍写 `s3://bucket/cosmos_diffusion_v2/...`、`s3://bucket/cosmos_reasoning1/...` 等 URI。
- 问题：上游 `checkpoint_db` 对这些 URI 走远程下载/托管缓存路径；离线容器没有 S3 凭据/出口，会卡在下载或找不到资产。直接逐个编辑上游 S3 URI 会把本地路径混进模型配置，也难覆盖同一资产的多种 URI。
- 目标：集中把上游资产 URI 映射为本机已有文件/目录，并在映射未命中时保持上游原有行为。

## Analysis

- 资产不只是主 checkpoint。实测加载链还解析：Wan2.1 VAE/tokenizer、Qwen2.5-VL tokenizer 目录，以及 `cosmos_reasoning1` 的 Reason1-7B 权重目录。同一个文本模型在配置中可能由多个不同 S3 前缀指向。
- 这些下载入口在 `imaginaire/utils/checkpoint_db.py` 的 `download_checkpoint` / `get_checkpoint_path` 与 `CheckpointFileHf.download` / `CheckpointDirHf.download`；在这里统一拦截，可以同时覆盖文件与目录，而不需要修改模型的 S3 字符串。
- 映射键如果用完整 S3 URI 很脆弱；用**唯一资产片段子串**（如 `Wan2.1_VAE.pth`、`Qwen/Qwen2.5-VL-7B-Instruct`）匹配更易维护。部分依赖（例如直接 `transformers.from_pretrained("google/siglip2-...")`）不经 checkpoint_db，必须靠 `HF_HOME` 缓存 + `HF_HUB_OFFLINE=1`。
- 这是推理数据/权重装载路径的 CPU 侧适配，不是 NPU 算子或模型算法改动。

## Change

- `npu_compat/assets.py` 新增 `resolve_local_asset(uri)`：从 `COSMOS_NPU_ASSET_MAP`（JSON 文件）或 `COSMOS_NPU_ASSET_MAP_JSON`（JSON 字符串）读映射；按插入顺序做子串匹配，命中且本机路径存在时返回本地路径，否则返回 None 走上游逻辑。日志只打印映射命中/缺失，不写入凭据。
- 在上游 `checkpoint_db.py` 的两个下载入口及 `CheckpointFileHf.download` / `CheckpointDirHf.download` 里优先调用该解析；`npu_compat.assets.install_asset_overrides()` 在 bootstrap 时预加载映射。
- 配置文件键值使用本机/容器内的普通路径，示例（路径为占位）：

```json
{
  "Wan2.1_VAE.pth": "/models/Cosmos-Predict2.5-2B/tokenizer.pth",
  "Qwen/Qwen2.5-VL-7B-Instruct": "/models/Cosmos-Reason1-7B",
  "cosmos_reasoning1/sft_exp700": "/models/Cosmos-Reason1-7B",
  "nvidia/Cosmos-Guardrail1": "/models/Cosmos-Guardrail1"
}
```

- 运行前设置 `COSMOS_NPU_ASSET_MAP=/path/asset_map.json`；不通过 checkpoint_db 的模型则预置 `HF_HOME` 并设 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。主 checkpoint 仍用推理 CLI 的 `--checkpoint-path` 显式指向本地文件。

## Verification

- 单 die 真实 NPU 运行日志中，启动阶段依次出现 `[npu_compat] 资产映射命中：s3://bucket/...Wan2.1_VAE.pth -> ...tokenizer.pth`、Qwen tokenizer 路径与 `s3://bucket/cosmos_reasoning1/.../iter_000016000/model/ -> ...Cosmos-Reason1-7B`；全部为本地已有路径，随后进入加载而不触发 S3 下载。
- 在 `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` 条件下，depth / edge / seg / vis 四个模态 480p×93 帧×4 步**全部 exit 0**（71–81 s，峰值 allocated 29.81 GiB）；depth 720p×93 帧×4 步 exit 0（132 s，38.84 GiB），真实文本编码器与 VAE 均正常参与。
- 使用同一本地映射后，打开 guardrail 的 480p/4 步 depth 也完成，81 s、peak 34.30 GiB，说明 Guardrail1 的 HF 目录映射同样生效。
- 证据是原始启动日志的映射命中行与真实权重端到端 exit 0；没有做跨机/跨版本下载镜像，也未测试在线 S3 可用时是否应优先本地映射。

## Limits

- 仅覆盖经 `checkpoint_db` 的资产路径；绕过它的 `transformers.from_pretrained` 等仍必须靠标准 HF 离线缓存或本地目录，不能只设置 asset map。其他自定义下载器同样未覆盖。
- 子串匹配按 JSON 插入顺序，键过宽可能误匹配多个 URI；应使用对目标资产唯一的片段，并逐一核对日志。命中但本地路径不存在时当前实现只告警并回退上游，可能重新触发离线下载失败。
- 映射目标是运行环境内已有且版本匹配的公开模型文件；本条不提供权重下载地址/凭据，也不改变模型版本或许可。未验证不同模型版本的二进制兼容性；不要把它当性能优化或跨环境完全离线方案。
