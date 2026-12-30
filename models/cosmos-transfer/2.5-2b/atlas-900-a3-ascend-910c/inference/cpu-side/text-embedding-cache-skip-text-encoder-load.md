---
type: Experience
kind: optimization
id: cosmos-transfer/2.5-2b/atlas-900-a3-ascend-910c/inference/cpu-side/text-embedding-cache-skip-text-encoder-load
title: 固定 prompt 预计算文本嵌入并跳过 7B 编码器加载：CP8+tokenizer 的 E2E 199→143 s
summary: Cosmos-Transfer2.5-2B 每次推理都加载约 7B 的文本编码器，而单条固定 prompt 的嵌入只需前向一次；把 positive/negative BF16 嵌入落盘后设置缓存文件并跳过文本编码器权重加载，使 CP8+并行 tokenizer 的 E2E 199→143 s、加载 100→49 s，同配置输出 PSNR 49.43 dB。
model: cosmos-transfer
version: 2.5-2b
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: performance
status: verified
tags: [cosmos-transfer2.5, text-embedding-cache, qwen2.5-vl, text-encoder, cold-start, latency]
stack_npu: Ascend 910_9392 (Atlas 900 A3 / Ascend 910C; 1/2/4/8 dies)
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

- 场景：Cosmos-Transfer2.5-2B 多 die 单视角推理，固定 prompt 与 negative prompt 反复做 720p/35 步 seg 的基线/并行对照。7B 文本编码器（Qwen2.5-VL / Cosmos-Reason1）每次启动都要实例化并加载权重，8 die 时整个 load 约 100 s，其中编码器加载约 32 s；实际在线文本前向只需约 0.22 s。
- 单条推理中文本条件只依赖 prompt/negative prompt 与固定的编码器权重；重复启动没必要重复加载同一个 7B 模型。
- 目标：复用一次已计算的文本条件，降低固定 prompt 的启动/加载延迟，并核对生成质量不因缓存回归。

## Analysis

- 瓶颈不是文本编码本身，而是权重初始化/加载：实例化 7B 模型占去 load 中最大块（约 32 s）；每个 rank 都会创建文本编码器。
- 该模型推理所需文本条件为 positive/negative 两个 BF16 张量，形状各 `(1, 512, 100352)`；两份合计约 **205.5 MB**，远小于编码器权重/重新加载的开销，适合按 prompt 预先算好复用。
- 缓存不是由推理框架自动按内容寻址：文件名由用户显式传入，加载代码不会校验 prompt/negative/模型版本。复用的正确性前提是这些输入和编码器权重完全一致。
- 只有固定 prompt 的重复调用或批量/多配置对照受益；每条请求 prompt 都不同的在线服务无法直接命中。

## Change

- 在 `transfer2/inference/inference_pipeline.py` 的文本嵌入阶段增加可选落盘：正常计算 positive（及请求时的 negative）后，设置 `COSMOS_NPU_DUMP_TEXT_EMBEDDING_FILE=<path>` 时保存 `{"positive": ..., "negative": ...}` 到 CPU；分布式时仅 rank0 写文件。若请求了 negative 但缓存缺该键，加载时抛 `ValueError`，不静默替换。
- 下一次启动设置 `COSMOS_NPU_TEXT_EMBEDDING_FILE=<同一path>`：从文件读取正/负嵌入，转为 BF16 搬到当前设备并赋给 `neg_t5_embeddings`，跳过在线文本编码。
- 配合 `COSMOS_NPU_SKIP_TEXT_ENCODER=1`：`TextEncoder.__init__` 在权重加载前返回（仍创建 meta 模型并搬空到设备），避免载入 7B 权重。该开关必须与嵌入文件成对使用，否则后续 `compute_text_embeddings_online` 会失败。
- 一次 dump 例：单 die 480p/4 步 depth 带 dump 运行 85 s，得到约 205.5 MB 缓存；之后各 die 配置复用。若换 prompt、negative prompt、编码器版本或 dtype，应重新 dump。

## Verification

- **CP8 + 并行 tokenizer 的同配置对照**：不加缓存 E2E **199 s**、load 约 100 s；加嵌入缓存并跳过编码器后 E2E **143 s**、load **49 s**（约 1.39× 端到端、load 约 2×）。这是该组合配置的总收益，CP/tokenizer 的贡献见各自条目。
- **其他并行档位**：CP4 + tokenizer E2E 234→217 s；CP2 E2E 401→384 s、load 56→24 s。单 die 上文本编码器加载占比更高时同样受益，但绝对收益按启动方式/rank 数变化。
- **正确性回归**：同一配置、同一 prompt，缓存输出 vs 未缓存输出 PSNR **49.43 dB** / SSIM **.9926**（93 帧，BF16，轻微数值差异，不是逐位一致）。CP8+tokenizer+缓存 对单 die 的 PSNR 30.31 dB/SSIM .9523 仍属同档；未做与 GPU 官方参考的精度对齐。
- 负向缓存路径：只有带 negative prompt 的 dump 才写 `negative`；加载时检测缺键并报错，避免错误地复用正向条件。

## Limits

- 只验证了固定 prompt/negative 的同配置重复运行；换 prompt、negative、文本编码器权重/版本、dtype 或长度时必须重新生成缓存。加载器没有自动 hash/校验，文件名复用时由调用者负责匹配，错误复用会静默生成错误条件。
- 这是 CPU/主机侧预计算与加载路径优化，不是量化或模型蒸馏；只在文本编码器实际被跳过的路径收益。若进程复用编码器或每条 prompt 都不同，则无直接收益。
- `COSMOS_NPU_SKIP_TEXT_ENCODER=1` 与 `COSMOS_NPU_TEXT_EMBEDDING_FILE` 必须同时配置；只开跳过会使在线编码调用失败。缓存文件约 205.5 MB，需管理磁盘与多 prompt 命名；缓存后加载仍包含模型/图/VAE 等其余耗时。
- 本条比较的是同一配置的 E2E 与 load；不把 CP8 的 199→143 s 当作单次生成算力提升，也不把 4.78× 的组合加速重复归因。训练/多视角、其他文本编码器未验证。
