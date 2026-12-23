<!-- description: Flora Rewarder 推理 CPU 侧经验。 -->

# Concepts

* [标注中间 PNG 无损压缩级别 6→1，128 帧编码 68.26→16.48 s、8 die 端到端 39.95→35.45 min](png-lossless-level-6-to-1-for-intermediate-frames.md) - 中间帧 PNG 马上被读回解码，把 zlib 压缩从 PIL 默认 6 降到无损 1，128 帧编码 68.26→16.48 s、体积仅 +7%；8 die 111 条 39.95→35.45 min 且内容字段一致，但 PNG 字节哈希会变。
