<!-- description: Flora Rewarder 推理 CPU 侧经验。 -->

# Concepts

* [Captioner 内存帧直传跳过临时 PNG 往返，静态 4+4 非同窗观测 30.12→27.32 min](in-memory-frames-bypass-intermediate-png.md) - FLORA_INMEM_FRAMES=1 让解码后的帧按与 load_frames 相同的 resize 契约直接进 processor，省去中间 PNG 写回读与哈希；静态 4+4 非同窗观测 30.12→27.32 min、111/111 内容一致，但默认关闭且只验证单相机、空 instruction、batch=1。
