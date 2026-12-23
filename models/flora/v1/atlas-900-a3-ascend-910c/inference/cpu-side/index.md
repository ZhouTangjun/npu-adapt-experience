<!-- description: Flora Rewarder 推理 CPU 侧经验。 -->

# Concepts

* [Captioner 错峰角色切换限制并发加载，8 die 从 35.45 降到 28.75 min，但收益不能全归错峰](stagger-captioner-role-switches-with-max-caption-dies.md) - 8 die 动态标注中限制同时切入 Captioner 的 die 数，切换 21→4、加载 1168→590 die-s、墙钟 35.45→28.75 min；同一轮还修了预取线程 PNG level，未做析因实验，只能作为复现的配置级优化。
