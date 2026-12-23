<!-- description: Flora Rewarder 推理 CPU 侧经验。 -->

# Concepts

* [Captioner 角色从静态分片改为队列深度反馈双向调度，276.0→81.3 min 但 die 数从 3 变 4](queue-depth-feedback-dynamic-role-scheduling.md) - 动态 daemon 按队列深度、在飞任务和冷却决定 die 在 TempSeg 与 Captioner 间双向切换；归档 run 从 B2 静态 276.0 min 降到 81.35 min、111/111，但同时增加 die、由排空后串行改为边产边消，不能把 −70.5% 全归调度。
