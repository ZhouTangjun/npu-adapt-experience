<!-- description: Flora Rewarder 推理 CPU 侧经验。 -->

# Concepts

* [外挂 daemon 的 Session 常驻两阶段综合观测：wall 4.3→2.77 h，旧 1.46× 成功数口径有误](session-residency-two-stage-annotation-pipeline.md) - 每个标注任务重启进程会反复付 TempSeg/Captioner 加载成本；外挂 daemon + 进程内 Session wrapper 的两阶段常驻方案观测到 4.3→2.77 h，但捆绑队列、角色分工与 supervisor，旧 64 条成功含过期金丝雀输出，且生产 CLI 无全量日志，故仅 draft。
