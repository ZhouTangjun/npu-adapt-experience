<!-- description: Flora Rewarder 推理 CPU 侧经验。 -->

# Concepts

* [Rewarder dense 20 条按历史任务成本做 LPT 分片，离线 makespan 317.4→250.1 s、实测 wall 247 s](lpt-cost-aware-sharding-for-rewarder-batches.md) - 让每条任务按上轮 job_s 作成本（个别缺失用已见最大 job_s 兜底；历史覆盖不足才退回视频字节数），降序贪心分给当前最轻副本；dense 20 条离线 makespan 317.4→250.1 s，随后同配置落盘 wall 247 s、20/20 成功。仅 dense 小批实测，rubric 的预测收益不算证据。
