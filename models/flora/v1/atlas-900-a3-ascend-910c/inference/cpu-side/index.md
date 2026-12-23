<!-- description: Flora Rewarder 推理 CPU 侧经验。 -->

# Concepts

* [Rewarder 多 die 并行选择：整模型放得下时用数据并行提吞吐，PP2×2 仅作 4 相机 rubric 的容量探针](rewarder-parallelism-pipeline-capacity-data-parallel-throughput.md) - terminal 与 dense 的每卡可容纳完整副本，4 副本×1 die 数据并行实测 159/247 s 完成全量；4 相机 rubric 的 PP2×2 只有单集、0 个有效解析样本的 job_s 探针，不能当作已验证吞吐或正确性。
