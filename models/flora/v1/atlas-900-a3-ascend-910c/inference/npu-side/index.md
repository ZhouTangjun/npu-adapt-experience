<!-- description: Flora Rewarder 推理 NPU 侧经验。 -->

# Concepts

* [Flora Rewarder GDN prefill 的 solve_triangular 路径慢约 19×，改用显式前代](gdn-forward-substitution-for-slow-triangular-solve.md) - 纯 PyTorch GDN 路径从 solve_triangular 切到已有显式前代分支，并限定数值与适用范围。
* [显式前代后改用 FLA/Triton 近似 GDN，Rewarder prefill 单算子再快 1.41–1.81×](fla-triton-approximate-gdn-kernel.md) - 在已能运行的 Rewarder 纯 PyTorch GDN 路径上启用 FLA/Triton 内核，T=2822/3995 的 GDN 调用由显式前代 21.9/28.7 ms 降到 12.1/20.3 ms，但输出是近似的；300 集分数 298/300 相同，不能当作无损替换。
* [Rubric 跨任务合并 KV cache 批解码仅 4 步 token 一致，150 步第 7 步发散](rubric-cross-job-kv-cache-merge-batching-probe.md) - 探针把两个 rubric 作业的 KV 与 GDN 状态克隆后沿 batch 合并，4 步 argmax 无 token 差异但 logit 差 1.10；150 步时一个作业第 7 步翻转并级联，未合并且同批宽的对照也同点翻转；仅 draft，未进生产。
