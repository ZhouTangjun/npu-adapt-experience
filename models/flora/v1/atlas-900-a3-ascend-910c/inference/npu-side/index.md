<!-- description: Flora Rewarder 推理 NPU 侧经验。 -->

# Concepts

* [Flora Rewarder GDN prefill 的 solve_triangular 路径慢约 19×，改用显式前代](gdn-forward-substitution-for-slow-triangular-solve.md) - 纯 PyTorch GDN 路径从 solve_triangular 切到已有显式前代分支，并限定数值与适用范围。
* [accelerate.dispatch_model 多 die 前向出现层 16 指数放大与 NaN，改用手写连续层块流水线](replace-accelerate-dispatch-with-contiguous-layer-pipeline.md) - Rewarder 在 4 die 上使用 accelerate.dispatch_model 时 BF16 从层 16 起数值逐层放大并出现 NaN；改用手写连续层块 PP、只跨卡搬前向输入后恢复有效输出，300 集 score 与 4 副本 300/300 相同。
