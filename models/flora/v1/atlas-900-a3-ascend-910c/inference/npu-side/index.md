<!-- description: Flora Rewarder 推理 NPU 侧经验。 -->

# Concepts

* [Flora Rewarder GDN prefill 的 solve_triangular 路径慢约 19×，改用显式前代](gdn-forward-substitution-for-slow-triangular-solve.md) - 纯 PyTorch GDN 路径从 solve_triangular 切到已有显式前代分支，并限定数值与适用范围。
* [显式前代后改用 FLA/Triton 近似 GDN，Rewarder prefill 单算子再快 1.41–1.81×](fla-triton-approximate-gdn-kernel.md) - 在已能运行的 Rewarder 纯 PyTorch GDN 路径上启用 FLA/Triton 内核，T=2822/3995 的 GDN 调用由显式前代 21.9/28.7 ms 降到 12.1/20.3 ms，但输出是近似的；300 集分数 298/300 相同，不能当作无损替换。
* [Rewarder dense 开启 W8A8 后 5/5 输出漂移，过程奖励保持 bf16、不要沿用 terminal 量化](dense-reward-w8a8-output-drift-keep-bf16.md) - dense 过程奖励在 bf16 与 W8A8 下各自 100% 确定，但同输入跨精度 5/5 条都有字段变化、4/5 质量串改变、mean 最大下降 0.6503；没有 GT，不能叫“更不准”，但已足以建议 dense 保持 bf16、不要沿用 terminal 量化，尚未做代码级强制禁用。
