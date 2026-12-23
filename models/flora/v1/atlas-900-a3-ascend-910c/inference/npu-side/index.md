<!-- description: Flora Rewarder 推理 NPU 侧经验。 -->

# Concepts

* [Flora Rewarder GDN prefill 的 solve_triangular 路径慢约 19×，改用显式前代](gdn-forward-substitution-for-slow-triangular-solve.md) - 纯 PyTorch GDN 路径从 solve_triangular 切到已有显式前代分支，并限定数值与适用范围。
* [显式前代后改用 FLA/Triton 近似 GDN，Rewarder prefill 单算子再快 1.41–1.81×](fla-triton-approximate-gdn-kernel.md) - 在已能运行的 Rewarder 纯 PyTorch GDN 路径上启用 FLA/Triton 内核，T=2822/3995 的 GDN 调用由显式前代 21.9/28.7 ms 降到 12.1/20.3 ms，但输出是近似的；300 集分数 298/300 相同，不能当作无损替换。
* [FLA 读不到 192 KiB UB 而回退 64 KiB，显式告知容量后单算子 20.4→12.2 ms](fla-ub-capacity-override-avoids-64kib-fallback.md) - Ascend 910 的 venv 中 FLA 因无法导入 tbe 把 UB 容量回退为 64 KiB；在导入 FLA 前设置 ASCEND_UB_CAPACITY_BITS=1572864，T=3995 的 GDN 单算子 20.4→12.2 ms，原始日志仅确认 absmax 相同。
