<!-- description: Flora Rewarder 推理 NPU 侧经验。 -->

# Concepts

* [Flora Rewarder GDN prefill 的 solve_triangular 路径慢约 19×，改用显式前代](gdn-forward-substitution-for-slow-triangular-solve.md) - 纯 PyTorch GDN 路径从 solve_triangular 切到已有显式前代分支，并限定数值与适用范围。
* [显式前代后改用 FLA/Triton 近似 GDN，Rewarder prefill 单算子再快 1.41–1.81×](fla-triton-approximate-gdn-kernel.md) - 在已能运行的 Rewarder 纯 PyTorch GDN 路径上启用 FLA/Triton 内核，T=2822/3995 的 GDN 调用由显式前代 21.9/28.7 ms 降到 12.1/20.3 ms，但输出是近似的；300 集分数 298/300 相同，不能当作无损替换。
* [Rewarder terminal 只量化 192 个 MLP Linear：HBM 51→35 GiB，单集 job_s 约降 7%](terminal-w8a8-mlp-quantization-for-memory-and-latency.md) - terminal 是 prefill 主导负载，把 64 层 MLP 的 gate/up/down 共 192 个 Linear 转为 W8A8，显存 51.0→35.0 GiB、300 集 job_s 均值约降 7.1%；整数分 293/300 相同但概率/连续奖励大量变化，不是精度提升或输出等价。
