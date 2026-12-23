<!-- description: Flora Rewarder 推理 NPU 侧经验。 -->

# Concepts

* [Flora Rewarder GDN prefill 的 solve_triangular 路径慢约 19×，改用显式前代](gdn-forward-substitution-for-slow-triangular-solve.md) - 纯 PyTorch GDN 路径从 solve_triangular 切到已有显式前代分支，并限定数值与适用范围。
* [显式前代后改用 FLA/Triton 近似 GDN，Rewarder prefill 单算子再快 1.41–1.81×](fla-triton-approximate-gdn-kernel.md) - 在已能运行的 Rewarder 纯 PyTorch GDN 路径上启用 FLA/Triton 内核，T=2822/3995 的 GDN 调用由显式前代 21.9/28.7 ms 降到 12.1/20.3 ms，但输出是近似的；300 集分数 298/300 相同，不能当作无损替换。
* [标注角色切换加载 OOM：gc/empty_cache 未恢复，exit 42 交 supervisor 新进程重启](role-switch-oom-exit42-supervisor-restart.md) - TempSeg→Captioner 切换时 1 die 实测申请 50.96 GiB、仅 41.34 GiB free 而 OOM；close 已有 gc/empty_cache 后仍发生，唯一被证实有效的是捕获 switch 加载失败、exit 42 由 supervisor 起新进程恢复。不等于根除 OOM，初始加载仍未受保护。
