<!-- description: Flora Rewarder 推理 NPU 侧经验。 -->

# Concepts

* [Flora Rewarder GDN prefill 的 solve_triangular 路径慢约 19×，改用显式前代](gdn-forward-substitution-for-slow-triangular-solve.md) - 纯 PyTorch GDN 路径从 solve_triangular 切到已有显式前代分支，并限定数值与适用范围。
* [显式前代后改用 FLA/Triton 近似 GDN，Rewarder prefill 单算子再快 1.41–1.81×](fla-triton-approximate-gdn-kernel.md) - 在已能运行的 Rewarder 纯 PyTorch GDN 路径上启用 FLA/Triton 内核，T=2822/3995 的 GDN 调用由显式前代 21.9/28.7 ms 降到 12.1/20.3 ms，但输出是近似的；300 集分数 298/300 相同，不能当作无损替换。
* [Qwen3.5 增量解码显式传 M-RoPE position_ids，避免缓存长度与单 token 错位](explicit-mrope-position-ids-for-incremental-decode.md) - 手写单 token greedy 循环在非空 KV cache 上调用 Qwen3.5 时，默认 position_ids 由整段 attention mask 生成，与长度 1 的输入不匹配；按三路 M-RoPE 显式传 cache 长度加 rope_delta 后 300 集可出分，但原始报错日志缺失，暂为 draft。
