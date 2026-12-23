<!-- description: Flora Rewarder 推理 CPU 侧经验。 -->

# Concepts

* [Rewarder 并行合并只产出 98/111 却 exit 0，按期望 ID 补跑已生效但仍有覆盖残洞](incomplete-reward-merge-silent-loss.md) - 某个副本因设备占用 OOM 没产出分片时，旧合并直接跳过缺片并打印 98/111、errors 0、exit 0；新驱动按 order.txt 校验期望 ID、缺 13 条自动补跑并到 111/111。但旧 error 行可覆盖补跑成功、非缺件合并失败仍可能 exit 0，故本条只标 draft。
