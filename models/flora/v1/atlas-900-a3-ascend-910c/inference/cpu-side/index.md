<!-- description: Flora Rewarder 推理 CPU 侧经验。 -->

# Concepts

* [某版自研 WGO 评测 IoU/吸附/匹配偏差让 F1 虚高，改归档官方脚本并同时标清四种聚合口径](official-wgo-eval-protocol-and-aggregate-labels.md) - 同一批 111 条预测在某版自研脚本中因 IoU 用普通并集、强制吸附 gold 边界和按 gold 贪心，三源等权 macro 被算到 57.53%；原样归档官方 eval_wgo.py 并按其跨度并集/边界扩展/全局贪心重算，官方 pooled micro 34.4458、pooled macro 46.4415、三源等权 macro 46.9740、micro 44.6769，旧值作废。
