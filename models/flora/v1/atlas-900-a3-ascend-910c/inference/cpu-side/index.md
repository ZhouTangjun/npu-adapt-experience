<!-- description: Flora Rewarder 推理 CPU 侧经验。 -->

# Concepts

* [Rewarder rubric 的 --no-thinking opt-in：单集 job_s 401→6.2 s，10/10 可解析但仅 7/10 同分](rubric-no-thinking-decode-and-parser-fallback.md) - 在 rubric 用 chat template 关闭思考链并只在 no-thinking 模式整段回退解析，bf16/3072 同配置跨 run 的 10 集单集 job_s 均值 400.9→6.22 s、解析样本 20/30→30/30；7/10 同分、2 集由无效转有效、1 集变差且无 GT，不能叫更准。
