<!-- description: Flora Rewarder 推理 CPU 侧经验。 -->

# Concepts

* [Rewarder 预取 prepare 抛异常后仍补投下一集，避免后续任务级联 KeyError](prefetch-future-failure-does-not-cancel-remaining-jobs.md) - 原循环要等当前 future 的 result 成功后才预取下一集，一条坏视频使 pending 缺项，下一轮 pop(n-1) 抛 KeyError 把余下任务全标失败；改为先补投下一集再取当前结果，坏一条时 ok=3、failed=1，其余正常。
