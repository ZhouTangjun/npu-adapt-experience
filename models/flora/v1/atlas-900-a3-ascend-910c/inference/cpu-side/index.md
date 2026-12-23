<!-- description: Flora Rewarder 推理 CPU 侧经验。 -->

# Concepts

* [Rewarder 并行脚本覆盖外层设备选择，DEV_BASE/LIST 已让首轮运行可用但驱动与补跑仍未统一](child-launchers-overwrite-device-visibility.md) - 子进程写死 ASCEND_RT_VISIBLE_DEVICES=0..N−1 会覆盖外层排除坏 die 的设置；新增 FLORA_DEV_BASE/FLORA_DEV_LIST 后 base=1 或列表 0,2..7 的 7 副本达到 111/111、零补跑。但生产驱动与补跑仍不传/不认这些变量，暂为 draft。
