<!-- description: Flora Rewarder 推理 CPU 侧经验。 -->

# Concepts

* [MFU 分母误用 prefill 形状峰值 337 TFLOPS，改实测稠密 GEMM 319.3 后 terminal 为 26.6%](mfu-denominator-dense-gemm-peak.md) - 旧报告把 prefill M=4096 的单个 in_proj_qkv 算子测值 337 TFLOPS 当作本卡 GEMM 峰值；实测 bf16 稠密 GEMM 8192³=295.4、16384³=319.3，采用最高中位 319.3 作代理分母，terminal MFU 由 25.2% 改为 26.6%。这是归一化纠正，不是性能提升，工具链仍有旧值故 draft。
