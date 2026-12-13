# M3.2 W4A8 single-dispatch/single-combine global-K32

最终状态：`NOOP_AFTER_RECALIBRATION`  
成本模型：`SPLIT_PATH_PARTIAL`  
Overlap：`OVERLAP_UNSAFE`

- 主专家与副本共享同一次 DeepEP dispatch/combine。
- 272 个通信专家，每 rank 16 主专家 + 1 replica 槽。
- 3 个真实 action 完成 5 次 8K A/B；16K/32K output token IDs 与原路径一致。
- 真实成本 gate 后：0 ACCEPT / 2187 REJECT / 43 DEFER，K_used=0。
- 未执行全模型 install。

报告：`REPORT/M3_2_SPLIT_PATH_REPORT.md`  
摘要：`SUMMARY.json`

完整 3.7 MB 级 decision 列表、982 KB raw rank 行和 NPU 原始日志保留在远端 campaign：

```text
/home/chengyetai/workspace/current_exp/20261214_061114_M3_2_W4A8_globalK32_single_dispatch_combine
```
