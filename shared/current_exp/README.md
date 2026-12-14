# current_exp

2026-12-14 起的新实验入口。

上一轮负载均衡 / EPLB / global-K 内容已归档到：

```text
../history_exp/10_负载均衡与EPLB_2026-11-23/current_exp/
```

详细总结：

```text
../history_exp/10_负载均衡与EPLB_2026-11-23/EPLB实验详细报告_2026-12-14.md
```
## 2026-12-14 M3.1 W4A8 global-K32 cost model

- [报告](20261214_M3_1_W4A8_globalK32_cost_model/REPORT/M3_1_COST_MODEL_REPORT.md)
- [轻量摘要](20261214_M3_1_W4A8_globalK32_cost_model/SUMMARY.json)

状态 `COST_MODEL_PARTIAL`；真实 32K load 的 2,230 个候选经过成本门控后为 `NOOP`，未执行全模型 install。
## 2026-12-14 M3.2 W4A8 single-dispatch/single-combine global-K32

- [报告](20261214_M3_2_W4A8_globalK32_single_dispatch_combine/REPORT/M3_2_SPLIT_PATH_REPORT.md)
- [轻量摘要](20261214_M3_2_W4A8_globalK32_single_dispatch_combine/SUMMARY.json)

最终状态 `NOOP_AFTER_RECALIBRATION`；成本模型 `SPLIT_PATH_PARTIAL`；overlap `OVERLAP_UNSAFE`。
## 2026-12-14 M4 W4A8 OnlineEPLB boundary/overlap

- [报告](20261214_M4_W4A8_OnlineEPLB_boundary_overlap/REPORT/M4_ONLINEEPLB_REPORT.md)
- [摘要](20261214_M4_W4A8_OnlineEPLB_boundary_overlap/SUMMARY.json)

最终 `NOOP_AFTER_RECALIBRATION`；并发 overlap `OVERLAP_UNSAFE`；边界提交 8K token mismatch，16K/32K match。
## 2026-12-14 M5 W4A8 OnlineEPLB correctness

- [报告](20261214_M5_W4A8_OnlineEPLB_correctness/REPORT/M5_ONLINEEPLB_REPORT.md)
- [摘要](20261214_M5_W4A8_OnlineEPLB_correctness/SUMMARY.json)

最终 `M5_8K_CORRECTNESS_BLOCKER`；8K 10 次配对中 5 次 mismatch，Phase 2 未执行。
