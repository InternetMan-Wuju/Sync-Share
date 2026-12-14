# M4 W4A8 OnlineEPLB boundary/overlap

最终决策：`NOOP_AFTER_RECALIBRATION`  
Overlap：`OVERLAP_UNSAFE`  

- A/B/C/G 安全；D/E/F/H 并发迁移均超时，M3.2 直接错误为 `Invalid attr=601`。
- 30 样本边界提交：boundary total p95 约 1.659 ms；冷启动仍单列。
- 8K boundary token mismatch；16K/32K match。
- 重新 gate：0 ACCEPT / 2169 REJECT / 61 DEFER，K_used=0。

报告：`REPORT/M4_ONLINEEPLB_REPORT.md`
