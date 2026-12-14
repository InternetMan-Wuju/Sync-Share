# M4 OnlineEPLB 安全边界与收益判断报告

日期：2026-12-14  
**最终决策：`NOOP_AFTER_RECALIBRATION`**

## 1. 问题

判断 OnlineEPLB 能否通过安全边界提交或预取获得真实 W4A8/DeepEP/32K 收益。

## 2. 只读审计

起始 Share commit：`3d3b290`。  
环境：`npu1-23`、16×Ascend910、TP16/EP16/DP1、W4A8 ND、SGLANG 0.5.20、CANN 9.0.0、DeepEP `1.0.0+d9261669.cann.9.0.0.b250`。

代码调用关系：

```text
DeepEPMoE.forward
→ main dispatcher.dispatch
→ 272 comm-expert layout
→ main/replica W4A8 core
→ main dispatcher.combine
```

M3.2 后台迁移在 `_overlap_probe` 中使用 migration stream、new HCCL group、P2P event/barrier，与 foreground DeepEP 并发。

## 3. Overlap 最小复现

完整结果见 `OVERLAP_DEBUG_REPORT.md`。

- A/B/C/G：PASS。
- D/E/F/H：q=0 和 q>0 均超时；M3.2 错误为 `Invalid attr=601`、vector core、HCCL watchdog。
- 同 stream G 只是串行化，不是 overlap。
- 结论：`OVERLAP_UNSAFE`。

## 4. 边界提交

完整结果见 `BOUNDARY_COMMIT_REPORT.md`。

- 30 稳态样本，边界总等待 p95 约 `1.659 ms`。
- 冷启动 p95 仍为 M3.1 的 `117.278 ms`。
- reuse 1/2/4/8/16/32 的 p95 为 `0.037–0.047 ms`。
- cross-layer reinstall P2P wait p95 `0.915 ms`。
- 8K token IDs 不匹配；16K/32K 匹配。
- 因此边界提交原型不是完整安全验收。

## 5. 重新 gate

使用：

- M3 的真实 2,230 个候选；
- M3.2 真实 split 增量；
- M4 cold/warm boundary install；
- M4 reuse/reinstall horizon；
- 保守 safety margin。

结果：

```text
ACCEPT = 0
REJECT = 2169
DEFER = 61
K_used = 0
NOOP
```

最佳候选仍为 layer18/expert12，break-even reuse `73`，超过 32K 单请求的保守 3 次复用。

## 6. 决策

`NOOP_AFTER_RECALIBRATION`

原因：

1. foreground/background overlap 不安全；
2. 安全边界原型的 8K 正确性失败；
3. 真实 split 增量后没有候选能回本；
4. 未执行全模型 install，也未进入正式性能比较。
