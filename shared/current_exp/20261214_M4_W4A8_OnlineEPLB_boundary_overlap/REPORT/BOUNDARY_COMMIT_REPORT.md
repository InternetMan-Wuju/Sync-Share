# M4 BOUNDARY_COMMIT_REPORT

## 状态机

```text
prepared -> inflight -> ready -> committed
```

- prepared：源 rank 整理真实 W4A8 8 字段，owner 分配 shadow slot。
- inflight：执行 P2P。
- ready：owner 确认全部字段完成。
- committed：更新 active slot、generation 和 map version，然后进入后续 dispatch。

边界路径不声称 overlap；P2P 不与前景 DeepEP 并发。

## 30 样本边界计时

owner rank 10 和 source rank 8，n=30：

| 指标 | p50 | p95 |
|---|---:|---:|
| prepare (owner) | 0.147 ms | 0.168 ms |
| prepare (source) | 0.382 ms | 0.399 ms |
| transfer wait (owner) | 0.648 ms | 1.300 ms |
| commit (owner/source max) | 0.351 ms | 0.481 ms |
| boundary total (owner) | 0.983 ms | 1.659 ms |

冷启动仍按 M3.1 单列：`C_install_p95=117.278 ms`，不混入稳态 p95。

## Reuse horizon，n=30/组

| horizon | p50 | p95 |
|---:|---:|---:|
| 1 | 0.0356 ms | 0.0425 ms |
| 2 | 0.0351 ms | 0.0370 ms |
| 4 | 0.0355 ms | 0.0372 ms |
| 8 | 0.0370 ms | 0.0398 ms |
| 16 | 0.0397 ms | 0.0410 ms |
| 32 | 0.0451 ms | 0.0471 ms |

reuse 检查几乎不随时间增长，不能抵消安装和 split 通信成本。

## Cross-layer reinstall，n=30/组

每样本先执行一次跨层 shadow reinstall，再测 1/2/4/8 次 reuse。reinstall P2P wait p50 `0.798 ms`、p95 `0.915 ms`；reuse horizon p95 为 0.0477–0.0624 ms。

## 8K/16K/32K 输出正确性

| 输入 | q0 hash | boundary hash | 结果 |
|---|---|---|---|
| 8K | `5afe2c86…` | `a60cb8c4…` | **MISMATCH** |
| 16K | `87c6e405…` | `87c6e405…` | MATCH |
| 32K | `7beefbbf…` | `7beefbbf…` | MATCH |

边界提交单 action 3/4 原型在 8K 出现 token mismatch，因此该原型不能进入 service smoke。16K/32K 仅说明该路径在这些输入上通过，不能覆盖 8K 失败。

## 结论

边界提交的稳态传输/提交成本约 1.7 ms p95，但：

- 不能提供 foreground overlap；
- 单 action 8K 正确性失败；
- 重新 gate 仍无 ACCEPT。

最终决策：`NOOP_AFTER_RECALIBRATION`。
