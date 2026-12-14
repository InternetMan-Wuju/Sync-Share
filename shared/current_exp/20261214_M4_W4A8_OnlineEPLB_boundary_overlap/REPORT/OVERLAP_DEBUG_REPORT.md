# M4 OVERLAP_DEBUG_REPORT

## 结论

真实 DeepEP/HCCL 前景与后台 P2P 迁移并发不安全。

安全场景：

- A：原始 dispatch/combine
- B：仅同步迁移，无前景 DeepEP
- C：迁移完成后再 dispatch/combine
- G：同一 stream、同一 HCCL group 的路径（实际串行）

不安全场景：

- D：迁移进行中只执行 dispatch
- E：dispatch 后迁移进行中执行 combine
- F：迁移进行中执行完整 dispatch/combine
- H：迁移 stream + 新 HCCL group 下执行完整 dispatch/combine

D/E/F/H 的 q=0 和 q>0 均超时（外部 180 s），未得到完整响应。M3.2 的直接错误证据为：

```text
Invalid attr=601
aclnnCamMoeCombineNormal
vector core exception
HCCL watchdog terminated
```

## 场景矩阵

| 场景 | q=0 | q>0 | 判断 |
|---|---|---|---|
| A | PASS | PASS | SAFE_BASELINE |
| B | PASS | PASS | SAFE_MIGRATION_ONLY |
| C | PASS | PASS | SAFE_ORDERED_MIGRATION |
| D | TIMEOUT | TIMEOUT | UNSAFE_CONCURRENCY |
| E | TIMEOUT | TIMEOUT | UNSAFE_CONCURRENCY |
| F | TIMEOUT | TIMEOUT | UNSAFE_CONCURRENCY |
| G | PASS | PASS | SAFE_BY_SERIALIZATION |
| H | TIMEOUT | TIMEOUT | UNSAFE_CONCURRENCY |

## 最小复现条件

- 16 rank、真实 W4A8 state、真实 DeepEP normal mode。
- 前景使用 272-expert 通信布局。
- 后台 P2P 迁移使用真实 19,038,208-byte expert state。
- 迁移使用独立 stream 或独立 HCCL group 时，与前景 dispatch/combine 重叠会挂起；M3.2 更进一步出现 `Invalid attr=601`。
- 同一 stream/default group 下操作被串行化时安全，但这不是 overlap，不能报告 overlap 收益。

## 排除项

- 不是 router/top-k 映射错误：q=0 并发也失败。
- 不是 shadow slot 未 ready：前景读取已 ready 的 active slot，迁移只写 shadow。
- 不是纯 P2P 问题：场景 B 单独迁移成功。
- 不是纯 dispatch/combine 问题：场景 A 原路径成功。
- 不是迁移完成顺序问题：场景 C 迁移完成后再执行前景成功。

## 结论

`OVERLAP_UNSAFE`。OnlineEPLB 不能使用后台 P2P 与前景 DeepEP 并发；只能使用 chunk/request boundary 的同步提交。G 的安全性是串行化结果，不能当作 overlap。

完整日志保留在 campaign 的 `LOGS/{A..H}_*`。
