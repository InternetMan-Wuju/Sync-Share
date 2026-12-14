# M4 实验矩阵与预期证据

## 固定基线

- 起始 commit：`3d3b290`
- 模型：`/data_lib/data/models/GLM-5.2-w4a8`
- 节点：`npu1-23`
- TP16 / EP16 / DP1
- `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1`
- global-K=32
- 75 个 MoE 层、每层 256 logical experts
- 单 action W4A8 state：19,038,208 bytes，8 字段
- M3.2 comm id：主 `e -> (e//16)*17 + e%16`；副本 `owner*17+16`

## 阶段一：只读审计

预期证据：

- Share commit 和 M3.1/M3.2 文件 hash
- 当前 NPU/容器状态
- stream、event、HCCL group、barrier、P2P、DeepEP handle 调用图
- overlap 失败前的 logger 和 server log 定位

## 阶段二：overlap 最小复现

每一场景分别使用新服务、16 rank、真实 W4A8 state、真实 DeepEP，
至少记录 q=0 和 q>0；若 q=0 已触发异常，则 q>0 另起服务。

| 场景 | 迁移 | 前景 DeepEP | stream/group | 预期 |
|---|---|---|---|---|
| A | 无 | dispatch+combine | default/default | 基线，稳定 |
| B | 同步 P2P | 无（最后层之后） | default/default | 验证纯迁移 |
| C | 同步完成 | dispatch+combine | default/default | 验证顺序安全 |
| D | 并发 | 仅 dispatch，后清理 combine | migration/default | 定位 dispatch 冲突 |
| E | 并发 | dispatch 后仅 combine | migration/default | 定位 combine 冲突 |
| F | 并发 | 完整 dispatch+combine | migration/default | 复现完整异常 |
| G | 并发 | 完整 dispatch+combine | same stream/default group | 验证是否只是串行 |
| H | 并发 | 完整 dispatch+combine | migration stream/new HCCL group | 复现 M3.2 unsafe 条件 |

每个场景记录：

- 输入 shape/dtype/layout/token 数
- expert 数、comm ids、slot、owner、generation
- stream、group、event、wait 关系
- P2P 开始/提交/完成时间
- DeepEP dispatch/combine 开始/完成时间
- 异常类型、首个失败 rank、watchdog/vector-core 信息

## 阶段三：安全边界提交

边界提交状态机：

```text
prepared -> inflight -> ready -> committed
```

安装前置准备可在上一层/attention/CPU 规划阶段完成；真实 P2P、
全 rank ready 校验和 map commit 只允许在 chunk/request 边界。

测量：

- prepare time
- transfer time
- ready wait
- commit pause
- exposed boundary time
- stale map duration

服务序列：

1. 8K 原路径
2. 8K boundary commit
3. 16K M3.2 split
4. 32K 4 chunks
5. reuse horizon 1/2/4/8/16/32
6. cross-layer reinstall + reuse 1/2/4/8

验收：

- 8K/16K/32K output token IDs 与原路径一致
- 16 rank plan hash 一致
- ledger 守恒
- owner/source/comm_id/slot 一致
- 无 watchdog/vector-core 残留
- 每个稳态组有效样本数 n>=30；冷启动样本单列

## 阶段四：成本模型和 gate

输出 cold/warm/conservative 三套模型。gate 使用：

- 真实安装 cold/warm 成本
- 真实 split dispatch/core/combine 增量
- boundary commit 暴露成本
- critical path 收益和 break-even reuse
- overlap 可用性

如果无候选通过，保留 `NOOP_AFTER_RECALIBRATION`。

最终决策只允许：

- `SAFE_OVERLAP_AND_WORTH_IT`
- `SAFE_BOUNDARY_PREFETCH_BUT_LOW_GAIN`
- `UNSAFE_CONCURRENCY_KEEP_BOUNDARY_ONLY`
- `NOOP_AFTER_RECALIBRATION`
