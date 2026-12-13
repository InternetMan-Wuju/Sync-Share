# M3.2 W4A8 global-K32 最终单次 dispatch/combine 路径与真实成本校准

日期：2026-12-14（Asia/Shanghai）  
Campaign：`20261214_061114_M3_2_W4A8_globalK32_single_dispatch_combine`  
**最终阶段状态：`NOOP_AFTER_RECALIBRATION`**  
**成本模型状态：`SPLIT_PATH_PARTIAL`**（split 路径与成本已完成；真实 DeepEP/HCCL overlap 为 `OVERLAP_UNSAFE`）

## 0. 结论

本阶段完成了：

- 将主 DeepEP dispatcher 的通信专家空间从 `16 × 16` 扩展到 `16 × 17 = 272`。
- 副本槽成为 owner rank 的第 17 个本地通信专家。
- 主专家和副本专家共享 **同一次 `dispatch()` 和同一次 `combine()`**。
- 不再创建独立 replica dispatcher。
- 在完整 75 层服务中接入 split wrapper；非候选层 q=0 完全走原路径。
- 对 3 个真实 W4A8 候选 action 做了 5 次 8K A/B 实测。
- 16K 和 32K（8K×4 chunk）实际服务请求通过，split 与原路径 output token IDs 相同。
- 用真实 split 增量重新运行 2,230 候选 gate，结果仍为 **NOOP**：0 ACCEPT、2,187 REJECT、43 DEFER。
- 真实 DeepEP/HCCL overlap 探针失败，明确记录 `OVERLAP_UNSAFE`，没有伪造 overlap 数字。

因此本阶段没有进入全模型 global-K install/reuse smoke。

## 1. 代码审计与关键缺口

旧实现的问题：

- 使用独立 `DeepEPDispatcher` 发送副本任务；
- 主路径和副本路径不是同一次 dispatch/combine；
- combine 在 NPU 上失败。

M3.2 改为：

```text
router top-k
→ 通信 ID 全量重映射
→ 主 dispatcher 单次 dispatch
→ 主专家 core + 副本 core
→ 主 dispatcher 单次 combine
→ 原 top-k 位置恢复
```

旧独立 dispatcher 未复用。

## 2. 单次 dispatch/combine 通信布局

EP16 下每个 rank 保留：

```text
16 个主专家通信槽 + 1 个副本通信槽 = 17
```

全局通信专家数：

```text
16 × 17 = 272
```

原始 expert ID 必须全量重映射：

```text
comm_id = (expert // 16) * 17 + (expert % 16)
```

如果只改被分流 task，原 expert 16、33、… 会错误落到各 rank 的 replica 槽；本轮已修正这个问题。

副本目标：

```text
replica_comm_id = owner_rank * 17 + 16
```

## 3. 服务路径

使用 SGLang `--forward-hooks` 在模型构造后 patch `DeepEPMoE.forward`：

- 完整 75 个 MoE 层都被 wrapper 覆盖；
- 只有配置的 3 个 debug action 在 layer 17/19/21 真正分流；
- 其他层 q=0，走原路径；
- 不使用固定 layer49/50 依赖；
- 不创建 layer-local slot pool。

3 个真实候选：

| model layer | plan layer | expert | source | owner | slot | split |
|---:|---:|---:|---:|---:|---:|---:|
| 17 | 14 | 137 | 8 | 10 | 20 | 3/4 |
| 19 | 16 | 16 | 1 | 0 | 0 | 1/2 |
| 21 | 18 | 136 | 8 | 0 | 1 | 1/4 |

槽内保留真实 W4A8 8 字段：

```text
w13_weight, w13_weight_scale, w13_weight_offset, w13_scale_bias,
w2_weight, w2_weight_scale, w2_weight_offset, w2_scale_bias
```

单 action 迁移状态：`19,038,208 bytes`。

## 4. A/B 测量

每个 action、每个请求同时执行：

A. 原始路径：

```text
原 router IDs → 256-expert dispatch → 主 core → combine
```

B. split 路径：

```text
同一 router → 272-expert 通信 ID → 单次 dispatch
→ 主 core + 副本 core → 单次 combine
```

8K 请求执行 5 次。每层每 rank 都保存：

- baseline dispatch/core/combine/total；
- split dispatch/core/combine/total；
- dispatch/core/combine delta；
- replica tokens；
- max abs、NRMSE、finite；
- HBM peak；
- output hash。

样本数：

- 5 个 8K split 请求；
- 每次 3 个 action；
- 每个 action 16 rank；
- split A/B rank 行合计 240。

## 5. 实测 split 增量

稳态统计：

| 指标 | p50 | p95 |
|---|---:|---:|
| dispatch delta | 3.1261 ms | 4.9424 ms |
| core delta | 1.9880 ms | 5.2148 ms |
| combine delta | -0.0454 ms | 0.6101 ms |
| **split total delta** | **5.8440 ms** | **8.9999 ms** |

combine 的 p50 略为负值，表示 split 通信编号布局在该样本中并不稳定地增加 combine 时间；planner 仍使用正 p95 作为上界。

### 5.1 分 action 稳态

| action | replica tasks | total delta p50 | total delta p95 |
|---|---:|---:|---:|
| 17/137 | 6,094 | 3.5360 ms | 3.7218 ms |
| 19/16 | 4,091 | 5.8440 ms | 8.9999 ms |
| 21/136 | 1,167 | 6.7702 ms | 7.2904 ms |

### 5.2 冷启动尾部

单独记录，不混入稳态 p95：

- layer 17 首次请求 core delta：`2,928.87 ms`
- layer 21 首次请求 core delta：`52.88 ms`

## 6. 保守每 action 成本率

从稳态样本得到按 replica task 的保守线性率：

```text
dispatch: 0.00205338 ms / replica task
core:     0.00169005 ms / replica task
combine:  0.00052283 ms / replica task
total:    0.00624714 ms / replica task
```

planner 对每个 action 使用：

```text
split_cost_upper = max(C_split_total_p95, total_rate × q)
```

这是保守估计，不用整段 MoE forward 代替 split 增量。

## 7. 功能与输出正确性

| 输入 | 原路径 output hash | split output hash | 结果 |
|---|---|---|---|
| 8K 稳态 | `5afe2c86…` | `5afe2c86…` | MATCH |
| 16K | `87c6e405…` | `87c6e405…` | MATCH |
| 32K（4 chunks） | `7beefbbf…` | `7beefbbf…` | MATCH |

8K split 连续 5 次 output IDs 完全一致。

说明：

- 8K 第一次 q=0 冷请求 hash 为 `a60cb8c4…`，后续稳定为 `5afe2c86…`；split 从第一次起稳定在 `5afe2c86…`。
- 单层 hidden 输出不是 bitwise 相同，W4A8 grouped-matmul 分组改变会产生非零 max abs/NRMSE；端点 token IDs 在 8K/16K/32K 均一致。
- 没有把 token identity 写进 hidden；task metadata 仍在 top-k/通信 side metadata 中。

Task conservation：

- 对每个 action/request，`sum(local_q) == sum(replica_tokens)`；
- 240 个 split rank 样本均满足；
- 无 padding 进入专家计算。

## 8. q=0 与原路径 fallback

- 非候选层 q=0：走原路径；
- `phase=q0_original`：不启用 split；
- 原路径输出稳定 hash：`5afe2c86…`；
- 未发现 q=0 时的额外 dispatch/combine 或 slot 安装。

## 9. 真实 overlap probe

真实测试：

```text
background slot install P2P on migration stream/group
+
foreground real DeepEP dispatch/combine
```

结果：

```text
OVERLAP_UNSAFE
```

失败证据：

```text
Invalid attr=601
aclnnCamMoeCombineNormal
```

随后出现 vector core exception 和 HCCL watchdog 终止。

因此：

- 没有报告 copy_wall/exposed_copy/overlap_ratio；
- 没有把本地 copy 与 matmul 的结果冒充真实 DeepEP overlap；
- 后续只能使用 chunk boundary / request boundary 提交；
- 本阶段禁止进入全模型 install smoke。

## 10. 重新 gate 2,230 个真实候选

输入：

- M3 真实 `load[75,256]`
- M3 input trace hash
- M3 map hash
- v2 split cost model
- expected reuses = 3（32K = 4 chunks）
- K=32

结果：

| 项目 | 数量 |
|---|---:|
| 原始 action | 2,230 |
| ACCEPT | 0 |
| REJECT | 2,187 |
| DEFER | 43 |
| install | 0 |
| reuse | 0 |
| migration bytes | 0 |
| K used | 0 |
| NOOP | 是 |

拒绝原因：

| 原因 | 数量 |
|---|---:|
| `no_critical_path_improvement_after_target_bottleneck` | 1,953 |
| `optimistic_upper_bound_cannot_recover_lower_cost` | 234 |
| `benefit_and_cost_intervals_overlap` | 43 |

最佳候选：

```text
layer=18 expert=12
q=28092
score=14125.5
critical_path: 59405 -> 32850 tasks
delta_T_upper=5.8118 ms
delta_T_lower=4.2019 ms
C_lower=7.4608 ms
C_upper=305.8421 ms
break_even_reuses=73
decision=DEFER
```

即使最佳候选也需要约 73 次有效复用；32K 单请求保守预计 3 次，无法通过。

## 11. 校验

| 校验 | 结果 |
|---|---|
| single dispatch | PASS |
| single combine | PASS |
| independent replica dispatcher | 未使用 |
| 8K/16K/32K output token IDs | PASS |
| task conservation | PASS |
| K ≤ 32 | PASS（实际 0） |
| layer-local slot pool | 未发现 |
| ledger 19,200 行 | PASS |
| 16 rank plan hash | PASS |
| gated replay | PASS |
| overlap | `OVERLAP_UNSAFE` |

gated plan hash：

```text
4190e32494589879c07b86e92da2797211ee8d17f8f30f6a548b1d4d1a839f03
```

## 12. 解释边界

可以说：

- 最终 single-dispatch/single-combine split 路径在完整 75 层服务中已经功能跑通；
- 3 个真实候选的 split 增量已实测；
- 真实成本 gate 后仍为 NOOP；
- 16K/32K 多 chunk 输出 token IDs 与原路径一致。

不能说：

- 全模型 global-K install 已完成；
- 32 个槽已全部使用；
- 所有 2,230 action 已在服务中执行；
- DeepEP/HCCL overlap 安全；
- global-K 有正式 TTFT/吞吐收益；
- 独立 replica dispatcher 路径可用。

## 13. 下一阶段建议

1. 解决迁移 P2P 与 foreground DeepEP/HCCL 的并发安全问题；若无法解决，坚持 chunk/request boundary 同步安装。
2. 将 3 action 的完整服务路径扩展到 planner 真正 ACCEPT 的 action 集，但必须先让 gate 产生合理 ACCEPT。
3. 对候选集重新做 5 次以上 A/B，包含跨请求 reuse、跨层 reinstall、旧 map fallback。
4. 在本阶段结果基础上，不降低门槛、不为了产生 ACCEPT 修改成本常数。

## 14. 产物

- `RESULTS/single_dispatch_combine_raw.json`
- `RESULTS/split_cost_model_w4a8.json`
- `RESULTS/overlap_probe_deepep.json`
- `RESULTS/threshold_decisions_v2.json`
- `RESULTS/gated_plan_32k_v2.json`
- `RESULTS/gated_plan_32k_replay_v2.json`
- `RESULTS/install_events_v2.json`
- `RESULTS/reuse_events_v2.json`
- `CHECKS/output_correctness_v2.json`
- `CHECKS/split_path_functional_validation.json`
- `CHECKS/task_ledger_validation_v2.json`
- `CHECKS/plan_hash_validation_v2.json`
- `CHECKS/slot_budget_validation_v2.json`
- `COMMANDS/reproduce_m3_2.sh`

复现：

```bash
cd /home/chengyetai/workspace/current_exp/20261214_061114_M3_2_W4A8_globalK32_single_dispatch_combine
./COMMANDS/reproduce_m3_2.sh
```
