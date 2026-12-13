# M3.1 W4A8 全局 global-K32 成本微基准与 gated planner 报告

日期：2026-12-14（Asia/Shanghai）  
Campaign：`20261214_054048_M3_1_W4A8_globalK32_cost_model`  
**最终状态：`COST_MODEL_PARTIAL`**

## 0. 结论先行

本阶段完成了：

- 冻结 M3 的真实 `load[75,256]`、map hash、2,230 action 未门控计划、19,200 行 ledger 和 CPU replay。
- 在 `npu1-23`、W4A8、`TP16 / EP16 / DP1`、`SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1` 下，用全部 16 个 rank 完成真实 expert-state 转账微基准。
- 测到真实 W4A8 单个 expert state 的 8 个字段，共 **19,038,208 bytes**：
  `w13_weight`、`w13_weight_scale`、`w13_weight_offset`、`w13_scale_bias`、
  `w2_weight`、`w2_weight_scale`、`w2_weight_offset`、`w2_scale_bias`。
- 对真实 32K load 重新运行 gated planner，评估全部 2,230 个候选：
  **0 ACCEPT、2,109 REJECT、121 DEFER、K_used=0、NOOP**。
- 所有 16 个 rank 的 plan hash 一致；19,200 行 task ledger 守恒；slot budget 校验通过；gated replay 通过。

本阶段没有执行：

- 2,230 个未门控 action 的真实安装；
- 全模型 global-K32 install/reuse smoke；
- global-K32 正式服务；
- 三组性能对比；
- 任何 TTFT/吞吐收益结论。

因此不能进入下一阶段的真实 global-K install。

## 1. 环境与边界

| 项目 | 值 |
|---|---|
| 节点 | `npu1-23` |
| NPU | 16 × Ascend910，单 chip 64 GiB HBM |
| 模型 | `/data_lib/data/models/GLM-5.2-w4a8` |
| 并行 | 单机，TP16 / EP16 / DP1 |
| global K | 32 |
| MoE 层 | 全部 75 层，模型 layer 3..77 |
| logical experts | 每层 256 |
| ACL/NZ 模式 | 固定 `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1`（ND） |
| 镜像 | `quay.io/ascend/sglang:v0.5.20-cann9.0.0-a3` |
| image ID | `sha256:618e95de519b050855cbc2ed469f608fae43f9fbecb74b6c237fc15d9d3f4e0d` |
| SGLang | 0.5.20 |
| Torch / torch_npu | 2.10.0+cpu / 2.10.0 |
| DeepEP | 1.0.0+d9261669.cann.9.0.0.b250 |
| CANN | 9.0.0 |

镜像内 SGLang 工作树不是干净状态：

- image git commit：`94602c9c2b7cbdb8efd5c52802dac6a1c180089e`
- `M python/pyproject.toml`
- `D python/pyproject_npu.toml`

这是镜像原有状态，本 campaign 未清理、未 reset、未 checkout。相关源码 hash 和 diff 已保存在 `CHECKS/code_diff_and_hashes.txt`、`CODE_STATE.json`。

## 2. M3 证据冻结

M3 campaign 只读引用，不覆盖：

- 真实 32K prefill load：`INPUTS/real_load_prefill_32k.json`
- load SHA256：`da110c4e51cb4c7aca2a65b2f8d91627b6ced0594841de547cb9962947fb001e`
- input trace hash：`cd222160c6815f5ce8db984894f40d40880333dfed62139a23b4ffa0464fafe1`
- map hash：`7e31de1a0e550cc15cc9eacf1e28bb00b96f1bbb263a3bad84e4858c0bdea7f2`
- map generation：1
- 未门控 plan：`INPUTS/m3_ungated_plan_32k.json`
- 未门控 plan SHA256：`f0c4541aa72466410d1a0827668c34c4bd51891203dbfce94db68493ed695207`
- 未门控 plan hash：`74735f3cf75536bd3e6af01fe2745a0bc7d797101502e8d9bd516bf501bead99`
- action 数：2,230
- ledger：19,200 行
- 原状态：`PLANNER_DRY_RUN_ONLY`、`UNEXECUTED`、`NOT_YET_COST_GATED`

`CHECKS/FROZEN_M3_REFERENCE.json` 中引用的 5 个文件均已按 SHA256 校验。

## 3. W4A8 runtime 真实状态审计

本次不是 W8A8，不使用 W8A8 的 state size、字段假设或成本常数。

逐 expert 的 runtime 状态为：

| 字段 | dtype | shape |
|---|---|---|
| `w13_weight` | int32 packed | `[6144, 512]` |
| `w13_weight_scale` | int64 | `[1, 4096]` |
| `w13_weight_offset` | float32 | `[4096, 1]` |
| `w13_scale_bias` | float32 | `[4096]` |
| `w2_weight` | int32 packed | `[2048, 768]` |
| `w2_weight_scale` | int64 | `[1, 6144]` |
| `w2_weight_offset` | float32 | `[6144, 1]` |
| `w2_scale_bias` | float32 | `[6144]` |

合计单 action 的真实 transfer payload：**19,038,208 bytes（18.15625 MiB）**。

第一次探针只搬了 6 个字段，发现漏掉两个 `scale_bias` 后已废弃该结果并重跑；最终模型只使用 8 字段版本。字段审计见 `CHECKS/W4A8_FIELD_AUDIT.json`。

## 4. 微基准方法

使用 SGLang `--forward-hooks` 在第 3 层首次真实 prefill forward 时执行一次只读探针：

- 不安装 action 到服务路由；
- 不修改 physical map；
- 不创建 layer-local slot pool；
- 只创建目标 rank 的临时 slot scratch；
- 使用原子 `torch.distributed.batch_isend_irecv` 发送 8 个真实字段；
- 发送后复制到 owner slot scratch；
- 所有 16 rank 参与 barrier、all-gather、hash/owner/generation 校验和 commit 同步。

真实 action 来自冻结的 global-K32 未门控计划：

| 类别 | plan layer | expert | source rank | owner rank | slot | generation | q | split |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cold install | 0 | 26 | 1 | 6 | 12 | 1 | 8,668 | 0.9271 |
| cross-layer reinstall | 2 | 176 | 11 | 6 | 12 | 2 | 613 | 0.9808 |

每类 5 次，原始样本全部保留。

## 5. 实测成本

单位：ms。`p95` 对 5 个样本取排序后的第 5 个值。

| 指标 | p50 | p95 | max |
|---|---:|---:|---:|
| cold install（owner rank 6） | 1.5113 | 117.2778 | 117.2778 |
| warm reuse | 0.03516 | 0.07008 | 0.07008 |
| cross-layer reinstall | 1.6125 | 111.3111 | 111.3111 |
| transfer | 1.0787 | 114.6476 | 114.6476 |
| slot copy | 0.1749 | 2.1519 | 2.1519 |
| ready wait | 0.1820（p50） | 0.2870 | 0.2870 |
| 16-rank sync/commit | 4.9134（p50） | 11.5723 | 11.5723 |

读法：

- p50 代表无首次冷启动尾部的典型值。
- p95 在当前 5 次样本中等于最大值，包含首次 HCCL/缓存冷启动；gated planner 使用这个上界，因此是保守的。
- `C_install_p95=117.28 ms`，`C_sync_p95=11.57 ms`，`C_commit_p95=0.287 ms`。
- `C_reuse_p50=0.03516 ms`，`C_reuse_p95=0.07008 ms`。

功能核验：

- 8K 请求完成；
- TTFT 7.5592 s，total 8.1066 s；
- output token IDs SHA256：`a60cb8c460c33ee92420420e570e0e1affa5b330ffffb7d36cbc610c73e52690`，与既有 W4A8 B1 smoke 一致；
- 探针后服务停止，NPU 无残留进程。

## 6. 成本模型

`RESULTS/cost_model_w4a8.json` 的核心值：

```text
C_install_p50                 = 1.5113 ms
C_install_p95                 = 117.2778 ms
C_reuse_p50                   = 0.03516 ms
C_reuse_p95                   = 0.07008 ms
C_transfer_p50                = 1.0787 ms
C_transfer_p95                = 114.6476 ms
C_ready_wait_p95              = 0.2870 ms
C_sync_p95                    = 11.5723 ms
C_commit_p95                  = 0.2870 ms
C_dispatch_delta_p95          = null
C_combine_delta_p95           = null
C_dispatch_combine_envelope   = 13.5585 ms
C_token_task_ms_p50           = 0.00015823 ms/task
C_token_task_ms_p95           = 0.00020689 ms/task
C_overlap_exposed             = 11.0813 ms
C_planner                     = 92.17 ms
safety_margin                 = 1.0 ms
```

### 6.1 为什么状态是 `COST_MODEL_PARTIAL`

当前 campaign 没有可用于验收的“最终 single-dispatch / single-combine 分流路径”。按提示词要求，不得用独立 replica dispatcher 代替最终路径，因此：

- `C_dispatch_delta_p95` 保持 `null`；
- `C_combine_delta_p95` 保持 `null`；
- 用真实服务中实测的整个 DeepEP MoE forward p95（13.5585 ms）作为**保守上界**参与 gate；
- 该值明确标记为 `MEASURED_WHOLE_MOE_FORWARD_CONSERVATIVE_ENVELOPE_NOT_SPLIT_DELTA`，不是 split 增量，也不是性能收益证据。

overlap 只做了“本地 copy vs 前台 matmul”的保守探针：

- 状态：`OVERLAP_PARTIAL`
- copy wall：0.4412 ms
- 观察到窗口：11.5225 ms
- DeepEP/HCCL foreground overlap：未测试
- communication contention：未测
- 没有把理论并发写成有效 overlap。

## 7. Gated planner

候选排序使用：

```text
replica_pressure = token_count / (current_replica_count + 1)
```

真实 32K 请求按 4 个 8K chunk 计。安装发生在 chunk 0 边界，保守预计后续复用 **3** 次。

第一层乐观拒绝：

```text
expected_reuses * delta_T_upper <= C_lower + safety_margin
```

第二层实际接受：

```text
expected_reuses * delta_T_lower >
C_install_upper + 3 * C_reuse_upper
+ C_dispatch_combine_envelope
+ C_sync_upper + C_commit_upper + safety_margin
```

如果收益和成本区间重叠，输出 `DEFER`，不强行安装。

### 7.1 关键路径回归用例

```text
before = [18,17,15,15,15,15]
after  = [9,9,17,15,15,15,15]
```

实现按真实最大 rank/layer 时间收益计算：

```text
max(before) = 18
max(after)  = 17
critical_path_saving = 1
```

测试通过，禁止把该 action 写成 `18 -> 9` 的 9 单位收益。

## 8. 真实 32K gated dry-run

输入：

- load：真实 32K prefill load，`[75,256]`
- 候选：未门控计划的 2,230 个 action
- K 预算：32
- expected reuses：3
- K_used：0

结果：

| 项目 | 数量 |
|---|---:|
| original actions | 2,230 |
| ACCEPT | 0 |
| REJECT | 2,109 |
| DEFER | 121 |
| expected installs | 0 |
| expected reuses | 0 |
| migration bytes | 0 |
| exposed bubble | 0 |
| K used | 0 |
| NOOP | 是 |

拒绝原因：

| 原因 | 数量 |
|---|---:|
| `no_critical_path_improvement_after_target_bottleneck` | 1,953 |
| `optimistic_upper_bound_cannot_recover_lower_cost` | 156 |
| `benefit_and_cost_intervals_overlap` | 121 |

最佳候选（按实际关键路径收益）：

```text
layer=18 expert=12 q=28092
replica_pressure=14125.5
critical_path: 59405 -> 32850 tasks
delta_T_upper=5.8118 ms
delta_T_lower=4.2019 ms
C_lower=1.6168 ms
C_upper=143.9058 ms
break_even_reuses=35
decision=DEFER
```

即使最佳候选也需要约 35 次有效复用才能覆盖保守上界成本；32K 单个请求只有 3 次保守预计复用，因此不进入 ACCEPT。

输出明确为：

```text
NOOP
reason = no_candidate_can_recover_install_cost
```

门控有效：没有把接近 2,230 的 action 数带入下一阶段。

## 9. 校验结果

| 校验 | 结果 |
|---|---|
| 16 rank plan hash 一致 | PASS |
| 19,200 行 task ledger 守恒 | PASS |
| 全模型真实槽 ≤ 32 | PASS（实际 0） |
| layer-local slot pool | 未检测到 |
| owner/generation 字段 | PASS |
| gated CPU replay | PASS |
| 真实探针 output hash | PASS |
| NPU 残留 | 无 |

计划 hash：

```text
a0edad92ef5c971c04f1eeb4746622085407fb18078603ad4735c379711240fb
```

注意：这是 gated dry-run plan hash，不是 M3 未门控 plan hash。

## 10. 当前能说什么、不能说什么

可以说：

- W4A8 真实 8 字段 expert state 的 install/reuse/sync 成本已经实测；
- 当前 2,230 action 计划在成本门控下不能直接安装；
- 门控后是 NOOP；
- K=32 预算没有泄漏成 layer-local pool；
- 真实 load 和 plan 证据链完整。

不能说：

- global-K32 已经完成全模型 install/reuse；
- global-K32 服务可用；
- global-K32 有 TTFT/吞吐收益；
- dispatch/combine split 增量已经测完；
- DeepEP/HCCL overlap 已经安全验证。

## 11. 下一阶段入口

必须先补齐：

1. 与最终服务一致的 single-dispatch/single-combine split 路径；
2. 在该路径上测量 split delta，而不是整体 MoE envelope；
3. 在真实 W4A8 foreground DeepEP 下重新做 overlap；
4. 让 planner 使用完整成本而不是保守上界后，重新检查是否仍有 ACCEPT；
5. 只有重新出现合理数量的 ACCEPT，才做全模型 install/reuse smoke。

在这些条件满足前，不进入真实 global-K install。

## 12. 复现与产物

一键 CPU 复现：

```bash
cd /home/chengyetai/workspace/current_exp/20261214_054048_M3_1_W4A8_globalK32_cost_model
./COMMANDS/reproduce_m3_1.sh
```

NPU 微基准服务入口：

```bash
./LAUNCH_CONFIGS/serve_cost_microbench.sh <run_id>
python3 COMMANDS/request_with_marker.py \
  --input ../20261214_050931_M3_W4A8_load_globalK32/INPUTS/agentx_8192.json \
  --out RESULTS/cost_microbench_request_8192.json \
  --phase cost_microbench \
  --request-id <request_id> \
  --marker LOGS/cost_microbench_<run_id>/active_request.json
./LAUNCH_CONFIGS/serve_cost_microbench.sh stop
```

关键产物：

- `RESULTS/cost_microbench_raw.json`
- `RESULTS/cost_model_w4a8.json`
- `RESULTS/gated_plan_32k.json`
- `RESULTS/gated_plan_32k_replay.json`
- `RESULTS/install_events.json`
- `RESULTS/reuse_events.json`
- `RESULTS/overlap_probe.json`
- `RESULTS/threshold_decisions.json`
- `CHECKS/task_ledger_validation.json`
- `CHECKS/slot_budget_validation.json`
- `CHECKS/plan_hash_validation.json`
- `CHECKS/W4A8_FIELD_AUDIT.json`
- `COMMANDS/reproduce_m3_1.sh`

历史 W8A8 常数 `0.4245 / 0.0164 / 0.0001939 / 6.415 ms` 未进入本成本模型。
