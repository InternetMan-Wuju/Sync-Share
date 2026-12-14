# M5 8K correctness root-cause report

## 固定 action

- model layer 17
- plan layer 14
- logical expert 137
- source rank 8
- owner rank 10
- slot 20
- split 3/4
- global K=32

## 复现结果

M4 原始单 action boundary 路径连续执行 10 次 q0/boundary 配对：

- 5 次 token-exact
- 5 次 mismatch
- 第一、第二 token 始终为 `198, 198`
- 差异只出现在第 3 个 token
- q0 自身也会变化：
  - `5afe2c86…` 出现 8 次
  - `a60cb8c4…` 出现 1 次
  - `00efda2e…` 出现 1 次
- boundary 出现 `5afe…`、`a60…`、`00ef…`、`a85a…` 多种结果

因此不是固定的两个哈希之间的确定性差异，而是 W4A8/DeepEP 输出 logits 的非确定性导致第 3 个 token 翻转。

## 已做单变量尝试

1. **单次 17-expert unified core**
   - 将 owner rank 的主 16 expert 与 replica slot 拼成 17-expert state，一次 grouped matmul。
   - 服务在 boundary 路径挂起，未返回完整响应。
   - 未作为修复保留。

2. **固定 send/shadow storage**
   - 复用同一 shadow buffer。
   - 第一次 commit 后 shadow 变成 active，下一次 prepare 原地写 active，违反边界不变量。
   - 服务在第一次 boundary 迁移终止。
   - 判定为设计错误，未保留。

3. **双 buffer shadow**
   - 两个 shadow 轮换，避免写 active slot；generation 单调递增。
   - 第一次 boundary 迁移仍导致服务终止。
   - 没有生成 Python 异常栈，说明失败发生在 P2P/同步/运行时层。

## 当前判断

8K mismatch 的首要证据不是 stale generation：

- boundary 输出和 q0 输出都在变化；
- 变化只发生在第 3 个 token；
- q0 自身也有同样的第三 token 漂移；
- M3.2 多 action 配置曾 token-exact，但本轮固定单 action 不能稳定复现。

尚未证明的根因：

- W4A8 grouped-matmul 的动态量化/归约次序；
- DeepEP combine 后 logits 的微小非确定性；
- boundary 重新提交后的 allocator/kernel cache 影响；
- 单 action 3/4 分流对最后一个 token 的敏感性。

这些只能说明当前版本的 8K token-exact 验收没有通过，不能把 16K/32K 的通过结果外推到 8K。

## 结论

**`M5_8K_CORRECTNESS_BLOCKER`**

Phase 2 的正式 A/B 和显存比较未执行。
