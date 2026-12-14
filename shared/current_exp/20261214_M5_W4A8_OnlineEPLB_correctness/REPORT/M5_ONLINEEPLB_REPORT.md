# M5 OnlineEPLB 报告

**最终决策：`M5_8K_CORRECTNESS_BLOCKER`**

M4 known facts remain valid: foreground/background overlap is `OVERLAP_UNSAFE`; no overlap was retried in M5.

The fixed M4 single action (layer17/expert137/source8/owner10/slot20/split3/4) was run in 10 interleaved q0/boundary 8K pairs. Five pairs matched and five mismatched. The first two output tokens were always `[198,198]`; all differences were at the third token. q0 itself produced multiple hashes, so the mismatch is nondeterministic numerical output, not a single deterministic stale-generation bug.

Attempts to fix with unified 17-expert core, fixed shadow storage, and double-buffer shadow storage did not produce a stable token-exact path; the latter two terminated during the first boundary P2P migration.

Phase 2 performance A/B and memory measurements were not executed because phase 1 correctness did not pass. No full install was performed.

See `M5_8K_CORRECTNESS_ROOT_CAUSE.md`, `RESULTS/M5_PERFORMANCE_AB.json`, `RESULTS/M5_MEMORY_REPORT.json`, and `CHECKS/m5_8k_repro.json`.
