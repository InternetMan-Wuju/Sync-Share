# M5 W4A8 OnlineEPLB correctness campaign

Final decision: `M5_8K_CORRECTNESS_BLOCKER`

M4 single-action boundary path reproduced 8K nondeterminism: 5/10 interleaved q0/boundary pairs mismatched. The first two output tokens were stable; only the third token changed. q0 itself produced multiple hashes. Unified 17-expert core, fixed shadow, and double-buffer shadow fixes did not produce a stable token-exact path. Phase 2 performance and memory experiments were not executed.

See `REPORT/M5_ONLINEEPLB_REPORT.md` and `REPORT/M5_8K_CORRECTNESS_ROOT_CAUSE.md`.
