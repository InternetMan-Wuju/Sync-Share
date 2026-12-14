# M5 plan

## Phase 1: 8K boundary correctness

Fixed action: model layer17 / expert137 / source8 / owner10 / slot20 / split3/4 / K32.

1. Run 10 interleaved q0 and boundary 8K requests using the original M4 hook.
2. Record token hashes and classify deterministic vs nondeterministic mismatch.
3. Add detailed logs at boundary prepare/commit and split dispatch/core/combine.
4. Test one variable at a time:
   - no reinstall before split (reuse initially installed slot)
   - generation/map version propagation
   - split token selection consistency
   - slot pointer/checksum equality
   - dispatch/scale/core/combine dtype/layout
   - boundary commit placement relative to router output
5. Each change must re-run 8K q0/boundary, 16K boundary, 32K boundary.
6. Acceptance: 10 consecutive 8K token-exact boundary runs, 16K/32K token-exact, rank hash/ledger/owner pass.

## Phase 2: only if correctness fixed

No foreground overlap. Boundary/prefetch states only. Three candidates maximum.
Collect prepare, transfer, commit, ready, exposed time and memory. Gate with actual costs.
No full 2230-action install.

Final decision restricted to M5_* list.
