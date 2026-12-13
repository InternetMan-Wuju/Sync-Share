#!/usr/bin/env python3
"""Build the W4A8 cost model from the real 16-rank microbenchmark."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

CAMP = Path(__file__).resolve().parents[1]
LOG = CAMP / "LOGS/cost_microbench_m31_cost_probe_2/cost_microbench"
OUT = CAMP / "RESULTS/cost_model_w4a8.json"
TOKENS = 8192
MOE_LAYERS = 75
TOP_K = 8
TOTAL_TASKS = TOKENS * MOE_LAYERS * TOP_K


def stats(xs):
    xs = sorted(float(x) for x in xs)
    if not xs:
        return {"n": 0, "p50": None, "p95": None, "max": None, "samples": []}
    idx = max(0, math.ceil(0.95 * len(xs)) - 1)
    return {"n": len(xs), "p50": statistics.median(xs), "p95": xs[idx], "max": xs[-1], "samples": xs}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    owner = json.loads((LOG / "rank6.json").read_text())
    source1 = json.loads((LOG / "rank1.json").read_text())
    source11 = json.loads((LOG / "rank11.json").read_text())
    rank0 = json.loads((LOG / "rank0.json").read_text())
    raw = json.loads((LOG / "cost_microbench_raw.json").read_text())

    sync_samples = []
    for rank in range(16):
        d = json.loads((LOG / f"rank{rank}.json").read_text())
        sync_samples.extend(d["samples"]["sync_commit_s"])

    moe_layer_samples = []
    moe_prefill_totals = []
    for rank in range(16):
        rows = [json.loads(x) for x in (LOG / f"moeforward_rank{rank}.jsonl").read_text().splitlines()]
        prefill = rows[:MOE_LAYERS]
        moe_layer_samples.extend(r["duration_s"] for r in prefill)
        moe_prefill_totals.append(sum(r["duration_s"] for r in prefill))
    layer_ms_p95 = stats(moe_layer_samples)["p95"] * 1000.0
    layer_ms_p50 = stats(moe_layer_samples)["p50"] * 1000.0
    tasks_per_layer = TOKENS * TOP_K
    unit_ms_lower = layer_ms_p50 / tasks_per_layer
    # Use the measured layer p95 as an optimistic upper unit.
    unit_ms_upper = layer_ms_p95 / tasks_per_layer

    cold = stats(owner["samples"]["cold_install_s"]) 
    warm = stats(owner["samples"]["warm_reuse_s"]) 
    cross = stats(owner["samples"]["cross_layer_reinstall_s"]) 
    transfer = stats(owner["samples"]["transfer_s"]) 
    slot_copy = stats(owner["samples"]["slot_copy_s"]) 
    ready = stats(owner["samples"]["ready_wait_s"]) 
    sync = stats(sync_samples)

    model = {
        "version": "w4a8-global-k32-cost-model-v1",
        "status": "COST_MODEL_PARTIAL",
        "reason": (
            "install, warm reuse, cross-layer reinstall, ready/commit and 16-rank "
            "sync were measured on real W4A8 expert state; the final single-"
            "dispatch/single-combine split path is not available in this campaign, "
            "so split deltas are null.  A measured whole-MoE-forward envelope is "
            "used as a conservative upper bound for gating."
        ),
        "units": "milliseconds unless stated otherwise",
        "environment": {
            "host": "npu1-23",
            "model": "/data_lib/data/models/GLM-5.2-w4a8",
            "TP": 16,
            "EP": 16,
            "DP": 1,
            "global_K": 32,
            "acl_format_mode": "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1",
            "all_ranks": 16,
            "request_tokens": TOKENS,
            "moe_layers": MOE_LAYERS,
            "top_k": TOP_K,
        },
        "real_action": {
            "cold": owner["cold_action"],
            "cross_layer": owner["cross_action"],
            "transfer_bytes": owner["transfer_bytes_per_action"],
            "fields": owner["field_names"],
        },
        "C_install_p50": cold["p50"] * 1000.0,
        "C_install_p95": cold["p95"] * 1000.0,
        "C_install_max": cold["max"] * 1000.0,
        "C_reuse_p50": warm["p50"] * 1000.0,
        "C_reuse_p95": warm["p95"] * 1000.0,
        "C_cross_layer_install_p50": cross["p50"] * 1000.0,
        "C_cross_layer_install_p95": cross["p95"] * 1000.0,
        "C_transfer_p50": transfer["p50"] * 1000.0,
        "C_transfer_p95": transfer["p95"] * 1000.0,
        "C_slot_copy_p50": slot_copy["p50"] * 1000.0,
        "C_slot_copy_p95": slot_copy["p95"] * 1000.0,
        "C_ready_wait_p95": ready["p95"] * 1000.0,
        "C_sync_p95": sync["p95"] * 1000.0,
        "C_commit_p95": ready["p95"] * 1000.0,
        "C_dispatch_delta_p95": None,
        "C_combine_delta_p95": None,
        "C_dispatch_combine_envelope_p95": layer_ms_p95,
        "C_dispatch_combine_status": "MEASURED_WHOLE_MOE_FORWARD_CONSERVATIVE_ENVELOPE_NOT_SPLIT_DELTA",
        "C_moe_layer_p50": layer_ms_p50,
        "C_moe_layer_p95": layer_ms_p95,
        "C_token_task_ms_p50": unit_ms_lower,
        "C_token_task_ms_p95": unit_ms_upper,
        "C_overlap_exposed": raw["overlap_probe"].get("exposed_copy_ms"),
        "C_overlap_status": raw["overlap_probe"]["status"],
        "C_planner": None,
        "safety_margin": 1.0,
        "measurement_completeness": {
            "cold_install": "MEASURED_REAL_W4A8_5X",
            "warm_reuse": "MEASURED_REAL_W4A8_5X",
            "cross_layer_reuse": "MEASURED_REAL_W4A8_5X",
            "all_gather_hash_owner_generation_ready_commit": "MEASURED_16_RANK_5X",
            "dispatch_delta": "NOT_MEASURED_SINGLE_IMPLEMENTATION_UNAVAILABLE",
            "combine_delta": "NOT_MEASURED_SINGLE_IMPLEMENTATION_UNAVAILABLE",
            "overlap": "PARTIAL_LOCAL_COPY_VS_MATMUL_DEEPEP_HCCL_NOT_TESTED",
            "planner": "PENDING",
        },
        "raw_samples": {
            "owner_rank": 6,
            "cold_install_ms": [x * 1000.0 for x in owner["samples"]["cold_install_s"]],
            "warm_reuse_ms": [x * 1000.0 for x in owner["samples"]["warm_reuse_s"]],
            "cross_layer_reinstall_ms": [x * 1000.0 for x in owner["samples"]["cross_layer_reinstall_s"]],
            "ready_wait_ms": [x * 1000.0 for x in owner["samples"]["ready_wait_s"]],
            "sync_commit_ms": [x * 1000.0 for x in sync_samples],
            "moe_prefill_total_ms_by_rank": [x * 1000.0 for x in moe_prefill_totals],
        },
        "hbm": {
            "max_allocated_bytes": owner["hbm"]["max_allocated_after"],
            "scratch_allocation_peak_bytes": owner["hbm"]["max_allocated_after_alloc"],
            "base_allocated_bytes": owner["hbm"]["allocated_before"],
        },
        "provenance": {
            "cost_microbench_raw_sha256": sha(LOG / "cost_microbench_raw.json"),
            "owner_rank6_sha256": sha(LOG / "rank6.json"),
            "request_result_sha256": sha(CAMP / "RESULTS/cost_microbench_request_8192.json"),
            "moeforward_rank0_sha256": sha(LOG / "moeforward_rank0.jsonl"),
        },
        "forbidden_old_constants_used": [],
    }
    if OUT.exists():
        try:
            old = json.loads(OUT.read_text())
            if isinstance(old.get("C_planner"), (int, float)):
                model["C_planner"] = old["C_planner"]
                model["measurement_completeness"]["planner"] = "MEASURED_CPU_GATED_DRY_RUN"
        except Exception:
            pass
    OUT.write_text(json.dumps(model, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: model[k] for k in (
        "status", "C_install_p50", "C_install_p95", "C_reuse_p50", "C_reuse_p95",
        "C_sync_p95", "C_dispatch_combine_envelope_p95", "C_token_task_ms_p50",
        "C_token_task_ms_p95", "C_overlap_exposed",
    )}, indent=2))


if __name__ == "__main__":
    main()
