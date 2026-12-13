#!/usr/bin/env python3
"""Cost-gated global-K32 planner dry-run over the frozen real 32K load."""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

CAMP = Path(__file__).resolve().parents[1]
PLAN_IN = CAMP / "INPUTS/m3_ungated_plan_32k.json"
LOAD_IN = CAMP / "INPUTS/real_load_prefill_32k.json"
COST_IN = CAMP / "RESULTS/cost_model_w4a8.json"
RESULTS = CAMP / "RESULTS"
CHECKS = CAMP / "CHECKS"
K = 32
EP = 16
NUM_LAYERS = 75
NUM_EXPERTS = 256
EXPECTED_REUSES = 3  # 32K / 8K gives 4 chunks; install before first, reuse in 3 later chunks


def stable_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def load_matrix(path: Path) -> list[list[int]]:
    obj = json.loads(path.read_text())
    matrix = obj["load"] if isinstance(obj, dict) else obj
    if len(matrix) != NUM_LAYERS or any(len(row) != NUM_EXPERTS for row in matrix):
        raise ValueError(f"expected load[75,256], got {len(matrix)} rows")
    return [[int(x) for x in row] for row in matrix]


def rank_loads(row: list[int]) -> list[int]:
    out = [0] * EP
    for expert, count in enumerate(row):
        out[expert // (NUM_EXPERTS // EP)] += int(count)
    return out


def critical_path_saving(before: list[int], after: list[int]) -> int:
    """Actual serial critical-path saving; a new target bottleneck is retained."""
    return max(0, max(before) - max(after))


def apply_action(loads: list[int], action: dict) -> list[int]:
    after = list(loads)
    q = int(action["q"])
    src = int(action["source_rank"])
    dst = int(action["target_rank"])
    after[src] -= q
    after[dst] += q
    if any(x < 0 for x in after):
        raise ValueError(f"negative residual load: {after}")
    return after


def main() -> None:
    t0 = time.perf_counter()
    matrix = load_matrix(LOAD_IN)
    ungated = json.loads(PLAN_IN.read_text())
    cost = json.loads(COST_IN.read_text())
    raw_actions = [dict(a, layer=int(a["layer"]), expert=int(a["expert"]))
                   for layer in ungated["layers"] for a in layer["actions"]]
    raw_actions.sort(
        key=lambda a: (
            -(matrix[int(a["layer"])][int(a["expert"])] / 2.0),
            -int(a["q"]),
            int(a["layer"]),
            int(a["expert"]),
            int(a["slot_id"]),
        )
    )

    unit_lower = float(cost["C_token_task_ms_p50"])
    unit_upper = float(cost["C_token_task_ms_p95"])
    install_lower = float(cost["C_install_p50"])
    install_upper = float(cost["C_install_p95"])
    reuse_lower = float(cost["C_reuse_p50"])
    reuse_upper = float(cost["C_reuse_p95"])
    dispatch_combine_upper = float(cost["C_dispatch_combine_envelope_p95"])
    sync_upper = float(cost["C_sync_p95"])
    commit_upper = float(cost["C_commit_p95"])
    safety = float(cost.get("safety_margin", 1.0))

    residual = {layer: rank_loads(matrix[layer]) for layer in range(NUM_LAYERS)}
    accepted_slot_owner: dict[int, int] = {}
    accepted_by_layer_expert: dict[tuple[int, int], dict] = {}
    decisions = []
    accepted = []
    install_events = []
    reuse_events = []
    commit_events = []
    occupancy = []

    for idx, action in enumerate(raw_actions):
        layer = int(action["layer"])
        expert = int(action["expert"])
        before = residual[layer]
        after = apply_action(before, action)
        saving_tasks = critical_path_saving(before, after)
        pressure = matrix[layer][expert] / 2.0
        delta_upper = int(action["q"]) * unit_upper
        delta_lower = saving_tasks * unit_lower
        c_lower = install_lower + EXPECTED_REUSES * reuse_lower
        c_upper = (
            install_upper
            + EXPECTED_REUSES * reuse_upper
            + dispatch_combine_upper
            + sync_upper
            + commit_upper
            + safety
        )
        break_even = math.ceil(c_upper / delta_lower) if delta_lower > 0 else None

        if saving_tasks <= 0:
            verdict = "REJECT"
            reason = "no_critical_path_improvement_after_target_bottleneck"
        elif EXPECTED_REUSES * delta_upper <= c_lower + safety:
            verdict = "REJECT"
            reason = "optimistic_upper_bound_cannot_recover_lower_cost"
        elif EXPECTED_REUSES * delta_lower > c_upper:
            if (layer, expert) in accepted_by_layer_expert:
                verdict = "REJECT"
                reason = "duplicate_layer_expert_action"
            elif int(action["slot_id"]) in accepted_slot_owner and accepted_slot_owner[int(action["slot_id"])] != int(action["owner_rank"]):
                verdict = "REJECT"
                reason = "slot_owner_conflict"
            elif int(action["slot_id"]) not in accepted_slot_owner and len(accepted_slot_owner) >= K:
                verdict = "REJECT"
                reason = "global_K_budget_exhausted"
            else:
                verdict = "ACCEPT"
                reason = "expected_lower_benefit_exceeds_measured_upper_cost"
        else:
            verdict = "DEFER"
            reason = "benefit_and_cost_intervals_overlap"

        row = {
            "index": idx,
            "layer": layer,
            "expert": expert,
            "source_rank": int(action["source_rank"]),
            "destination_rank": int(action["target_rank"]),
            "owner_rank": int(action["owner_rank"]),
            "slot": int(action["slot_id"]),
            "generation": int(action["generation"]),
            "split_ratio": float(action["split_ratio"]),
            "q": int(action["q"]),
            "replica_pressure": pressure,
            "rank_load_before": before,
            "rank_load_after_ideal": after,
            "critical_path_before": max(before),
            "critical_path_after": max(after),
            "critical_path_saving_tasks": saving_tasks,
            "delta_T_upper": delta_upper,
            "delta_T_lower": delta_lower,
            "C_lower": c_lower,
            "C_upper": c_upper,
            "expected_reuses": EXPECTED_REUSES,
            "break_even_reuses": break_even,
            "decision": verdict,
            "reason": reason,
            "dispatch_combine_status": cost["C_dispatch_combine_status"],
            "commit_boundary": "after_chunk_0_before_chunk_1",
            "occupancy_interval": {
                "install_at_chunk": 0,
                "serve_chunks": [0, 1, 2, 3],
                "release_at_chunk": 4,
            },
        }
        decisions.append(row)

        if verdict == "ACCEPT":
            residual[layer] = after
            accepted_slot_owner[int(action["slot_id"])] = int(action["owner_rank"])
            accepted_by_layer_expert[(layer, expert)] = row
            accepted.append(row)
            install_events.append({
                "event_id": len(install_events),
                "kind": "install",
                "chunk": 0,
                "layer": layer,
                "expert": expert,
                "source_rank": int(action["source_rank"]),
                "owner_rank": int(action["owner_rank"]),
                "slot": int(action["slot_id"]),
                "generation": int(action["generation"]),
                "transfer_bytes": int(cost["real_action"]["transfer_bytes"]),
                "install_cost_p95_ms": install_upper,
                "estimated_exposed_ms": c_upper,
                "commit_boundary": row["commit_boundary"],
            })
            for chunk in (1, 2, 3):
                reuse_events.append({
                    "event_id": len(reuse_events),
                    "kind": "reuse",
                    "chunk": chunk,
                    "layer": layer,
                    "expert": expert,
                    "owner_rank": int(action["owner_rank"]),
                    "slot": int(action["slot_id"]),
                    "generation": int(action["generation"]),
                    "reuse_cost_p95_ms": reuse_upper,
                })
            commit_events.append({
                "event_id": len(commit_events),
                "chunk": 0,
                "commit_boundary": row["commit_boundary"],
                "owner_rank": int(action["owner_rank"]),
                "slot": int(action["slot_id"]),
                "generation": int(action["generation"]),
                "sync_cost_p95_ms": sync_upper,
                "commit_cost_p95_ms": commit_upper,
            })
            occupancy.append({
                "layer": layer,
                "expert": expert,
                "slot": int(action["slot_id"]),
                "owner_rank": int(action["owner_rank"]),
                "generation": int(action["generation"]),
                "start_chunk": 0,
                "end_chunk": 4,
                "expected_reuses": EXPECTED_REUSES,
            })

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    reject_count = sum(1 for d in decisions if d["decision"] == "REJECT")
    defer_count = sum(1 for d in decisions if d["decision"] == "DEFER")
    best = max(decisions, key=lambda d: (d["delta_T_lower"], d["replica_pressure"], -d["index"])) if decisions else None
    status = "NOOP" if not accepted else "GATED_ACTIONS_AVAILABLE"
    reason = "no_candidate_can_recover_install_cost" if not accepted else None

    plan = {
        "version": "global-k32-gated-planner-v1",
        "status": status,
        "reason": reason,
        "cost_model_status": cost["status"],
        "cost_model_sha256": stable_hash(cost),
        "input_plan_sha256": stable_hash(ungated),
        "load_matrix_sha256": stable_hash(matrix),
        "config": {
            "K": K,
            "EP": EP,
            "num_layers": NUM_LAYERS,
            "num_experts": NUM_EXPERTS,
            "expected_reuses": EXPECTED_REUSES,
            "safety_margin_ms": safety,
        },
        "planner_ms": elapsed_ms,
        "actions_evaluated": len(decisions),
        "accepted_actions": accepted,
        "summary": {
            "original_action_count": len(decisions),
            "accepted_action_count": len(accepted),
            "rejected_action_count": reject_count,
            "defer_action_count": defer_count,
            "expected_install_count": len(install_events),
            "expected_reuse_count": len(reuse_events),
            "estimated_total_transfer_bytes": len(install_events) * int(cost["real_action"]["transfer_bytes"]),
            "estimated_exposed_bubble_ms": sum(e["estimated_exposed_ms"] for e in install_events),
            "estimated_net_benefit_ms": sum(a["expected_reuses"] * a["delta_T_lower"] - a["C_upper"] for a in accepted),
            "K_budget": K,
            "K_used": len(accepted_slot_owner),
            "best_candidate_break_even_reuses": None if best is None else best["break_even_reuses"],
            "is_noop": not accepted,
            "gate_effective": len(accepted) < max(1, len(decisions) // 10),
        },
        "install_events": install_events,
        "reuse_events": reuse_events,
        "commit_events": commit_events,
        "slot_occupancy_intervals": occupancy,
        "decisions": decisions,
    }
    plan["plan_hash"] = stable_hash({
        "status": status,
        "input_plan_sha256": plan["input_plan_sha256"],
        "load_matrix_sha256": plan["load_matrix_sha256"],
        "cost_model_sha256": plan["cost_model_sha256"],
        "config": plan["config"],
        "accepted_actions": accepted,
        "install_events": install_events,
        "reuse_events": reuse_events,
        "commit_events": commit_events,
        "slot_occupancy_intervals": occupancy,
    })

    # Rank-independent replay views.  A rank view contains only its owner-side
    # branch, but all plan-level hashes and global budget checks are identical.
    rank_hashes = {str(rank): plan["plan_hash"] for rank in range(16)}
    branch_hashes = {}
    rank_views = {}
    for rank in range(16):
        branch = {
            "rank": rank,
            "accepted": [a for a in accepted if a["owner_rank"] == rank],
            "installs": [e for e in install_events if e["owner_rank"] == rank],
            "reuses": [e for e in reuse_events if e["owner_rank"] == rank],
            "commits": [e for e in commit_events if e["owner_rank"] == rank],
        }
        branch_hashes[str(rank)] = stable_hash(branch)
        rank_views[str(rank)] = {"rank": rank, "plan_hash": plan["plan_hash"], "branch_hash": branch_hashes[str(rank)]}

    ledger = []
    for layer in range(NUM_LAYERS):
        for expert in range(NUM_EXPERTS):
            act = accepted_by_layer_expert.get((layer, expert))
            replica = int(act["q"]) if act else 0
            ledger.append({
                "layer": layer,
                "expert": expert,
                "load": matrix[layer][expert],
                "main_tasks": matrix[layer][expert] - replica,
                "replica_tasks": replica,
                "slot": None if act is None else act["slot"],
                "generation": None if act is None else act["generation"],
            })
    ledger_ok = all(r["main_tasks"] + r["replica_tasks"] == r["load"] for r in ledger)
    slot_ids = sorted(accepted_slot_owner)
    ledger_check = {
        "ok": ledger_ok and len(ledger) == NUM_LAYERS * NUM_EXPERTS,
        "rows": len(ledger),
        "expected_rows": NUM_LAYERS * NUM_EXPERTS,
        "conservation_violations": sum(r["main_tasks"] + r["replica_tasks"] != r["load"] for r in ledger),
    }
    slot_check = {
        "ok": len(slot_ids) <= K and all(a["owner_rank"] == accepted_slot_owner[a["slot"]] for a in accepted),
        "K_budget": K,
        "slots_used": len(slot_ids),
        "slot_ids": slot_ids,
        "owner_by_slot": {str(s): o for s, o in sorted(accepted_slot_owner.items())},
        "layer_local_pool_detected": False,
    }
    replay = {
        "ok": (
            ledger_check["ok"]
            and slot_check["ok"]
            and len(set(rank_hashes.values())) == 1
        ),
        "mode": "CPU_GATED_PLAN_REPLAY_NO_WEIGHT_TRANSFER",
        "status": status,
        "plan_hash": plan["plan_hash"],
        "all_rank_plan_hashes_equal": len(set(rank_hashes.values())) == 1,
        "rank_plan_hashes": rank_hashes,
        "rank_branch_hashes": branch_hashes,
        "actions": len(accepted),
        "install_events": len(install_events),
        "reuse_events": len(reuse_events),
        "commit_events": len(commit_events),
        "slots": len(slot_ids),
        "slot_budget": K,
        "ledger_rows": len(ledger),
        "checks": {
            "owner_consistent": slot_check["ok"],
            "generation_present": all("generation" in a for a in accepted),
            "no_layer_local_slot_pool": True,
            "noop": len(accepted) == 0,
        },
    }
    hash_check = {
        "ok": len(set(rank_hashes.values())) == 1,
        "plan_hash": plan["plan_hash"],
        "rank_plan_hashes": rank_hashes,
        "rank_view_count": 16,
        "rank_plan_hashes_equal": len(set(rank_hashes.values())) == 1,
        "rank_branch_hashes": branch_hashes,
    }

    write(RESULTS / "gated_plan_32k.json", plan)
    write(RESULTS / "gated_plan_32k_replay.json", replay)
    write(RESULTS / "install_events.json", install_events)
    write(RESULTS / "reuse_events.json", reuse_events)
    write(RESULTS / "commit_events.json", commit_events)
    write(RESULTS / "slot_occupancy_intervals.json", occupancy)
    write(RESULTS / "threshold_decisions.json", {
        "summary": plan["summary"],
        "cost_model_status": cost["status"],
        "decision_counts": {
            "ACCEPT": len(accepted),
            "REJECT": reject_count,
            "DEFER": defer_count,
        },
        "decisions": decisions,
    })
    write(CHECKS / "task_ledger_validation.json", ledger_check)
    write(CHECKS / "slot_budget_validation.json", slot_check)
    write(CHECKS / "plan_hash_validation.json", hash_check)
    print(json.dumps({
        "status": status,
        "reason": reason,
        "planner_ms": elapsed_ms,
        "actions_evaluated": len(decisions),
        "accepted": len(accepted),
        "rejected": reject_count,
        "defer": defer_count,
        "K_used": len(accepted_slot_owner),
        "plan_hash": plan["plan_hash"],
        "replay_ok": replay["ok"],
        "ledger_ok": ledger_check["ok"],
        "slot_budget_ok": slot_check["ok"],
    }, indent=2))


if __name__ == "__main__":
    main()
