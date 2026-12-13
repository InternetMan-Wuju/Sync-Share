"""W4A8 global-K32 cost microbenchmark hook.

This module is loaded only through SGLang's --forward-hooks mechanism.  It
does not install experts into the serving path.  On the first layer-3 forward
it uses the real W4A8 runtime expert state to benchmark one transfer action
and one same-slot cross-layer reinstall action selected from the frozen M3
global-K32 plan.  All 16 ranks participate in synchronization.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch

_STATE = {
    "rank": None,
    "hook_calls": 0,
    "bench_started": False,
    "bench_done": False,
    "error": None,
    "wrapped": False,
    "phase": None,
}
_FIELDS = (
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_offset",
    "w13_weight_bias",
    "w13_scale_bias",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_offset",
    "w2_weight_bias",
    "w2_scale_bias",
)


def _rank() -> int:
    if _STATE["rank"] is None:
        _STATE["rank"] = int(torch.distributed.get_rank()) if torch.distributed.is_initialized() else -1
    return int(_STATE["rank"])


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _append_jsonl(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")


def _marker(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _tensor_meta(t: torch.Tensor) -> dict:
    fmt = None
    try:
        import torch_npu

        fmt = int(torch_npu.get_npu_format(t))
    except Exception:
        pass
    return {
        "dtype": str(t.dtype),
        "shape": [int(x) for x in t.shape],
        "stride": [int(x) for x in t.stride()],
        "storage_offset": int(t.storage_offset()),
        "contiguous": bool(t.is_contiguous()),
        "format": fmt,
        "nbytes": int(t.numel() * t.element_size()),
    }


def _safe_clone(t: torch.Tensor) -> torch.Tensor:
    """Materialize a storage_offset=0 ND transfer buffer from a real slice."""
    out = torch.empty(tuple(t.shape), dtype=t.dtype, device=t.device)
    out.copy_(t)
    return out


def _p50_p95_max(samples):
    vals = sorted(float(x) for x in samples)
    if not vals:
        return {"n": 0, "p50": None, "p95": None, "max": None}
    idx = max(0, math.ceil(0.95 * len(vals)) - 1)
    return {"n": len(vals), "p50": statistics.median(vals), "p95": vals[idx], "max": vals[-1]}


def _load_actions(plan_path: Path):
    plan = json.loads(plan_path.read_text())
    actions = [a for layer in plan["layers"] for a in layer["actions"]]
    cold = next(a for a in actions if int(a["slot_id"]) == 12 and int(a["layer"]) == 0)
    cross = next(
        a
        for a in actions
        if int(a["slot_id"]) == int(cold["slot_id"])
        and int(a["layer"]) > int(cold["layer"])
        and int(a["owner_rank"]) == int(cold["owner_rank"])
    )
    return cold, cross


def _install_layer_forward_wrapper(out_dir: Path, marker_path: Path):
    if _STATE["wrapped"]:
        return
    _STATE["wrapped"] = True
    from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE

    orig_forward = DeepEPMoE.forward

    def timed_forward(self, *args, **kwargs):
        marker = _marker(marker_path)
        phase = marker.get("phase")
        request_id = marker.get("request_id")
        if phase != "cost_microbench":
            return orig_forward(self, *args, **kwargs)
        try:
            torch.npu.synchronize()
            t0 = time.perf_counter()
            result = orig_forward(self, *args, **kwargs)
            torch.npu.synchronize()
            dt = time.perf_counter() - t0
            _append_jsonl(
                out_dir / f"moeforward_rank{_rank()}.jsonl",
                {
                    "rank": _rank(),
                    "request_id": request_id,
                    "layer_id": int(getattr(self, "layer_id", -1)),
                    "duration_s": dt,
                    "phase": phase,
                },
            )
            return result
        except Exception as exc:
            _append_jsonl(
                out_dir / f"benchmark_error_rank{_rank()}.jsonl",
                {"rank": _rank(), "where": "moeforward", "error": repr(exc), "layer_id": int(getattr(self, "layer_id", -1))},
            )
            raise

    DeepEPMoE.forward = timed_forward


def _sync_all():
    torch.distributed.barrier()


def _transfer_state(source_rank: int, dest_rank: int, source_idx: int, dest_scratch: list, specs: list) -> dict:
    """Atomically transfer all real expert-state fields from source to dest."""
    rank = _rank()
    ops = []
    materialized = []
    sync_times = {}
    t_prepare0 = time.perf_counter()
    if rank == source_rank:
        # The source tensors are created by the caller in `materialized` order;
        # this branch is filled by `_transfer_once` below.
        pass
    t_prepare = time.perf_counter() - t_prepare0

    t0 = time.perf_counter()
    if ops:
        reqs = torch.distributed.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
    torch.npu.synchronize()
    transfer = time.perf_counter() - t0
    return {"prepare_s": t_prepare, "transfer_s": transfer, "ops": len(ops), "sync_times": sync_times}


def _atomic_transfer(source_tensors, dest_scratch, source_rank: int, dest_rank: int):
    rank = _rank()
    ops = []
    t0 = time.perf_counter()
    materialized = []
    if rank == source_rank:
        for t in source_tensors:
            m = _safe_clone(t)
            materialized.append(m)
            ops.append(torch.distributed.P2POp(torch.distributed.isend, m, dest_rank))
    elif rank == dest_rank:
        for t in dest_scratch:
            ops.append(torch.distributed.P2POp(torch.distributed.irecv, t, source_rank))
    prepare = time.perf_counter() - t0

    t1 = time.perf_counter()
    if ops:
        reqs = torch.distributed.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
    torch.npu.synchronize()
    transfer = time.perf_counter() - t1
    return materialized, prepare, transfer, len(ops)


def _field_slices(experts, local_idx: int):
    out = []
    for name in _FIELDS:
        t = getattr(experts, name, None)
        if t is None or not torch.is_tensor(t):
            continue
        if t.ndim < 1 or int(t.shape[0]) <= local_idx:
            raise RuntimeError(f"{name}: leading dimension too small for idx={local_idx}: {tuple(t.shape)}")
        out.append((name, t[local_idx]))
    required = {"w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"}
    missing = required - {n for n, _ in out}
    if missing:
        raise RuntimeError(f"missing required W4A8 fields: {sorted(missing)}")
    return out


def _run_benchmark(module, config: dict):
    if _STATE["bench_started"] or _STATE["bench_done"]:
        return
    _STATE["bench_started"] = True
    out_dir = Path(config.get("out_dir", "/exp-logs/cost_microbench"))
    marker_path = Path(config.get("marker", "/exp-logs/active_request.json"))
    plan_path = Path(config.get("plan", "/runexp/m3_ungated_plan_32k.json"))
    repeats = int(config.get("repeats", 5))
    rank = _rank()
    world = int(torch.distributed.get_world_size())
    if world != 16:
        raise RuntimeError(f"expected world_size=16, got {world}")

    cold, cross = _load_actions(plan_path)
    experts = module.experts
    local_idx_cold = int(cold["expert"]) % 16
    local_idx_cross = int(cross["expert"]) % 16
    fields_cold = _field_slices(experts, local_idx_cold)
    fields_cross = _field_slices(experts, local_idx_cross)
    names = [n for n, _ in fields_cold]
    if names != [n for n, _ in fields_cross]:
        raise RuntimeError("cold/cross fields differ")

    meta_local = {
        "rank": rank,
        "fields": {n: _tensor_meta(t) for n, t in fields_cold},
        "hbm_allocated": int(torch.npu.memory_allocated()),
        "hbm_reserved": int(torch.npu.memory_reserved()),
        "hbm_max_allocated_before": int(torch.npu.max_memory_allocated()),
    }
    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, meta_local)
    source_meta = gathered[int(cold["source_rank"])]["fields"]
    transfer_bytes = sum(int(source_meta[n]["nbytes"]) for n in names)

    # The destination owns a real-shaped slot scratch.  It is intentionally
    # not wired into the model's expert map; this is a cost probe only.
    dest_scratch = [
        torch.empty(tuple(gathered[int(cold["source_rank"])]["fields"][n]["shape"]),
                    dtype=fields_cold[i][1].dtype, device=fields_cold[i][1].device)
        if rank == int(cold["target_rank"]) else None
        for i, n in enumerate(names)
    ]
    dest_slot = [
        torch.empty_like(t) if t is not None else None for t in dest_scratch
    ]
    hbm_after_alloc = int(torch.npu.max_memory_allocated())

    cold_samples = []
    warm_samples = []
    cross_samples = []
    sync_samples = []
    prepare_samples = []
    copy_samples = []
    ready_wait_samples = []
    transfer_samples = []
    event_rows = []
    cold_source = int(cold["source_rank"])
    cold_dest = int(cold["target_rank"])
    cross_source = int(cross["source_rank"])
    cross_dest = int(cross["target_rank"])

    for i in range(repeats):
        _sync_all()
        t0 = time.perf_counter()
        source_tensors = [t for _, t in fields_cold]
        mat, prepare, transfer, nops = _atomic_transfer(source_tensors, dest_scratch, cold_source, cold_dest)
        if rank == cold_dest:
            tc0 = time.perf_counter()
            for dst, src in zip(dest_slot, dest_scratch):
                dst.copy_(src)
            torch.npu.synchronize()
            copy_s = time.perf_counter() - tc0
        else:
            copy_s = 0.0
        t_ready0 = time.perf_counter()
        _sync_all()
        ready_s = time.perf_counter() - t_ready0
        torch.npu.synchronize()
        total = time.perf_counter() - t0
        cold_samples.append(total)
        prepare_samples.append(prepare)
        transfer_samples.append(transfer)
        copy_samples.append(copy_s)
        ready_wait_samples.append(ready_s)
        event_rows.append({
            "kind": "cold_install", "iteration": i, "layer": int(cold["layer"]),
            "expert": int(cold["expert"]), "source_rank": cold_source,
            "owner_rank": cold_dest, "slot_id": int(cold["slot_id"]),
            "generation": int(cold["generation"]), "transfer_bytes": transfer_bytes,
            "ops": nops, "prepare_s": prepare, "transfer_s": transfer,
            "slot_copy_s": copy_s, "ready_wait_s": ready_s, "total_s": total,
            "fallback": False,
        })

    for i in range(repeats):
        _sync_all()
        t0 = time.perf_counter()
        # READY slot: generation/owner check only, no transfer/copy.
        if rank == cold_dest:
            _ = int(cold["generation"]) == int(cold["generation"])
            _ = int(cold["owner_rank"]) == rank
        torch.npu.synchronize()
        reuse_s = time.perf_counter() - t0
        warm_samples.append(reuse_s)
        event_rows.append({
            "kind": "warm_reuse", "iteration": i, "layer": int(cold["layer"]),
            "expert": int(cold["expert"]), "owner_rank": cold_dest,
            "slot_id": int(cold["slot_id"]), "generation": int(cold["generation"]),
            "reuse_s": reuse_s,
        })

    for i in range(repeats):
        _sync_all()
        t0 = time.perf_counter()
        source_tensors_cross = [t for _, t in fields_cross]
        mat, prepare, transfer, nops = _atomic_transfer(source_tensors_cross, dest_scratch, cross_source, cross_dest)
        if rank == cross_dest:
            tc0 = time.perf_counter()
            for dst, src in zip(dest_slot, dest_scratch):
                dst.copy_(src)
            torch.npu.synchronize()
            copy_s = time.perf_counter() - tc0
        else:
            copy_s = 0.0
        _sync_all()
        cross_total = time.perf_counter() - t0
        cross_samples.append(cross_total)
        event_rows.append({
            "kind": "cross_layer_reinstall", "iteration": i,
            "old_layer": int(cold["layer"]), "old_expert": int(cold["expert"]),
            "new_layer": int(cross["layer"]), "new_expert": int(cross["expert"]),
            "source_rank": cross_source, "owner_rank": cross_dest,
            "slot_id": int(cross["slot_id"]), "old_generation": int(cold["generation"]),
            "new_generation": int(cross["generation"]),
            "transfer_bytes": transfer_bytes, "ops": nops,
            "prepare_s": prepare, "transfer_s": transfer, "slot_copy_s": copy_s,
            "total_s": cross_total, "fallback": False,
        })

    # All-gather a deterministic plan hash fragment, owner/generation checks,
    # READY all-reduce and commit barrier.  Each repeat includes every rank.
    plan_hash = hashlib.sha256(
        json.dumps({"cold": cold, "cross": cross}, sort_keys=True, separators=(",", ":")).encode()
    ).digest()
    hash_tensor = torch.tensor(list(plan_hash[:8]), dtype=torch.uint8, device=fields_cold[0][1].device)
    owner_tensor = torch.tensor([cold_dest, int(cold["generation"])], dtype=torch.int64, device=hash_tensor.device)
    for i in range(repeats):
        _sync_all()
        t0 = time.perf_counter()
        gathered_hash = [torch.empty_like(hash_tensor) for _ in range(world)]
        torch.distributed.all_gather(gathered_hash, hash_tensor)
        ok = all(torch.equal(x, hash_tensor) for x in gathered_hash)
        owner_gathered = [torch.empty_like(owner_tensor) for _ in range(world)]
        torch.distributed.all_gather(owner_gathered, owner_tensor)
        ready = torch.ones(1, dtype=torch.int32, device=hash_tensor.device)
        torch.distributed.all_reduce(ready, op=torch.distributed.ReduceOp.MIN)
        _sync_all()
        torch.npu.synchronize()
        sync_s = time.perf_counter() - t0
        sync_samples.append(sync_s)
        event_rows.append({
            "kind": "sync_commit", "iteration": i, "all_hash_equal": bool(ok),
            "owner_generation_consistent": all(torch.equal(x, owner_tensor) for x in owner_gathered),
            "ready": bool(int(ready.item())), "sync_commit_s": sync_s,
        })

    # Conservative overlap probe: materialized local copy on a non-default
    # stream while a foreground matmul runs.  This intentionally does not claim
    # DeepEP/HCCL foreground overlap.
    overlap = {"status": "OVERLAP_UNSAFE", "reason": "not_attempted"}
    try:
        if rank == cold_dest and dest_scratch:
            stream = torch.npu.Stream()
            ev_start = torch.npu.Event(enable_timing=True)
            ev_copy_done = torch.npu.Event(enable_timing=True)
            ev_compute_done = torch.npu.Event(enable_timing=True)
            x = torch.randn((1024, 1024), dtype=torch.bfloat16, device=hash_tensor.device)
            y = torch.randn((1024, 1024), dtype=torch.bfloat16, device=hash_tensor.device)

            def copy_job():
                for dst, src in zip(dest_slot, dest_scratch):
                    dst.copy_(src)
                torch.npu.synchronize(stream)

            ev_start.record()
            with torch.npu.stream(stream):
                copy_job()
                ev_copy_done.record()
            # Foreground compute on default stream; synchronize by event.
            for _ in range(3):
                z = torch.matmul(x, y)
                torch.npu.synchronize()
            ev_compute_done.record()
            torch.npu.synchronize()
            copy_ms = ev_start.elapsed_time(ev_copy_done)
            total_ms = ev_start.elapsed_time(ev_compute_done)
            overlap = {
                "status": "OVERLAP_PARTIAL",
                "scope": "local_copy_vs_matmul",
                "reason": "DeepEP/HCCL foreground overlap not exercised",
                "copy_wall_ms": copy_ms,
                "observed_window_ms": total_ms,
                "exposed_copy_ms": max(0.0, total_ms - copy_ms),
                "overlap_ratio": None if total_ms <= 0 else max(0.0, min(1.0, 1.0 - max(0.0, total_ms - copy_ms) / copy_ms)),
                "communication_contention": "NOT_MEASURED",
                "ready_wait_ms": None,
            }
    except Exception as exc:
        overlap = {"status": "OVERLAP_UNSAFE", "reason": repr(exc)}

    result = {
        "rank": rank,
        "world_size": world,
        "mode": "W4A8_ND_TRANSFER_REAL_EXPERT_STATE",
        "acl_format_mode": "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1",
        "repeats": repeats,
        "cold_action": cold,
        "cross_action": cross,
        "field_names": names,
        "field_meta_source_rank": source_meta,
        "transfer_bytes_per_action": transfer_bytes,
        "hbm": {
            "allocated_before": int(meta_local["hbm_allocated"]),
            "reserved_before": int(meta_local["hbm_reserved"]),
            "max_allocated_before": int(meta_local["hbm_max_allocated_before"]),
            "max_allocated_after_alloc": hbm_after_alloc,
            "max_allocated_after": int(torch.npu.max_memory_allocated()),
        },
        "samples": {
            "cold_install_s": cold_samples,
            "warm_reuse_s": warm_samples,
            "cross_layer_reinstall_s": cross_samples,
            "prepare_s": prepare_samples,
            "transfer_s": transfer_samples,
            "slot_copy_s": copy_samples,
            "ready_wait_s": ready_wait_samples,
            "sync_commit_s": sync_samples,
        },
        "summary": {
            "cold_install": _p50_p95_max(cold_samples),
            "warm_reuse": _p50_p95_max(warm_samples),
            "cross_layer_reinstall": _p50_p95_max(cross_samples),
            "prepare": _p50_p95_max(prepare_samples),
            "transfer": _p50_p95_max(transfer_samples),
            "slot_copy": _p50_p95_max(copy_samples),
            "ready_wait": _p50_p95_max(ready_wait_samples),
            "sync_commit": _p50_p95_max(sync_samples),
        },
        "events": event_rows,
        "overlap_probe": overlap,
        "errors": [],
    }
    _write_json(out_dir / f"rank{rank}.json", result)
    torch.distributed.barrier()
    if rank == 0:
        # Assemble a compact cross-rank summary from rank files.
        ranks = []
        for r in range(world):
            ranks.append(json.loads((out_dir / f"rank{r}.json").read_text()))
        summary = {
            "mode": result["mode"],
            "acl_format_mode": result["acl_format_mode"],
            "world_size": world,
            "repeats": repeats,
            "cold_action": cold,
            "cross_action": cross,
            "transfer_bytes_per_action": transfer_bytes,
            "field_names": names,
            "aggregate": {
                key: _p50_p95_max([x for rr in ranks for x in rr["samples"][key]])
                for key in ("cold_install_s", "warm_reuse_s", "cross_layer_reinstall_s", "transfer_s", "slot_copy_s", "ready_wait_s", "sync_commit_s")
            },
            "hbm_max_allocated": max(rr["hbm"]["max_allocated_after"] for rr in ranks),
            "all_rank_hash_consistent": all(
                all(e.get("all_hash_equal", True) for e in rr["events"] if e["kind"] == "sync_commit")
                for rr in ranks
            ),
            "all_ready": all(
                all(e.get("ready", True) for e in rr["events"] if e["kind"] == "sync_commit")
                for rr in ranks
            ),
            "overlap_probe": next((rr["overlap_probe"] for rr in ranks if rr["overlap_probe"]["status"] != "OVERLAP_UNSAFE"), ranks[0]["overlap_probe"]),
            "errors": [rr["errors"] for rr in ranks if rr["errors"]],
        }
        _write_json(out_dir / "cost_microbench_raw.json", summary)
    _STATE["bench_done"] = True


def make_hook(config):
    out_dir = Path(config.get("out_dir", "/exp-logs/cost_microbench"))
    marker_path = Path(config.get("marker", "/exp-logs/active_request.json"))
    plan_path = Path(config.get("plan", "/runexp/m3_ungated_plan_32k.json"))
    _install_layer_forward_wrapper(out_dir, marker_path)

    def hook(module, args, output):
        _STATE["hook_calls"] += 1
        if _STATE["bench_done"] or _STATE["bench_started"]:
            return
        if int(getattr(module, "layer_id", -1)) != 3:
            return
        marker = _marker(marker_path)
        if marker.get("phase") != "cost_microbench":
            return
        try:
            _run_benchmark(module, {"out_dir": str(out_dir), "marker": str(marker_path), "plan": str(plan_path), "repeats": int(config.get("repeats", 5))})
        except Exception as exc:
            _STATE["error"] = repr(exc)
            _append_jsonl(out_dir / f"benchmark_error_rank{_rank()}.jsonl", {"rank": _rank(), "error": repr(exc)})
            # Keep serving alive; the benchmark is diagnostic.
            _STATE["bench_done"] = True

    return hook
