"""M3.2 W4A8 single-dispatch/single-combine global-K split path.

Installed through SGLang --forward-hooks.  It patches DeepEPMoE.forward once,
after model construction but before the first request.  Replica slots are the
17th local communication expert of the *same* dispatcher used by the main
experts.  Main and replica tasks therefore share one dispatch and one combine.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist

_FIELDS = (
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_offset",
    "w13_scale_bias",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_offset",
    "w2_scale_bias",
)
_REQUIRED = set(_FIELDS)
_STATE: dict[str, Any] = {
    "rank": None,
    "world": None,
    "cfg": None,
    "actions_by_model_layer": {},
    "action_by_key": {},
    "slots": {},
    "installed": False,
    "install_in_progress": False,
    "patched": False,
    "migration_group": None,
    "map_version": 1,
    "request_id": None,
    "phase": None,
    "seq": 0,
    "fallbacks": 0,
}


def _stable_hash(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _marker(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _rank() -> int:
    if _STATE["rank"] is None:
        _STATE["rank"] = int(dist.get_rank()) if dist.is_initialized() else -1
    return int(_STATE["rank"])


def _tensor_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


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


def _safe_copy(t: torch.Tensor) -> torch.Tensor:
    out = torch.empty(tuple(t.shape), dtype=t.dtype, device=t.device)
    out.copy_(t)
    return out


def _state_slices(experts, local_idx: int) -> dict[str, torch.Tensor]:
    out = {}
    for name in _FIELDS:
        t = getattr(experts, name, None)
        if t is None or not torch.is_tensor(t):
            continue
        if t.ndim < 1 or int(t.shape[0]) <= local_idx:
            raise RuntimeError(f"{name}: leading dim {tuple(t.shape)} <= idx {local_idx}")
        out[name] = t[local_idx : local_idx + 1]
    missing = _REQUIRED - set(out)
    if missing:
        raise RuntimeError(f"missing W4A8 state fields: {sorted(missing)}")
    return out


def _slot_state(experts, slot_id: int, action: dict) -> dict[str, torch.Tensor]:
    key = int(slot_id)
    if key in _STATE["slots"]:
        return _STATE["slots"][key]
    if _rank() != int(action["owner_rank"]):
        raise RuntimeError("non-owner attempted to allocate slot")
    template = _state_slices(experts, 0)
    slot = {name: torch.empty_like(t) for name, t in template.items()}
    _STATE["slots"][key] = {
        "tensors": slot,
        "slot_id": key,
        "owner_rank": int(action["owner_rank"]),
        "layer": int(action["layer"]),
        "expert": int(action["expert"]),
        "generation": int(action["generation"]),
        "ready": False,
        "map_version": int(_STATE["map_version"]),
        "created_at": time.time(),
    }
    return slot


def _quant_info_from_state(state: dict[str, torch.Tensor]):
    from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo

    return AscendQuantInfo(
        w13_weight=state["w13_weight"],
        w2_weight=state["w2_weight"],
        w13_weight_scale=state.get("w13_weight_scale"),
        w2_weight_scale=state.get("w2_weight_scale"),
        w13_weight_offset=state.get("w13_weight_offset"),
        w2_weight_offset=state.get("w2_weight_offset"),
        w13_scale_bias=state.get("w13_scale_bias"),
        w2_scale_bias=state.get("w2_scale_bias"),
        w13_weight_bias=state.get("w13_weight_bias"),
        w2_weight_bias=state.get("w2_weight_bias"),
    )


def _quant_info_from_layer(layer):
    return _quant_info_from_state({name: getattr(layer, name) for name in _FIELDS if hasattr(layer, name)})


def _iter_inner_dispatchers(dispatcher):
    if hasattr(dispatcher, "_inners"):
        for inner in dispatcher._inners:
            yield from _iter_inner_dispatchers(inner)
        return
    if hasattr(dispatcher, "_normal_dispatcher"):
        yield dispatcher._normal_dispatcher
        return
    if hasattr(dispatcher, "_low_latency_dispatcher"):
        yield dispatcher._low_latency_dispatcher
        return
    yield dispatcher


def _set_dispatch_expert_width(experts, num_experts: int) -> None:
    for dispatcher in _iter_inner_dispatchers(experts.dispatcher):
        if hasattr(dispatcher, "num_experts"):
            dispatcher.num_experts = int(num_experts)
        if hasattr(dispatcher, "num_local_experts"):
            dispatcher.num_local_experts = int(num_experts) // int(_STATE["cfg"]["ep"])


def _init_runtime(cfg: dict) -> None:
    if _STATE["cfg"] is not None:
        return
    _STATE["cfg"] = cfg
    _STATE["rank"] = int(dist.get_rank())
    _STATE["world"] = int(dist.get_world_size())
    if _STATE["world"] != int(cfg["ep"]):
        raise RuntimeError(f"expected EP16 world, got {_STATE['world']}")
    actions = []
    for a in cfg["actions"]:
        a = dict(a)
        a["model_layer"] = int(a.get("model_layer", int(a["layer"]) + 3))
        actions.append(a)
        _STATE["actions_by_model_layer"].setdefault(int(a["model_layer"]), []).append(a)
        _STATE["action_by_key"][(int(a["layer"]), int(a["expert"]))] = a
    log_dir = Path(cfg.get("log_dir", "/exp-logs/m32"))
    log_dir.mkdir(parents=True, exist_ok=True)
    if cfg.get("enable_overlap_probe", False):
        try:
            _STATE["migration_group"] = dist.new_group(
                ranks=list(range(_STATE["world"])), backend="hccl"
            )
        except Exception as exc:
            _append(log_dir / f"rank{_STATE['rank']}.jsonl", {
                "kind": "migration_group_error", "error": repr(exc), "time": time.time()
            })
    _append(log_dir / f"rank{_STATE['rank']}.jsonl", {
        "kind": "init",
        "rank": _STATE["rank"],
        "world": _STATE["world"],
        "actions": actions,
        "config_hash": _stable_hash(cfg),
        "time": time.time(),
    })


def _install_slots_once(experts) -> None:
    if _STATE["installed"] or _STATE["install_in_progress"]:
        return
    _STATE["install_in_progress"] = True
    cfg = _STATE["cfg"]
    rank = _rank()
    log_dir = Path(cfg.get("log_dir", "/exp-logs/m32"))
    try:
        for action in cfg["actions"]:
            src_rank = int(action["source_rank"])
            owner = int(action["owner_rank"])
            slot_id = int(action["slot_id"])
            source_state = None
            if rank == src_rank:
                source_state = {
                    name: _safe_copy(t)
                    for name, t in _state_slices(experts, int(action["expert"]) % int(cfg["main_per_rank"])).items()
                }
            send_buffers = source_state if rank == src_rank else None
            recv_state = _slot_state(experts, slot_id, action) if rank == owner else None
            ops = []
            transfer_bytes = 0
            if rank == src_rank:
                for name in _FIELDS:
                    t = send_buffers[name]
                    transfer_bytes += int(t.numel() * t.element_size())
                    ops.append(torch.distributed.P2POp(torch.distributed.isend, t, owner))
            elif rank == owner:
                for name in _FIELDS:
                    t = recv_state[name]
                    ops.append(torch.distributed.P2POp(torch.distributed.irecv, t, src_rank))
            dist.barrier()
            t0 = time.perf_counter()
            if ops:
                reqs = torch.distributed.batch_isend_irecv(ops)
                for req in reqs:
                    req.wait()
            torch.npu.synchronize()
            transfer_time = time.perf_counter() - t0
            if rank == owner:
                st = _STATE["slots"][slot_id]
                st["ready"] = True
                st["generation"] = int(action["generation"])
                st["layer"] = int(action["layer"])
                st["expert"] = int(action["expert"])
                st["map_version"] = int(_STATE["map_version"])
            dist.barrier()
            row = {
                "kind": "cold_install",
                "rank": rank,
                "layer": int(action["layer"]),
                "expert": int(action["expert"]),
                "source_rank": src_rank,
                "owner_rank": owner,
                "slot_id": slot_id,
                "generation": int(action["generation"]),
                "transfer_bytes": transfer_bytes,
                "transfer_s": transfer_time,
                "hbm_max_allocated": int(torch.npu.max_memory_allocated()),
                "ready": bool(rank == owner and _STATE["slots"][slot_id]["ready"]),
                "fallback": False,
                "time": time.time(),
            }
            _append(log_dir / f"rank{rank}.jsonl", row)
        _STATE["installed"] = True
    finally:
        _STATE["install_in_progress"] = False


def _logical_ids(ids: torch.Tensor, model_layer: int) -> torch.Tensor:
    meta = None
    try:
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
        meta = get_global_expert_location_metadata()
    except Exception:
        pass
    if meta is None:
        return ids
    try:
        row = meta.physical_to_logical_map_cpu[int(model_layer)]
        return row.to(device=ids.device, dtype=torch.int64)[ids.to(torch.int64)]
    except Exception:
        return ids


def _split_topk(topk_output, action: dict):
    cfg = _STATE["cfg"]
    orig_ids = topk_output.topk_ids.clone()
    weights = topk_output.topk_weights.clone()
    logical = _logical_ids(orig_ids, int(action["model_layer"]))
    flat = logical.reshape(-1)
    mask = flat == int(action["expert"])
    count = int(mask.sum().item())
    q = (count * int(action["split_num"])) // int(action["split_den"])
    positions = torch.nonzero(mask, as_tuple=False).flatten()[:q]

    # The 272-expert layout reserves 17 contiguous communication ids per rank:
    # 16 main experts followed by one replica slot.  Every main id must be
    # remapped, not just the split tasks, otherwise original experts 16, 33, ...
    # collide with per-rank replica slots.
    main_per_rank = int(cfg["main_per_rank"])
    local_comm = int(cfg["local_comm_per_rank"])
    src_rank = torch.div(orig_ids, main_per_rank, rounding_mode="floor")
    local_expert = torch.remainder(orig_ids, main_per_rank)
    comm_ids = src_rank * local_comm + local_expert
    comm_ids = torch.where(orig_ids >= 0, comm_ids, orig_ids)
    replica_comm = int(action["owner_rank"]) * local_comm + main_per_rank
    if q:
        comm_ids.reshape(-1)[positions] = replica_comm
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    return StandardTopKOutput(weights, comm_ids, topk_output.router_logits), count, q, replica_comm


def _baseline_forward(layer, hidden_states, topk_output, orig_forward):
    _set_dispatch_expert_width(layer, int(_STATE["cfg"]["main_per_rank"]) * int(_STATE["cfg"]["ep"]))
    return orig_forward(layer, hidden_states, topk_output)


def _split_forward(layer, hidden_states, topk_output, action: dict):
    log_dir = Path(_STATE["cfg"].get("log_dir", "/exp-logs/m32"))
    from sglang.srt.layers.moe.token_dispatcher.deepep import (
        DeepEPNormalCombineInput,
        DeepEPNormalDispatchOutput,
    )

    _set_dispatch_expert_width(layer, int(_STATE["cfg"]["num_experts"]))
    split_topk, matched_count, local_q, replica_comm = _split_topk(topk_output, action)
    if local_q == 0:
        return None, {
            "local_q": 0,
            "matched_count": matched_count,
            "replica_comm": replica_comm,
            "counts": [],
            "main_tokens": 0,
            "replica_tokens": 0,
        }

    t0 = time.perf_counter()
    dout = layer.dispatcher.dispatch(hidden_states=hidden_states, topk_output=split_topk)
    torch.npu.synchronize()
    dispatch_s = time.perf_counter() - t0

    counts = [int(x) for x in dout.num_recv_tokens_per_expert]
    local_width = int(_STATE["cfg"]["local_comm_per_rank"])
    if len(counts) != local_width:
        raise RuntimeError(f"expected {local_width} local expert counts, got {len(counts)}: {counts}")
    main_count = sum(counts[:-1])
    replica_count = counts[-1]
    recv = dout.hidden_states
    scale = dout.hidden_states_scale
    # The two expert chains must not share the dispatch output storage:
    # ascending grouped-matmul paths may recycle/repack their input storage.
    # Materialize both row ranges before either chain starts.
    main_hs = recv[:main_count].clone()
    replica_hs = recv[main_count : main_count + replica_count].clone()
    main_scale = None if scale is None else scale[:main_count].clone()
    replica_scale = None if scale is None else scale[main_count : main_count + replica_count].clone()

    t1 = time.perf_counter()
    if _STATE["cfg"].get("debug_bypass_core", False):
        log_dir = Path(_STATE["cfg"].get("log_dir", "/exp-logs/m32"))
        out_hs = recv.to(torch.bfloat16)
        _append(log_dir / f"rank{_rank()}.jsonl", {
            "kind": "before_combine", "rank": _rank(), "layer": int(layer.layer_id),
            "counts": counts, "counts_len": len(counts), "main_count": main_count,
            "replica_count": replica_count, "recv_shape": list(recv.shape),
            "out_shape": list(out_hs.shape),
            "topk_ids_is_none": dout.topk_ids is None,
            "topk_weights_is_none": dout.topk_weights is None,
            "topk_ids_shape": None if dout.topk_ids is None else list(dout.topk_ids.shape),
            "topk_weights_shape": None if dout.topk_weights is None else list(dout.topk_weights.shape),
            "dispatcher_type": type(layer.dispatcher).__name__,
            "inner_types": [type(x).__name__ for x in getattr(layer.dispatcher, "_inners", [])],
            "debug_bypass_core": True,
        })
        combined = layer.dispatcher.combine(
            combine_input=DeepEPNormalCombineInput(out_hs, dout.topk_ids, dout.topk_weights)
        )
        torch.npu.synchronize()
        return combined.contiguous(), {
            "local_q": local_q, "matched_count": matched_count, "replica_comm": replica_comm,
            "counts": counts, "main_tokens": main_count, "replica_tokens": replica_count,
            "dispatch_s": dispatch_s, "main_core_s": 0.0, "replica_core_s": 0.0,
            "combine_s": time.perf_counter() - t1, "debug_bypass_core": True,
        }
    # Run the one-expert replica chain first.  The Ascend grouped-matmul
    # workspace changes shape when switching expert counts; starting with the
    # dynamic 1-expert call avoids clobbering the 16-expert main call.
    t1 = time.perf_counter()
    if replica_count:
        if _STATE["cfg"].get("debug_bypass_replica_core", False):
            replica_out = replica_hs.to(torch.bfloat16)
        else:
            slot = _STATE["slots"].get(int(action["slot_id"]))
            if slot is None or not slot["ready"] or _rank() != int(action["owner_rank"]):
                raise RuntimeError(
                    f"replica slot unavailable owner={action['owner_rank']} slot={action['slot_id']} rank={_rank()}"
                )
            replica_dout = DeepEPNormalDispatchOutput(
                replica_hs,
                replica_scale,
                dout.topk_ids[main_count : main_count + replica_count],
                dout.topk_weights[main_count : main_count + replica_count],
                [replica_count],
            )
            replica_ci = layer.quant_method.runner.run(
                replica_dout, _quant_info_from_state(slot["tensors"])
            )
            torch.npu.synchronize()
            replica_out = replica_ci.hidden_states.clone()
    else:
        replica_out = replica_hs
    replica_core_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    if main_count:
        if _STATE["cfg"].get("debug_bypass_main_core", False):
            main_out = main_hs.to(torch.bfloat16)
        else:
            main_dout = DeepEPNormalDispatchOutput(
                main_hs,
                main_scale,
                dout.topk_ids[:main_count],
                dout.topk_weights[:main_count],
                counts[:-1],
            )
            main_ci = layer.quant_method.runner.run(main_dout, _quant_info_from_layer(layer))
            torch.npu.synchronize()
            main_out = main_ci.hidden_states.clone()
    else:
        main_out = main_hs
    main_core_s = time.perf_counter() - t2

    dist.barrier()
    t3 = time.perf_counter()
    _append(log_dir / f"rank{_rank()}.jsonl", {
        "kind": "before_combine", "rank": _rank(), "layer": int(layer.layer_id),
        "counts": counts, "counts_len": len(counts), "main_count": main_count,
        "replica_count": replica_count, "recv_shape": list(recv.shape),
        "main_out_shape": list(main_out.shape), "replica_out_shape": list(replica_out.shape),
        "topk_ids_is_none": dout.topk_ids is None,
        "topk_weights_is_none": dout.topk_weights is None,
        "topk_ids_shape": None if dout.topk_ids is None else list(dout.topk_ids.shape),
        "topk_weights_shape": None if dout.topk_weights is None else list(dout.topk_weights.shape),
        "dispatcher_type": type(layer.dispatcher).__name__,
        "inner_types": [type(x).__name__ for x in getattr(layer.dispatcher, "_inners", [])],
    })
    if main_count and replica_count:
        out_hs = torch.cat([main_out, replica_out], dim=0)
    elif main_count:
        out_hs = main_out
    elif replica_count:
        out_hs = replica_out
    else:
        out_hs = recv
    combined = layer.dispatcher.combine(
        combine_input=DeepEPNormalCombineInput(out_hs, dout.topk_ids, dout.topk_weights)
    )
    if getattr(layer, "reduce_results", False) and (
        int(getattr(layer, "moe_tp_size", 1)) > 1 or int(getattr(layer, "moe_ep_size", 1)) > 1
    ):
        from sglang.srt.distributed import tensor_model_parallel_all_reduce

        combined = tensor_model_parallel_all_reduce(combined)
    combined = combined.contiguous()
    torch.npu.synchronize()
    combine_s = time.perf_counter() - t3
    return combined, {
        "local_q": local_q,
        "matched_count": matched_count,
        "replica_comm": replica_comm,
        "counts": counts,
        "main_tokens": main_count,
        "replica_tokens": replica_count,
        "dispatch_s": dispatch_s,
        "main_core_s": main_core_s,
        "replica_core_s": replica_core_s,
        "combine_s": combine_s,
    }


def _timed_baseline(layer, hidden_states, topk_output, orig_forward):
    # Time the same original path in-place while exposing dispatch/core/combine.
    _set_dispatch_expert_width(layer, int(_STATE["cfg"]["main_per_rank"]) * int(_STATE["cfg"]["ep"]))
    torch.npu.synchronize()
    total0 = time.perf_counter()
    t0 = time.perf_counter()
    dout = layer.dispatcher.dispatch(hidden_states=hidden_states, topk_output=topk_output)
    torch.npu.synchronize()
    dispatch_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    ci = layer.quant_method.runner.run(dout, _quant_info_from_layer(layer))
    torch.npu.synchronize()
    core_s = time.perf_counter() - t1
    t2 = time.perf_counter()
    out = layer.dispatcher.combine(combine_input=ci)
    if getattr(layer, "reduce_results", False) and (
        int(getattr(layer, "moe_tp_size", 1)) > 1 or int(getattr(layer, "moe_ep_size", 1)) > 1
    ):
        from sglang.srt.distributed import tensor_model_parallel_all_reduce
        out = tensor_model_parallel_all_reduce(out)
    out = out.contiguous()
    torch.npu.synchronize()
    combine_s = time.perf_counter() - t2
    return out, time.perf_counter() - total0, {
        "dispatch_s": dispatch_s, "core_s": core_s, "combine_s": combine_s,
    }


def _timed_split(layer, hidden_states, topk_output, action):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    out, detail = _split_forward(layer, hidden_states, topk_output, action)
    if out is None:
        return None, time.perf_counter() - t0, detail
    return out, time.perf_counter() - t0, detail


def _overlap_probe(layer, hidden_states, topk_output, action, orig_forward):
    group = _STATE["migration_group"]
    if group is None:
        return {"status": "OVERLAP_UNSAFE", "reason": "migration_group_unavailable"}
    rank = _rank()
    src = int(action["source_rank"])
    owner = int(action["owner_rank"])
    cfg = _STATE["cfg"]
    shadow = None
    ops = []
    if rank == owner:
        shadow = {name: torch.empty_like(t) for name, t in _slot_state(layer, int(action["slot_id"]), action).items()}
        for name in _FIELDS:
            ops.append(torch.distributed.P2POp(torch.distributed.irecv, shadow[name], src, group))
    elif rank == src:
        send = {name: _safe_copy(t) for name, t in _state_slices(layer, int(action["expert"]) % int(cfg["main_per_rank"])).items()}
        for name in _FIELDS:
            ops.append(torch.distributed.P2POp(torch.distributed.isend, send[name], owner, group))
    dist.barrier()
    stream = torch.npu.Stream()
    copy_start = time.perf_counter()
    reqs = []
    try:
        with torch.npu.stream(stream):
            if ops:
                reqs = torch.distributed.batch_isend_irecv(ops)
        # Old map/current request continues on the default stream.
        foreground_start = time.perf_counter()
        baseline_out = _baseline_forward(layer, hidden_states, topk_output, orig_forward)
        torch.npu.synchronize()
        foreground_end = time.perf_counter()
        if reqs:
            for req in reqs:
                req.wait()
        stream.synchronize()
        copy_end = time.perf_counter()
        dist.barrier()
        commit_start = time.perf_counter()
        if rank == owner:
            st = _STATE["slots"][int(action["slot_id"])]
            st["tensors"] = shadow
            st["generation"] += 1
            _STATE["map_version"] += 1
            st["map_version"] = _STATE["map_version"]
            st["ready"] = True
        dist.barrier()
        commit_end = time.perf_counter()
        torch.npu.synchronize()
        return {
            "status": "OVERLAP_SAFE",
            "scope": "real_install_p2p_vs_real_deepep_forward",
            "copy_wall_ms": (copy_end - copy_start) * 1000,
            "foreground_wall_ms": (foreground_end - foreground_start) * 1000,
            "exposed_copy_ms": max(0.0, copy_end - foreground_end) * 1000,
            "overlap_ratio": max(0.0, 1.0 - max(0.0, copy_end - foreground_end) / max(copy_end - copy_start, 1e-12)),
            "stale_map_duration_ms": (commit_start - copy_start) * 1000,
            "commit_pause_ms": (commit_end - commit_start) * 1000,
            "ready_wait_ms": (copy_end - foreground_end) * 1000,
            "communication_contention": "MEASURED_WITH_FOREGROUND_DEEPEP",
            "map_version": int(_STATE["map_version"]),
            "generation": int(_STATE["slots"][int(action["slot_id"])]["generation"]) if rank == owner else int(action["generation"]) + 1,
            "baseline_output_sha": _tensor_sha(baseline_out),
        }
    except Exception as exc:
        return {"status": "OVERLAP_UNSAFE", "reason": repr(exc), "copy_wall_ms": (time.perf_counter() - copy_start) * 1000}


def _patched_forward(self, hidden_states, topk_output, orig_forward):
    cfg = _STATE["cfg"]
    if not cfg or not cfg.get("enabled", True):
        return orig_forward(self, hidden_states, topk_output)
    marker = _marker(Path(cfg.get("marker", "/exp-logs/active_request.json")))
    phase = str(marker.get("phase", "unmarked"))
    request_id = str(marker.get("request_id", "unmarked"))
    if _STATE["request_id"] != request_id:
        _STATE["request_id"] = request_id
        _STATE["phase"] = phase
        _STATE["seq"] = 0
    _STATE["seq"] += 1
    log_dir = Path(cfg.get("log_dir", "/exp-logs/m32"))

    if phase in {"setup_install", "measure_split", "overlap_probe"} and not _STATE["installed"]:
        _install_slots_once(self)

    action = None
    if phase in {"measure_split", "overlap_probe"}:
        actions = _STATE["actions_by_model_layer"].get(int(self.layer_id), [])
        action = actions[0] if actions else None

    if action is None:
        torch.npu.synchronize()
        t0 = time.perf_counter()
        out = _baseline_forward(self, hidden_states, topk_output, orig_forward)
        torch.npu.synchronize()
        _append(log_dir / f"rank{_rank()}.jsonl", {
            "kind": "path",
            "mode": "original_q0",
            "rank": _rank(),
            "request_id": request_id,
            "phase": phase,
            "layer": int(self.layer_id),
            "rows": int(hidden_states.shape[0]),
            "total_s": time.perf_counter() - t0,
            "output_sha": _tensor_sha(out),
            "timestamp": time.time(),
        })
        return out

    overlap = None
    if phase == "overlap_probe":
        overlap = _overlap_probe(self, hidden_states, topk_output, action, orig_forward)

    baseline_out, baseline_s, baseline_detail = _timed_baseline(self, hidden_states, topk_output, orig_forward)
    split_out, split_s, detail = _timed_split(self, hidden_states, topk_output, action)
    if split_out is None:
        # q=0 must be exactly the original path.
        _append(log_dir / f"rank{_rank()}.jsonl", {
            "kind": "path",
            "mode": "q0_fallback",
            "rank": _rank(),
            "request_id": request_id,
            "phase": phase,
            "layer": int(self.layer_id),
            "action": action,
            "matched_count": detail["matched_count"],
            "baseline_s": baseline_s,
            "output_sha": _tensor_sha(baseline_out),
            "timestamp": time.time(),
        })
        return baseline_out
    d = (split_out.float() - baseline_out.float()).abs()
    denom = baseline_out.float().square().mean().sqrt().clamp_min(1e-12)
    row = {
        "kind": "split_ab",
        "mode": "single_dispatch_single_combine",
        "rank": _rank(),
        "request_id": request_id,
        "phase": phase,
        "seq": int(_STATE["seq"]),
        "layer": int(self.layer_id),
        "plan_layer": int(action["layer"]),
        "expert": int(action["expert"]),
        "source_rank": int(action["source_rank"]),
        "owner_rank": int(action["owner_rank"]),
        "slot_id": int(action["slot_id"]),
        "generation": int(action["generation"]),
        "split_num": int(action["split_num"]),
        "split_den": int(action["split_den"]),
        "rows": int(hidden_states.shape[0]),
        "matched_count": int(detail["matched_count"]),
        "local_q": int(detail["local_q"]),
        "replica_comm": int(detail["replica_comm"]),
        "counts": detail["counts"],
        "main_tokens": int(detail["main_tokens"]),
        "replica_tokens": int(detail["replica_tokens"]),
        "baseline_s": baseline_s,
        "baseline_dispatch_s": baseline_detail["dispatch_s"],
        "baseline_core_s": baseline_detail["core_s"],
        "baseline_combine_s": baseline_detail["combine_s"],
        "split_s": split_s,
        "dispatch_s": detail["dispatch_s"],
        "main_core_s": detail["main_core_s"],
        "replica_core_s": detail["replica_core_s"],
        "split_core_s": detail["main_core_s"] + detail["replica_core_s"],
        "combine_s": detail["combine_s"],
        "dispatch_delta_s": detail["dispatch_s"] - baseline_detail["dispatch_s"],
        "core_delta_s": detail["main_core_s"] + detail["replica_core_s"] - baseline_detail["core_s"],
        "combine_delta_s": detail["combine_s"] - baseline_detail["combine_s"],
        "split_total_delta_s": split_s - baseline_s,
        "max_abs": float(d.max().item()) if d.numel() else 0.0,
        "nrmse": float((d.square().mean().sqrt() / denom).item()) if d.numel() else 0.0,
        "finite": bool(torch.isfinite(split_out).all().item()),
        "baseline_output_sha": _tensor_sha(baseline_out),
        "split_output_sha": _tensor_sha(split_out),
        "hbm_max_allocated": int(torch.npu.max_memory_allocated()),
        "overlap_probe": overlap,
        "fallback": False,
        "timestamp": time.time(),
    }
    _append(log_dir / f"rank{_rank()}.jsonl", row)
    return split_out


def make_hook(config):
    cfg_path = Path(config.get("config_json", "/runexp/control/three_candidates.json"))
    cfg = json.loads(cfg_path.read_text())
    from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE

    if not _STATE["patched"]:
        _STATE["patched"] = True
        orig_forward = DeepEPMoE.forward

        def forward(self, hidden_states, topk_output):
            if _STATE["cfg"] is None:
                _init_runtime(cfg)
            return _patched_forward(self, hidden_states, topk_output, orig_forward)

        DeepEPMoE.forward = forward

    def noop_hook(module, args, output):
        return None

    return noop_hook
