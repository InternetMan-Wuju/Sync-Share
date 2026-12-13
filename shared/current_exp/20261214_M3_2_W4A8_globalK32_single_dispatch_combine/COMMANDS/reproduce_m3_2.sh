#!/usr/bin/env bash
set -euo pipefail
CAMP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CAMP"
echo "[1/5] verify frozen M3 evidence"
python3 - <<'PY'
import hashlib,json
from pathlib import Path
c=Path.cwd(); f=json.loads((c/'CHECKS/FROZEN_M3_REFERENCE.json').read_text())
for x in f['files']:
 hits=[p for p in (c/'INPUTS').rglob('*') if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256']]
 if not hits: raise SystemExit(f"missing frozen sha {x['sha256']}")
 print(hits[0],x['sha256'])
PY
echo "[2/5] rebuild split cost model"
python3 COMMANDS/build_m3_2_cost_model.py
echo "[3/5] rerun gated planner v2"
python3 COMMANDS/gated_planner_v2.py
echo "[4/5] tests"
python3 -m unittest discover -s tests -v
echo "[5/5] checksums"
sha256sum \
 RESULTS/single_dispatch_combine_raw.json RESULTS/split_cost_model_w4a8.json \
 RESULTS/overlap_probe_deepep.json RESULTS/threshold_decisions_v2.json \
 RESULTS/gated_plan_32k_v2.json RESULTS/gated_plan_32k_replay_v2.json \
 RESULTS/install_events_v2.json RESULTS/reuse_events_v2.json \
 CHECKS/task_ledger_validation_v2.json CHECKS/output_correctness_v2.json \
 CHECKS/plan_hash_validation_v2.json CHECKS/slot_budget_validation_v2.json > CHECKS/m3_2_sha256.txt
cat CHECKS/m3_2_sha256.txt
