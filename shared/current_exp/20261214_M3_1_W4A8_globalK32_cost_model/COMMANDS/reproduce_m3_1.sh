#!/usr/bin/env bash
set -euo pipefail
CAMP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CAMP"
echo "[1/5] verify frozen M3 references"
python3 - <<'PY'
import hashlib,json
from pathlib import Path
camp=Path.cwd()
frozen=json.loads((camp/'CHECKS/FROZEN_M3_REFERENCE.json').read_text())
for item in frozen['files']:
 matches=[]
 for p in (camp/'INPUTS').rglob('*'):
  if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']:
   matches.append(p)
 if not matches: raise SystemExit(f"missing frozen sha256 {item['sha256']} ({item['path']})")
 print(matches[0].name,item['sha256'])
PY
echo "[2/5] rebuild W4A8 cost model"
python3 COMMANDS/build_cost_model.py
echo "[3/5] run gated planner"
python3 COMMANDS/gated_planner.py
echo "[4/5] tests"
python3 -m unittest discover -s tests -v
echo "[5/5] checksums"
sha256sum \
  RESULTS/cost_microbench_raw.json \
  RESULTS/cost_model_w4a8.json \
  RESULTS/gated_plan_32k.json \
  RESULTS/gated_plan_32k_replay.json \
  RESULTS/install_events.json \
  RESULTS/reuse_events.json \
  RESULTS/overlap_probe.json \
  RESULTS/threshold_decisions.json \
  CHECKS/task_ledger_validation.json \
  CHECKS/slot_budget_validation.json \
  CHECKS/plan_hash_validation.json > CHECKS/m3_1_sha256.txt
cat CHECKS/m3_1_sha256.txt
