#!/usr/bin/env bash
set -euo pipefail
CAMP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$CAMP"
python3 COMMANDS/build_m4_analysis.py
python3 - <<'PY'
import json
from pathlib import Path
c=Path.cwd();split=json.loads((c/'INPUTS/split_cost_model_w4a8.json').read_text());m4=json.loads((c/'RESULTS/m4_cost_model.json').read_text());warm=m4['warm'];cons=m4['conservative'];reuse=m4['reuse_horizons']['reuse_microbench'];r32=reuse['32']
m={'status':'NOOP_AFTER_RECALIBRATION','C_install_p50':warm['boundary_total_p50_ms'],'C_install_p95':cons['install_p95_ms'],'C_reuse_p50':r32['p50']*1000,'C_reuse_p95':max(v['p95'] for v in reuse.values())*1000,'C_sync_p95':cons['sync_p95_ms'],'C_commit_p95':cons['commit_p95_ms'],'C_overlap_status':'OVERLAP_UNSAFE','safety_margin':1.0,'steady_state':split['steady_state'],'per_action_cost_rates':split['per_action_cost_rates'],'m4_boundary':m4}
(c/'RESULTS/split_cost_model_m4_gate.json').write_text(json.dumps(m,indent=2,sort_keys=True)+'\n')
PY
python3 COMMANDS/gated_planner_v3.py
python3 -m unittest discover -s tests -v
sha256sum REPORT/M4_ONLINEEPLB_REPORT.md REPORT/OVERLAP_DEBUG_REPORT.md REPORT/BOUNDARY_COMMIT_REPORT.md RESULTS/m4_cost_model.json RESULTS/overlap_scenario_matrix.json RESULTS/boundary_commit_raw.json RESULTS/gated_plan_32k_v3.json RESULTS/gated_plan_32k_replay_v3.json CHECKS/boundary_correctness.json CHECKS/reuse_sample_count.json CHECKS/scenario_validation.json > CHECKS/m4_sha256.txt
cat CHECKS/m4_sha256.txt
