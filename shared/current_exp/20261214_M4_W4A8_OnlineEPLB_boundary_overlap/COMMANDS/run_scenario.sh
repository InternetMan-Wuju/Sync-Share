#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENARIO="${1:?A|B|C|D|E|F|G|H}"
MODE="${2:-both}"
OUT="$ROOT/RESULTS/scenarios"; mkdir -p "$OUT"
INPUT="$ROOT/INPUTS/debug_512.json"
[[ -f "$INPUT" ]] || python3 - "$ROOT/INPUTS/agentx_8192.json" "$INPUT" <<'PY'
import hashlib,json,sys
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text());ids=d['input_ids'][:512]
Path(sys.argv[2]).write_text(json.dumps({'input_ids':ids,'input_sha256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),'prefix_tokens':512},separators=(',',':'))+'\n')
PY
wait_health(){
  local run="$1"
  for i in $(seq 1 90); do
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:18023/health || true)
    [[ "$code" == 200 ]] && return 0
    if ! sudo -n docker ps --format '{{.Names}}' | grep -qx cyt-m4-online-eplb; then return 1; fi
    sleep 4
  done
  return 1
}
run_case(){
  local q="$1"
  local run="${SCENARIO}_${q}_$(date +%H%M%S)"
  echo "=== scenario=$SCENARIO q=$q run=$run ==="
  "$ROOT/LAUNCH_CONFIGS/serve_m4.sh" "$run"
  if ! wait_health "$run"; then
    echo HEALTH_FAIL > "$OUT/${SCENARIO}_${q}.status"
    "$ROOT/LAUNCH_CONFIGS/serve_m4.sh" stop || true
    return 2
  fi
  local marker="$ROOT/LOGS/$run/active_request.json"
  curl -s -o /dev/null -w 'health=%{http_code}\n' http://127.0.0.1:18023/health || true
  set +e
  timeout 120 python3 "$ROOT/COMMANDS/request_with_marker.py" --url http://127.0.0.1:18023 --input "$INPUT" --out "$OUT/${SCENARIO}_${q}_setup.json" --phase setup_install --request-id "${run}_setup" --marker "$marker" --max-new-tokens 2
  local setup_rc=$?
  timeout 180 python3 "$ROOT/COMMANDS/request_with_marker.py" --url http://127.0.0.1:18023 --input "$INPUT" --out "$OUT/${SCENARIO}_${q}.json" --phase "scenario_${SCENARIO}_${q}" --request-id "$run" --marker "$marker" --max-new-tokens 2
  local rc=$?
  set -e
  python3 - "$OUT/${SCENARIO}_${q}.json" "$OUT/${SCENARIO}_${q}.status" "$setup_rc" "$rc" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]); status=Path(sys.argv[2]); setup_rc=int(sys.argv[3]);rc=int(sys.argv[4]);ids=[]
try: ids=json.loads(out.read_text()).get('output_ids') or []
except Exception: pass
status.write_text(json.dumps({'setup_rc':setup_rc,'scenario_rc':rc,'valid':rc==0 and len(ids)>0,'output_count':len(ids)},indent=2)+'\n')
PY
  echo "SCENARIO_STATUS $SCENARIO $q setup=$setup_rc scenario=$rc"
  "$ROOT/LAUNCH_CONFIGS/serve_m4.sh" stop || true
  sleep 5
  local npu_clean=$(npu-smi info 2>&1 | grep -c 'No running processes found' || true)
  echo "NPU_CLEAN_LINES=$npu_clean" >> "$OUT/${SCENARIO}_${q}.status"
  return "$rc"
}
if [[ "$MODE" == q0 || "$MODE" == both ]]; then run_case q0 || true; fi
if [[ "$MODE" == qpositive || "$MODE" == both ]]; then run_case qpositive || true; fi
