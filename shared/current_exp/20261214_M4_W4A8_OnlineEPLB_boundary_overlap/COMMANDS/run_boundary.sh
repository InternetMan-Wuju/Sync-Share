#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="boundary_$(date +%H%M%S)"
LOG="$ROOT/LOGS/$RUN"; OUT="$ROOT/RESULTS/boundary"; mkdir -p "$OUT"
"$ROOT/LAUNCH_CONFIGS/serve_m4.sh" "$RUN"
cleanup(){ "$ROOT/LAUNCH_CONFIGS/serve_m4.sh" stop || true; }
trap cleanup EXIT
for i in $(seq 1 90); do
 code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:18023/health || true)
 [[ "$code" == 200 ]] && break
 sudo -n docker ps --format '{{.Names}}' | grep -qx cyt-m4-online-eplb || { echo service-died; exit 1; }
 sleep 4
done
[[ "$code" == 200 ]] || { echo health-timeout; exit 1; }
MARK="$LOG/active_request.json"
python3 "$ROOT/COMMANDS/request_with_marker.py" --url http://127.0.0.1:18023 --input "$ROOT/INPUTS/debug_512.json" --out "$OUT/setup.json" --phase setup_install --request-id setup --marker "$MARK" --max-new-tokens 2
for size in 8192 16384 32768; do
 python3 "$ROOT/COMMANDS/request_with_marker.py" --url http://127.0.0.1:18023 --input "$ROOT/INPUTS/agentx_${size}.json" --out "$OUT/q0_${size}.json" --phase q0_original --request-id "q0_${size}" --marker "$MARK" --max-new-tokens 2
 python3 "$ROOT/COMMANDS/request_with_marker.py" --url http://127.0.0.1:18023 --input "$ROOT/INPUTS/agentx_${size}.json" --out "$OUT/boundary_${size}.json" --phase scenario_C_qpositive --request-id "boundary_${size}" --marker "$MARK" --max-new-tokens 2
done
for i in $(seq -w 1 30); do
 python3 "$ROOT/COMMANDS/request_with_marker.py" --url http://127.0.0.1:18023 --input "$ROOT/INPUTS/debug_512.json" --out "$OUT/sample_${i}.json" --phase scenario_C_qpositive --request-id "boundary_sample_${i}" --marker "$MARK" --max-new-tokens 2 >/dev/null
done
python3 "$ROOT/COMMANDS/request_with_marker.py" --url http://127.0.0.1:18023 --input "$ROOT/INPUTS/debug_512.json" --out "$OUT/reuse_microbench.json" --phase reuse_microbench --request-id reuse_microbench --marker "$MARK" --max-new-tokens 2
python3 "$ROOT/COMMANDS/request_with_marker.py" --url http://127.0.0.1:18023 --input "$ROOT/INPUTS/debug_512.json" --out "$OUT/reinstall_microbench.json" --phase reinstall_microbench --request-id reinstall_microbench --marker "$MARK" --max-new-tokens 2
echo BOUNDARY_DONE
