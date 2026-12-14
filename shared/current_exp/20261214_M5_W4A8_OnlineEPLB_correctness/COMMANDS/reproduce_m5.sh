#!/usr/bin/env bash
set -euo pipefail
CAMP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$CAMP"
python3 -m unittest discover -s tests -v
sha256sum REPORT/M5_ONLINEEPLB_REPORT.md REPORT/M5_8K_CORRECTNESS_ROOT_CAUSE.md RESULTS/M5_BOUNDARY_PREFETCH_COST_MODEL.json RESULTS/M5_PERFORMANCE_AB.json RESULTS/M5_MEMORY_REPORT.json RESULTS/STAGE_STATUS.json SUMMARY.json CHECKS/m5_8k_repro.json > CHECKS/m5_sha256.txt
cat CHECKS/m5_sha256.txt
