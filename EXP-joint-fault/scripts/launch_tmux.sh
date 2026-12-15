#!/usr/bin/env bash
set -euo pipefail
cd /opt/data/data/CXY/PIM-ABFT-paper/src/exp-fault-injection/memory-compute-fault/EXP-joint-fault
export PYTHONUNBUFFERED=1
mkdir -p artifacts/full/logs
WAIT=1 bash scripts/run_full.sh 2>&1 | tee artifacts/full/logs/run_full.log
echo "TMUX_EXIT=${PIPESTATUS[0]}" | tee -a artifacts/full/logs/run_full.log
