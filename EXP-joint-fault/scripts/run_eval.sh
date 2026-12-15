#!/usr/bin/env bash
# Unprotected joint storage + compute BER evaluation.
#
#   bash scripts/run_eval.sh                       # config.yaml, GPU 0
#   SMOKE=1 bash scripts/run_eval.sh configs/smoke.yaml 0
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/opt/data/data/CXY/anaconda3/envs/abft-fault/bin/python}"
CFG="${1:-$ROOT/config.yaml}"
GPU="${2:-0}"
SMOKE="${SMOKE:-}"
cd "$ROOT"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

"$PY" tests/run_all.py
if [[ -n "$SMOKE" ]]; then
  "$PY" -m joint.experiment make-manifest --config "$CFG" --smoke
  "$PY" -m joint.experiment eval --config "$CFG" --gpu "$GPU" --smoke --n-gpus 1
else
  "$PY" -m joint.experiment make-manifest --config "$CFG"
  "$PY" -m joint.experiment eval --config "$CFG" --gpu "$GPU"
fi
"$PY" -m joint.experiment aggregate --config "$CFG"
"$PY" -m joint.experiment plot --config "$CFG"
