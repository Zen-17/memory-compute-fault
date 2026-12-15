#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/opt/data/data/CXY/anaconda3/envs/abft-fault/bin/python}"
CFG="${1:-$ROOT/config.yaml}"
GPU="${2:-0}"
SMOKE="${SMOKE:-}"
cd "$ROOT"
"$PY" tests/run_all.py
if [[ -n "$SMOKE" ]]; then
  "$PY" -m src.experiment make-manifest --config "$CFG" --smoke
  "$PY" -m src.experiment eval --config "$CFG" --gpu "$GPU" --smoke
else
  "$PY" -m src.experiment make-manifest --config "$CFG"
  "$PY" -m src.experiment eval --config "$CFG" --gpu "$GPU"
fi
"$PY" -m src.experiment aggregate --config "$CFG"
