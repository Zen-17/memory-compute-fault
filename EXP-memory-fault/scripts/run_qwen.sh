#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/opt/data/data/CXY/anaconda3/envs/abft-fault/bin/python}"
CFG="${1:-$ROOT/config.yaml}"
GPU="${2:-0}"
cd "$ROOT"
"$PY" tests/run_all.py
"$PY" -m src.experiment run --config "$CFG" --gpu "$GPU"
