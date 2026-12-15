#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3}"
cd "$ROOT"
"$PY" tests/run_all.py
"$PY" -m src.experiment synthetic --config configs/debug.yaml
