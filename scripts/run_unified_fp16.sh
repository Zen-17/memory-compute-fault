#!/usr/bin/env bash
# Unified FP16 experiment driver (server-side only; do not run on a laptop).
#
#   PY=/path/to/conda/bin/python GPUS=0,1,2,3 RUN_TAG=20261217_result \
#       bash scripts/run_unified_fp16.sh
#
# Environment overrides:
#   PY           python interpreter with torch/transformers/datasets installed
#   GPUS         comma-separated physical GPU ids (default 0,1,2,3)
#   RUN_TAG      output tag under artifacts/<RUN_TAG> (default 20261217_result)
#   MODEL_DIR    local Qwen3-8B path (config ${MODEL_DIR:-...})
#   PIM_HF_HOME  HF datasets cache (config ${PIM_HF_HOME:-...})
#
# Stages: tests -> canonical manifest -> memory eval -> compute eval -> joint eval
#         -> aggregates/plots -> cross-experiment verification.
# A rerun with the same RUN_TAG resumes completed cells only when the frozen
# config + manifest hash match; otherwise the run_manifest guard aborts.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python}"
RUN_TAG="${RUN_TAG:-20261217_result}"
GPUS_STR="${GPUS:-0,1,2,3}"
IFS=',' read -r -a PHYS <<< "$GPUS_STR"
N="${#PHYS[@]}"
export RUN_TAG
RUN_ROOT="$ROOT/artifacts/$RUN_TAG"

echo "[run] repo=$ROOT tag=$RUN_TAG gpus=$GPUS_STR workers=$N python=$PY"
if [ -f "$RUN_ROOT/DONE" ]; then
  echo "[run] $RUN_ROOT/DONE exists: this run tag is already complete. Use a new RUN_TAG for a rerun." >&2
  exit 1
fi
mkdir -p "$RUN_ROOT"
"$PY" -m pip freeze > "$RUN_ROOT/environment.lock.txt" 2>/dev/null || true

# 0) lightweight tests (CPU; joint tests need torch)
( cd "$ROOT/EXP-memory-fault" && "$PY" tests/run_all.py )
( cd "$ROOT/EXP-joint-fault" && "$PY" tests/run_all.py )

# 0b) real-model FP16 hook parity (BER_C=0 must be bitwise identical to HF eager)
if [ "${SKIP_PARITY:-0}" != "1" ]; then
  "$PY" "$ROOT/scripts/check_fp16_parity.py" --config "$ROOT/EXP-joint-fault/configs/run_fp16.yaml"
fi

# 1) canonical 100-per-benchmark manifest shared by all three experiments
( cd "$ROOT/EXP-memory-fault" && "$PY" -m src.canonical --config configs/manifest_fp16.yaml )

launch_stage() {
  local name="$1" workdir="$2" outname="$3"
  shift 3
  local logdir="$RUN_ROOT/$outname/logs"
  mkdir -p "$logdir"
  local -a pids=()
  local i gpu log pid
  echo "[stage:$name] launching $N workers -> $logdir"
  for ((i = 0; i < N; i++)); do
    gpu="${PHYS[$i]}"
    log="$logdir/eval-launch-gpu${i}.log"
    (
      cd "$workdir"
      CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$workdir" PYTHONUNBUFFERED=1 \
        "$PY" "$@" --gpu "$i" --device 0 --n-gpus "$N" >"$log" 2>&1
    ) &
    pid=$!
    pids+=("$pid")
    echo "$pid" > "$logdir/eval-gpu${i}.pid"
    echo "[stage:$name] gpu=$gpu shard=$i pid=$pid log=$log"
  done
  local fail=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then fail=1; fi
  done
  if [ "$fail" -ne 0 ]; then
    echo "[stage:$name] FAILED; see $logdir" >&2
    exit 1
  fi
  echo "[stage:$name] all workers finished"
}

# 2) storage-only (unprotected) — waves: 0, 1e-7, 1e-6, 1e-5; seeds 1..5
launch_stage memory "$ROOT/EXP-memory-fault" "EXP-memory-fault" \
  -m src.experiment eval --config configs/run_fp16.yaml

# 3) compute-only qK+pV — BER_C: 0, 1e-7, 1e-6, 1e-5; seeds 1..5
launch_stage compute "$ROOT/EXP-joint-fault" "EXP-compute-fault" \
  -m joint.experiment eval --config "$ROOT/EXP-compute-fault/configs/run_fp16_both.yaml"

# 4) joint storage x compute — 3x3 grid (Clean, 1e-7, 1e-6); seeds 1..5
launch_stage joint "$ROOT/EXP-joint-fault" "EXP-joint-fault" \
  -m joint.experiment eval --config configs/run_fp16.yaml

# 5) aggregate + the three paper figures
( cd "$ROOT/EXP-memory-fault" && \
  "$PY" -m src.experiment aggregate --config configs/run_fp16.yaml && \
  "$PY" -m src.experiment plot --config configs/run_fp16.yaml )

( cd "$ROOT/EXP-joint-fault" && \
  "$PY" "$ROOT/EXP-compute-fault/plot_fp16.py" --config "$ROOT/EXP-compute-fault/configs/run_fp16_both.yaml" )

( cd "$ROOT/EXP-joint-fault" && \
  "$PY" -m joint.experiment aggregate --config configs/run_fp16.yaml && \
  "$PY" -m joint.experiment plot --config configs/run_fp16.yaml )

# 6) completeness + cross-experiment parity checks; writes artifacts/<tag>/run_manifest.json
"$PY" "$ROOT/scripts/verify_unified_fp16.py" --tag "$RUN_TAG"
touch "$RUN_ROOT/DONE"

echo "[run] done. figures:"
echo "  $RUN_ROOT/EXP-memory-fault/figures/unprotected_accuracy_drop.png"
echo "  $RUN_ROOT/EXP-compute-fault/figures/fig_bench_both.png"
echo "  $RUN_ROOT/EXP-joint-fault/figures/joint_accuracy_heatmap.png"
