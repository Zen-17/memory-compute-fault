#!/usr/bin/env bash
# FP16 decode compute BER: qK-only, pV-only, and qK+pV.
#
#   bash scripts/run_fp16.sh            # launch 4 GPU workers
#   bash scripts/run_fp16.sh aggregate  # summary + 3-panel figure
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JOINT="$ROOT/../EXP-joint-fault"
PY="${PY:-/opt/data/data/CXY/anaconda3/envs/abft-fault/bin/python}"
CFG="${CFG:-$ROOT/config_fp16.yaml}"
MODE="${1:-launch}"
cd "$JOINT"

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${JOINT}${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$ROOT/artifacts/fp16/logs"

if [[ "$MODE" == "stage0" ]]; then
  "$PY" tests/run_all.py
  exit 0
fi

if [[ "$MODE" == "aggregate" ]]; then
  "$PY" "$ROOT/plot_fp16.py" --config "$CFG"
  exit 0
fi

"$PY" tests/run_all.py
"$PY" -m joint.experiment make-manifest --config "$CFG"

mapfile -t PHYS < <("$PY" -c "import yaml,sys; cfg=yaml.safe_load(open(sys.argv[1])); print('\n'.join(str(x) for x in cfg['runtime']['gpus']))" "$CFG")
N="${#PHYS[@]}"

for i in "${!PHYS[@]}"; do
  gpu="${PHYS[$i]}"
  log="$ROOT/artifacts/fp16/logs/eval-launch-gpu${i}.log"
  echo "starting shard $i on physical GPU $gpu"
  nohup env CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$JOINT${PYTHONPATH:+:$PYTHONPATH}" \
    "$PY" -m joint.experiment eval \
    --config "$CFG" --gpu "$i" --device 0 --n-gpus "$N" \
    >"$log" 2>&1 &
  echo $! > "$ROOT/artifacts/fp16/logs/eval-gpu${i}.pid"
  echo "  pid=$(cat "$ROOT/artifacts/fp16/logs/eval-gpu${i}.pid") log=$log"
done

echo "workers launched: $N"
echo "when finished: bash $ROOT/scripts/run_fp16.sh aggregate"
