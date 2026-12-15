#!/usr/bin/env bash
# Launch one eval worker per GPU listed in config.yaml runtime.gpus.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/opt/data/data/CXY/anaconda3/envs/abft-fault/bin/python}"
CFG="${CFG:-$ROOT/config.yaml}"
cd "$ROOT"

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$ROOT/artifacts/full/logs"
"$PY" tests/run_all.py
"$PY" -m joint.experiment make-manifest --config "$CFG"

mapfile -t PHYS < <("$PY" -c "import yaml,sys; cfg=yaml.safe_load(open(sys.argv[1])); print('\n'.join(str(x) for x in cfg['runtime']['gpus']))" "$CFG")
N="${#PHYS[@]}"

for i in "${!PHYS[@]}"; do
  gpu="${PHYS[$i]}"
  log="$ROOT/artifacts/full/logs/eval-launch-gpu${i}.log"
  echo "starting shard $i on physical GPU $gpu"
  nohup env CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m joint.experiment eval \
    --config "$CFG" --gpu "$i" --device 0 --n-gpus "$N" \
    >"$log" 2>&1 &
  echo $! > "$ROOT/artifacts/full/logs/eval-gpu${i}.pid"
  echo "  pid=$(cat "$ROOT/artifacts/full/logs/eval-gpu${i}.pid") log=$log"
done

echo "workers launched: $N"
echo "when finished: $PY -m joint.experiment aggregate && $PY -m joint.experiment plot"
