#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/opt/data/data/CXY/anaconda3/envs/abft-fault/bin/python}"
CFG="${CFG:-$ROOT/config.yaml}"
cd "$ROOT"

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$ROOT/logs" "$ROOT/artifacts/full/logs"
"$PY" -m src.experiment make-manifest --config "$CFG"

# Physical GPUs 0,1,3; shard ids 0,1,2
mapfile -t PHYS < <("$PY" -c "import yaml,sys; cfg=yaml.safe_load(open(sys.argv[1])); print('\n'.join(str(x) for x in cfg['runtime']['gpus']))" "$CFG")
N="${#PHYS[@]}"

for i in "${!PHYS[@]}"; do
  gpu="${PHYS[$i]}"
  log="$ROOT/artifacts/full/logs/eval-launch-gpu${i}.log"
  echo "starting shard $i on physical GPU $gpu"
  nohup env CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m src.experiment eval \
    --config "$CFG" --gpu "$i" --device 0 --n-gpus "$N" \
    >"$log" 2>&1 &
  echo $! > "$ROOT/artifacts/full/logs/eval-gpu${i}.pid"
  echo "  pid=$(cat "$ROOT/artifacts/full/logs/eval-gpu${i}.pid") log=$log"
done

echo "workers launched: $N"
