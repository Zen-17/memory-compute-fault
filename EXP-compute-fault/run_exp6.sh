#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# EXP6: Decode qK+pV simultaneous compute BER, decade grid.
#
#   CUDA_VISIBLE_DEVICES=1 GPU_MEM=0.90 tmux new-session -d -s exp6 \
#     'bash experiments/EXP6/run_exp6.sh'
set -uo pipefail

REPO_ROOT="/opt/data/data/kv-cache-fault-injection"
CONDA_SH="/opt/data/data/anaconda3/etc/profile.d/conda.sh"
ENV_NAME="vllm0.8.5"
MODEL="${MODEL:-/opt/data/data/models/Qwen3-8B}"
STAGE="${STAGE:-/tmp/exp5_fast}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/experiments/EXP6/results_bench}"
LOG_DIR="${OUT_DIR}/logs"
GPU="${CUDA_VISIBLE_DEVICES:-1}"
SCHEME="${SCHEME:-cot}"
N_PER="${N_PER:-50}"

mkdir -p "${LOG_DIR}"
cd "${REPO_ROOT}"

if [ ! -f "${MODEL}/config.json" ]; then
  echo "ERROR: model not found at ${MODEL}" >&2
  exit 1
fi

LD_EXTRA=""
if [ -d "${STAGE}/torch_lib" ]; then
  LD_EXTRA="${STAGE}/torch_lib"
fi
if [ -d "${STAGE}/nvidia" ]; then
  while IFS= read -r d; do
    LD_EXTRA="${LD_EXTRA:+${LD_EXTRA}:}${d}"
  done < <(find "${STAGE}/nvidia" -type d -name lib 2>/dev/null)
fi

{
  echo "=== EXP6 both-path compute GPU ${GPU} n=${N_PER} $(date -Is) ==="
  echo "=== BERS=1e-8 1e-7 1e-6 1e-5 scheme=${SCHEME} out=${OUT_DIR} ==="

  # shellcheck disable=SC1090
  source "${CONDA_SH}"
  conda activate "${ENV_NAME}"
  export PYTHONUNBUFFERED=1
  export VLLM_ENABLE_V1_MULTIPROCESSING=0
  export CUDA_VISIBLE_DEVICES="${GPU}"
  export HF_HOME=/opt/data/data/hf-home
  export HF_HUB_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export TRITON_CACHE_DIR="${STAGE}/triton_cache"
  mkdir -p "${TRITON_CACHE_DIR}"
  if [ -n "${LD_EXTRA}" ]; then
    export LD_LIBRARY_PATH="${LD_EXTRA}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  fi

  python experiments/EXP6/run_exp6.py --stage0
  python experiments/EXP6/run_exp6.py \
    --resume \
    --skip-plot \
    --scheme "${SCHEME}" \
    --n-per-bench "${N_PER}" \
    --model "${MODEL}" \
    --out-dir "${OUT_DIR}" \
    --gpu-memory-utilization "${GPU_MEM:-0.90}"
  rc=$?
  echo "=== finished $(date -Is) rc=${rc} ==="
  if [ "${rc}" -eq 0 ]; then
    python experiments/EXP6/run_exp6.py --aggregate-only --skip-plot \
      --out-dir "${OUT_DIR}"
    python experiments/EXP6/plot_exp6.py \
      --summary "${OUT_DIR}/summary_bench.csv" \
      --out-dir "${OUT_DIR}/figures"
    touch "${OUT_DIR}/DONE"
  fi
  exit "${rc}"
} 2>&1 | tee -a "${LOG_DIR}/both_gpu${GPU}.log"
