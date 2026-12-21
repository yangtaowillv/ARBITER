#!/usr/bin/env bash
# Score a prediction CSV with GREEN, splitting the rows over NUM_GPUS GPUs.
#   bash scripts/eval_green.sh predictions/longitudinal_mimic.csv
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
INPUT_CSV="${1:?usage: bash scripts/eval_green.sh PREDICTIONS.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-$(dirname -- "${INPUT_CSV}")/green}"
NUM_GPUS="${NUM_GPUS:-2}"
BATCH_SIZE="${BATCH_SIZE:-6}"
GREEN_MODEL="${GREEN_MODEL:-StanfordAIMI/GREEN-RadLlama2-7b}"
export TOKENIZERS_PARALLELISM=false

ROWS="$(python -c 'import sys, pandas as pd; print(len(pd.read_csv(sys.argv[1])))' "${INPUT_CSV}")"
STEM="$(basename -- "${INPUT_CSV}" .csv)"
SHARDS=(); PIDS=()
for ((g = 0; g < NUM_GPUS; g++)); do
  start=$((ROWS * g / NUM_GPUS)); end=$((ROWS * (g + 1) / NUM_GPUS))
  SHARDS+=("${OUTPUT_DIR}/shards/${STEM}_${start}-${end}_green_results.csv")
  CUDA_VISIBLE_DEVICES="${g}" python "${PROJECT_ROOT}/tools/evaluate_green.py" \
    --input-csv "${INPUT_CSV}" --output-dir "${OUTPUT_DIR}/shards" --model "${GREEN_MODEL}" \
    --batch-size "${BATCH_SIZE}" --start-index "${start}" --end-index "${end}" --resume &
  PIDS+=("$!")
done
for pid in "${PIDS[@]}"; do wait "${pid}"; done
python "${PROJECT_ROOT}/tools/merge_green.py" --input-csv "${INPUT_CSV}" --output-dir "${OUTPUT_DIR}" "${SHARDS[@]}"
