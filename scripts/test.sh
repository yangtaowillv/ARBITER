#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
python "${PROJECT_ROOT}/main.py" "${COMMON_ARGS[@]}" \
  --task generation --phase test --version test \
  --data_name "${DATA_NAME:-mimic_cxr}" \
  --test_ckpt_path "${TEST_CKPT:?Set TEST_CKPT to a stage-2 checkpoint}" \
  --num_beams 3 --batch_size "${BATCH_SIZE:-16}" --num_gpus 1 "$@"
