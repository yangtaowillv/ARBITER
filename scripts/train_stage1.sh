#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
python "${PROJECT_ROOT}/main.py" "${COMMON_ARGS[@]}" \
  --task alignment --phase train --version stage1 \
  --anatomy_cache_dir "${ANATOMY_CACHE_DIR:?Set ANATOMY_CACHE_DIR to the CXAS coverage maps}" \
  --pt_lr 5.0e-5 --patience 10 \
  --epochs "${EPOCHS:-25}" --batch_size "${BATCH_SIZE:-64}" \
  --num_gpus "${NUM_GPUS:-2}" --print_step 50 "$@"
