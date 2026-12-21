#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
python "${PROJECT_ROOT}/main.py" "${COMMON_ARGS[@]}" \
  --task generation --phase train --version stage2 \
  --load "${STAGE1_CKPT:?Set STAGE1_CKPT to the stage-1 best_model.ckpt}" \
  --anatomy_cache_dir "${ANATOMY_CACHE_DIR:?Set ANATOMY_CACHE_DIR to the CXAS coverage maps}" \
  --pt_lr 5.0e-6 --ft_lr 5.0e-5 \
  --generation_decay_start 5 --generation_pt_min_ratio 0.5 --generation_ft_min_ratio 0.1 \
  --label_smoothing 0.05 \
  --epochs "${EPOCHS:-25}" --batch_size "${BATCH_SIZE:-24}" \
  --num_gpus "${NUM_GPUS:-2}" --print_step 50 "$@"
