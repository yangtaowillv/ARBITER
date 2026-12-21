SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
ANN_PATH="${ANN_PATH:?Set ANN_PATH to the longitudinal annotation (tools/build_longitudinal_annotation.py)}"
IMAGES_DIR="${IMAGES_DIR:?Set IMAGES_DIR to the MIMIC-CXR image root}"
VIEW_POSITION_DICT="${VIEW_POSITION_DICT:?Set VIEW_POSITION_DICT to the view-position vocabulary json}"
CKPT_ZOO_DIR="${CKPT_ZOO_DIR:-${PROJECT_ROOT}/checkpoints}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results}"
export TOKENIZERS_PARALLELISM=false
COMMON_ARGS=(
  --project_name "${RESULTS_ROOT}"
  --ann_path "${ANN_PATH}"
  --images_dir "${IMAGES_DIR}"
  --view_position_dict "${VIEW_POSITION_DICT}"
  --ckpt_zoo_dir "${CKPT_ZOO_DIR}"
  --max_length 100
  --encoder_max_length 300
  --hidden_size 768
  --num_findings 18
  --num_latents 128
  --num_regions 4
  --rff_features 256
  --rff_bandwidths 0.5 1.0 2.0 4.0
  --perceiver_num_blocks 3
  --lambda_state 0.2
  --lambda_vis 0.2
  --lambda_prog 0.2
  --lambda_gain 0.1
  --lambda_anat 0.1
)
