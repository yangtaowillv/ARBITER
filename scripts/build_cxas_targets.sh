#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
: "${CXAS_PATH:?Set CXAS_PATH}"
export CXAS_NO_WELCOME=1
exec python "${PROJECT_ROOT}/tools/build_cxas_anatomy_targets.py" "$@"
