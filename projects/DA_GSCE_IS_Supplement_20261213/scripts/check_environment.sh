#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$PYTHON" code/resources.py --output "$RESULT_ROOT" --gpus "${GPU_LIST[@]}"
"$PYTHON" code/run_matrix.py --output "$RESULT_ROOT" --gpus "${GPU_LIST[@]}" --stage "${1:-all}" --plan-only
