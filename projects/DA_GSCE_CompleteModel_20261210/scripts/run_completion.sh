#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common_complete.sh"
STAGE="${1:-core}"
"$PYTHON" code/run_project.py --stage "$STAGE" --base-root "$BASE_ROOT" --datasets CH_SIMS CH_SIMSV2 MOSI --seeds 2026 2027 2028 --gpus 0 1
