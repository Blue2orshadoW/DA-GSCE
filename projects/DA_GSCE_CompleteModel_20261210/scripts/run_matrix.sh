#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common_complete.sh"
STAGE="${1:-core}"
if [[ ! -f outputs/resources.json ]]; then bash scripts/check_resources.sh; fi
"$PYTHON" code/run_complete_matrix.py --resources "$ROOT/outputs/resources.json" --stage "$STAGE" --datasets CH_SIMS CH_SIMSV2 MOSI --seeds 2026 2027 2028 --gpus 0 1 --base-root "$BASE_ROOT" --output "$ROOT/outputs/matrix" --reuse --continue-on-error