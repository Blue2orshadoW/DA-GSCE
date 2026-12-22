#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
stage="${1:-all}"
finish() {
  rc=$?
  trap - EXIT
  "$PYTHON" code/collect.py --output "$RESULT_ROOT" || true
  exit "$rc"
}
trap finish EXIT
bash scripts/check_environment.sh "$stage"
bash scripts/smoke.sh
"$PYTHON" code/run_matrix.py --output "$RESULT_ROOT" --gpus "${GPU_LIST[@]}" --stage "$stage"
