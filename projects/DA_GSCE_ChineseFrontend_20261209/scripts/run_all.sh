#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p outputs/logs
finish() {
  RC=$?
  trap - EXIT
  COLLECT_RC=0
  "$PYTHON" code/collect.py --seed "${SEED:-2026}" --runs-dir "$RUN_OUTPUT" || COLLECT_RC=$?
  if (( RC == 0 && COLLECT_RC != 0 )); then RC=$COLLECT_RC; fi
  exit "$RC"
}
trap finish EXIT
bash scripts/check_environment.sh
"$PYTHON" -c 'import torch; assert torch.cuda.device_count() >= 2, "run_all requires two visible GPUs; check CUDA_VISIBLE_DEVICES"'
# Both worker log files exist before the processes are launched.
printf 'GPU0: frozen_global -> tuned_global\n' > outputs/worker_gpu0.log
printf 'GPU1: tuned_attention\n' > outputs/worker_gpu1.log
(
  CUDA_VISIBLE_DEVICES=0 bash scripts/run_arm.sh frozen_global 2>&1 | tee outputs/logs/frozen_global.log
  CUDA_VISIBLE_DEVICES=0 bash scripts/run_arm.sh tuned_global 2>&1 | tee outputs/logs/tuned_global.log
) >> outputs/worker_gpu0.log 2>&1 &
PID0=$!
(CUDA_VISIBLE_DEVICES=1 bash scripts/run_arm.sh tuned_attention 2>&1 | tee outputs/logs/tuned_attention.log) >> outputs/worker_gpu1.log 2>&1 &
PID1=$!
printf 'Started GPU0 PID=%s; GPU1 PID=%s; seed=%s\n' "$PID0" "$PID1" "${SEED:-2026}"
RC0=0; RC1=0
wait "$PID0" || RC0=$?
wait "$PID1" || RC1=$?
if (( RC0 != 0 || RC1 != 0 )); then printf 'Partial failure: GPU0=%s GPU1=%s; inspect worker logs.\n' "$RC0" "$RC1" >&2; exit 1; fi