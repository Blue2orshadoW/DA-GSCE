#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export RUN_OUTPUT="${RUN_OUTPUT:-$ROOT/outputs/development_fp32_20261210}"
if [[ "$RUN_OUTPUT" == "$ROOT/outputs/development" ]]; then
  printf 'Preserve old AMP results. Set RUN_OUTPUT to a NEW FP32 directory.\n' >&2
  exit 2
fi
BACKUP="$ROOT/outputs/precision_restart_backups/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP/logs"
for name in launch_all.log worker_gpu0.log worker_gpu1.log preflight.json FINAL_STATUS.json; do
  if [[ -f "$ROOT/outputs/$name" ]]; then cp -p "$ROOT/outputs/$name" "$BACKUP/$name"; fi
done
for logfile in "$ROOT/outputs/logs/"*.log; do
  if [[ -f "$logfile" ]]; then cp -p "$logfile" "$BACKUP/logs/"; fi
done
printf 'Prior logs saved to %s; old checkpoints are not moved.\n' "$BACKUP"
printf 'Three-arm FP32 restart; old AMP artifacts preserved; output=%s\n' "$RUN_OUTPUT"
exec bash "$ROOT/scripts/run_all.sh"