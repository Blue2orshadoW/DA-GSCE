#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
bash scripts/check_environment.sh
mkdir -p outputs/logs
for arm in frozen_global tuned_global tuned_attention; do
  CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" bash scripts/run_arm.sh "$arm" smoke 2>&1 | tee "outputs/logs/smoke_${arm}.log"
done