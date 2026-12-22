#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" "$PYTHON" code/smoke_real.py --resources "$RESULT_ROOT/resources.json" --out "$RESULT_ROOT/REAL_BATCH_SMOKE.json" --device cuda:0
