#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
echo 'Starting the frozen 18-checkpoint final evaluation: VALID replay first, then TEST prediction and scoring. No training or model selection.'
echo 'This explicit run.sh command authorizes the single final TEST confirmation.'
"$PYTHON" code/final_test.py evaluate --authorize-final-test "$@"
