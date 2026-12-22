#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
echo 'Frozen TEST evidence only: 9 confirmed with-description checkpoints; no training or model selection.'
"$PYTHON" code/run_evidence.py run "$@"
