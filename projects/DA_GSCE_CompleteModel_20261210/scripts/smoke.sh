#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common_complete.sh"
if [[ ! -f outputs/resources.json ]]; then bash scripts/check_resources.sh; fi
"$PYTHON" code/smoke_complete.py --resources "$ROOT/outputs/resources.json" --gpu "${GPU_ID:-0}"
