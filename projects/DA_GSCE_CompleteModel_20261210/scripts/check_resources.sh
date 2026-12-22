#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common_complete.sh"
"$PYTHON" code/preflight_complete.py --datasets CH_SIMS CH_SIMSV2 MOSI --cache "$COMPLETE_CACHE" --out "$ROOT/outputs/resources.json" --prepare --require-cuda