#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/common.sh"
cd -- "$CODE_ROOT"
"$PYTHON" code/preflight.py --out outputs/preflight.json --result-root "$RESULT_ROOT" "$@"
