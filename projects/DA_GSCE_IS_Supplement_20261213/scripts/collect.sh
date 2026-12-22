#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$PYTHON" code/collect.py --output "$RESULT_ROOT"
