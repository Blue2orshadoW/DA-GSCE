#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$PYTHON" code/final_test.py valid-only "$@"
