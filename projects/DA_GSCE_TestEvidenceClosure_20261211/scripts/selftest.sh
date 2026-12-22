#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$PYTHON" code/selftest.py --final-root "$FINAL_TEST_ROOT"
"$PYTHON" code/case_text.py --self-test
