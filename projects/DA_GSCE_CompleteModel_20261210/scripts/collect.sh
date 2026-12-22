#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common_complete.sh"
"$PYTHON" code/collect_complete.py --outputs "$ROOT/outputs"
