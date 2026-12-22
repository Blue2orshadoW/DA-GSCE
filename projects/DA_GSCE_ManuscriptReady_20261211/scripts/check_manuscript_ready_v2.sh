#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common_complete.sh"
exec "$PYTHON" code/run_manuscript_ready_v2.py --base-root "$BASE_ROOT" --gpus 0 1 --check-only
