#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common_complete.sh"
"$PYTHON" code/audit_receivers.py --base-root "$BASE_ROOT" --out "$ROOT/outputs/receiver_audit" --device cuda:0 --batch-size 4
"$PYTHON" code/explain_complete.py --base-root "$BASE_ROOT" --out "$ROOT/outputs/hierarchical_explanations" --device cuda:0 --batch-size 4 --split-factor 2