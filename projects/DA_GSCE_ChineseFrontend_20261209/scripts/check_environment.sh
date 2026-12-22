#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
"$PYTHON" code/preflight.py --data "$SIMS2_RAW_PKL" --bert "$BERT_CHINESE_DIR" --descriptions "$DESCRIPTION_DIR" --cache "$ROOT/.cache/trainvalid" --out "$ROOT/outputs/preflight.json" --prepare --require-cuda