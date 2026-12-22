#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[[ ! -f .env ]] || source .env
PYTHON="${PYTHON:-/root/autodl-tmp/TEXT_AutoDL_torch190_code_20261123/.venv/bin/python}"
[[ -x "$PYTHON" ]] || { echo "Missing PYTHON: $PYTHON. Set its existing executable in .env."; exit 1; }
export PYTHONUNBUFFERED=1
export OUTPUT_DIR="${OUTPUT_DIR:-/root/autodl-tmp/DA_GSCE_FiveSlotFinalTest_20261211_results}"
mkdir -p outputs
