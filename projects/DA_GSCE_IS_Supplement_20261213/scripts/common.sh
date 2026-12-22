#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f .env ]]; then source <(sed 's/\r$//' .env); fi
if [[ -z "${PYTHON:-}" ]]; then
  for p in /root/autodl-tmp/TEXT_AutoDL_torch190_code_20261123/.venv/bin/python /root/miniconda3/bin/python; do
    if [[ -x "$p" ]]; then PYTHON="$p"; break; fi
  done
fi
: "${PYTHON:?Set export PYTHON=/existing/python3.8/bin/python in .env}"
[[ -x "$PYTHON" ]] || { echo "Python executable is missing: $PYTHON"; exit 1; }
export PYTHON
export RESULT_ROOT="${RESULT_ROOT:-/root/autodl-tmp/DA_GSCE_IS_Supplement_20261213_results}"
export PYTHONUNBUFFERED=1
mkdir -p "$RESULT_ROOT" "$ROOT/logs"
read -r -a GPU_LIST <<< "${GPUS:-0 1}"
