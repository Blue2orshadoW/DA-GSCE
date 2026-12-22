#!/usr/bin/env bash
set -euo pipefail
CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$CODE_ROOT/.env" ]]; then
  source <(sed 's/\r$//' "$CODE_ROOT/.env")
fi
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x /root/autodl-tmp/TEXT_AutoDL_torch190_code_20261123/.venv/bin/python ]]; then
    PYTHON=/root/autodl-tmp/TEXT_AutoDL_torch190_code_20261123/.venv/bin/python
  else
    PYTHON="$(command -v python3)"
  fi
fi
if [[ "$PYTHON" == *$'\r'* ]]; then
  printf '%s\n' 'PYTHON contains a CR character. Normalize .env line endings: sed -i "s/\r$//" .env' >&2
  return 2
fi
if [[ ! -x "$PYTHON" ]]; then
  printf 'Python is not executable: %s\n' "$PYTHON" >&2
  return 2
fi
export PYTHON CODE_ROOT
export RESULT_ROOT="${RESULT_ROOT:-/root/autodl-tmp/DA_GSCE_FiveSlotModalityRetrain_20261217_results}"
export GPUS="${GPUS:-0 1}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
mkdir -p -- "$CODE_ROOT/outputs" "$RESULT_ROOT"
