#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f "$ROOT/.env" ]]; then source "$ROOT/.env"; fi
if [[ -z "${PYTHON:-}" ]]; then
  LEGACY_PY=/root/autodl-tmp/TEXT_AutoDL_torch190_code_20261123/.venv/bin/python
  if [[ -x "$LEGACY_PY" ]]; then PYTHON="$LEGACY_PY"; else PYTHON="$(command -v python)"; fi
fi
if [[ ! -x "$PYTHON" ]]; then printf 'Python executable missing: %s\n' "$PYTHON" >&2; exit 2; fi
export PYTHON
export PYTHONDONTWRITEBYTECODE=1
export SIMS2_RAW_PKL="${SIMS2_RAW_PKL:-/root/autodl-fs/MMSA/DMD/dataset/SIMSV2/unaligned.pkl}"
export BERT_CHINESE_DIR="${BERT_CHINESE_DIR:-/root/autodl-fs/MMSA/bert-base-chinese}"
export DESCRIPTION_DIR="${DESCRIPTION_DIR:-}"
mkdir -p outputs .cache
export RUN_OUTPUT="${RUN_OUTPUT:-$ROOT/outputs/development_fp32_20261210}"
