#!/usr/bin/env bash
set -euo pipefail
_DA_COMPLETE_CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_DA_COMPLETE_REQUESTED_BASE="${BASE_ROOT:-/root/DA_GSCE_ChineseFrontend_20261209}"
# Resource inheritance may change cwd/ROOT; restore the package identity afterwards.
if [[ -f "$_DA_COMPLETE_REQUESTED_BASE/.env" ]]; then source "$_DA_COMPLETE_REQUESTED_BASE/.env"; fi
export BASE_ROOT="$_DA_COMPLETE_REQUESTED_BASE"
if [[ -f "$_DA_COMPLETE_CODE_ROOT/.env" ]]; then source "$_DA_COMPLETE_CODE_ROOT/.env"; fi
ROOT="$_DA_COMPLETE_CODE_ROOT"
cd "$ROOT"
if [[ -z "${PYTHON:-}" ]]; then
  LEGACY=/root/autodl-tmp/TEXT_AutoDL_torch190_code_20261123/.venv/bin/python
  if [[ -x "$LEGACY" ]]; then PYTHON="$LEGACY"; else PYTHON="$(command -v python)"; fi
fi
if [[ ! -x "$PYTHON" ]]; then printf 'Missing Python executable: %s\n' "$PYTHON" >&2; exit 2; fi
export PYTHON PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export COMPLETE_CACHE="${COMPLETE_CACHE:-$BASE_ROOT/.cache/trainvalid}"
mkdir -p outputs
