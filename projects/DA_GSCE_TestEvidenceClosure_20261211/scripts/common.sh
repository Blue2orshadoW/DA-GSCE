#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[[ ! -f .env ]] || source .env
PYTHON="${PYTHON:-/root/autodl-tmp/TEXT_AutoDL_torch190_code_20261123/.venv/bin/python}"
[[ -x "$PYTHON" ]] || { echo "Set existing PYTHON in .env: $PYTHON is unavailable"; exit 1; }
export FINAL_TEST_ROOT="${FINAL_TEST_ROOT:-/root/DA_GSCE_FiveSlotFinalTest_20261211}"
export FINAL_TEST_RESULTS="${FINAL_TEST_RESULTS:-/root/autodl-tmp/DA_GSCE_FiveSlotFinalTest_20261211_results}"
export EVIDENCE_OUTPUT="${EVIDENCE_OUTPUT:-/root/autodl-tmp/DA_GSCE_TestEvidenceClosure_20261211_results}"
export PYTHONUNBUFFERED=1
mkdir -p outputs
