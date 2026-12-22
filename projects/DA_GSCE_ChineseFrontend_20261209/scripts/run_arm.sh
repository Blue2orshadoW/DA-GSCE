#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ARM="${1:?arm required}"; MODE="${2:-train}"
if [[ ! -f outputs/preflight.json ]]; then printf 'Run bash scripts/check_environment.sh first.\n' >&2; exit 2; fi
"$PYTHON" -c 'import json; j=json.load(open("outputs/preflight.json")); assert j.get("status")=="ready" and j.get("full_training_ready") and not j.get("errors"), "Preflight failed or stale; rerun bash scripts/check_environment.sh before training"'
mapfile -t ASSETS < <("$PYTHON" -c 'import json; j=json.load(open("outputs/preflight.json")); r=j["resolved"]; print(r["data"]); print(r["bert"]); print(r["descriptions"])')
ARGS=(--data "${ASSETS[0]}" --bert "${ASSETS[1]}" --descriptions "${ASSETS[2]}" --cache "$ROOT/.cache/trainvalid" --arm "$ARM" --seed "${SEED:-2026}" --batch-size "${BATCH_SIZE:-4}" --eval-batch-size "${BATCH_SIZE:-4}" --accumulation "${ACCUMULATION:-8}" --epochs "${EPOCHS:-32}" --patience 6 --device cuda)
if [[ "$MODE" == smoke ]]; then
  ARGS+=(--smoke --output "$ROOT/outputs/smoke_$(date +%Y%m%d_%H%M%S)_${ARM}")
else
  ARGS+=(--output "$RUN_OUTPUT")
fi
printf 'Precision=FP32; arm=%s; output=%s\n' "$ARM" "$RUN_OUTPUT"
exec "$PYTHON" code/train.py "${ARGS[@]}"