#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
cd "$CODE_ROOT"
read -r -a gpu_values <<< "$GPUS"
read -r -a seed_values <<< "${SEEDS:-2026 2027 2028}"
read -r -a dataset_values <<< "${DATASETS:-CH_SIMS CH_SIMSV2 MOSI}"
exec "$PYTHON" code/workflow.py collect --outputs "$RESULT_ROOT" --datasets "${dataset_values[@]}" --seeds "${seed_values[@]}" --gpus "${gpu_values[@]}" "$@"
