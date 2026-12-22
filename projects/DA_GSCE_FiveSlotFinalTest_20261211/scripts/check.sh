#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$PYTHON" -c 'import sys,torch,numpy,transformers; print(dict(python=sys.version.split()[0],torch=torch.__version__,numpy=numpy.__version__,transformers=transformers.__version__,cuda=torch.cuda.is_available(),GPUs=torch.cuda.device_count()))'
"$PYTHON" code/final_test.py preflight "$@"
