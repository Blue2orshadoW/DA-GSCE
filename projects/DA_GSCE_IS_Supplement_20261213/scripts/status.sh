#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$PYTHON" - "$RESULT_ROOT" <<'PY'
import sys,json
from pathlib import Path
r=Path(sys.argv[1]);p=r/'FINAL_STATUS.json'
print('Result realpath:',r.resolve())
print(p.read_text(encoding='utf-8') if p.exists() else 'No final status yet: preflight/smoke may still be running.')
print('Completed:',len([p for p in (r/'runs').glob('*/complete.json') if json.loads(p.read_text()).get('status')=='completed']))
PY
