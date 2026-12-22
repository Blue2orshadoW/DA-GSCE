#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common_complete.sh"
if pgrep -af '[r]un_project\.py|[t]rain_complete\.py|[r]un_complete_matrix\.py'; then
  printf 'Project still running; do not switch BERT paths during a run.\n' >&2
  exit 2
fi
legacy="${LEGACY_ROOT:-/root/autodl-tmp/TEXT_AutoDL_torch190_code_20261123}"
raw="${BERT_ENGLISH_SOURCE:-/root/autodl-tmp/bert-base-uncased-official}"
[[ -f "$legacy/code/prepare_bert.py" ]] || { printf 'Missing existing converter: %s\n' "$legacy/code/prepare_bert.py" >&2; exit 2; }
export BERT_ENGLISH_DIR
BERT_ENGLISH_DIR="$("$PYTHON" "$legacy/code/prepare_bert.py" --bert "$raw" --cache "$legacy/.cache/bert_compat")"
"$PYTHON" - <<'PY'
import hashlib,json,os,shlex,time
from pathlib import Path
import torch
from transformers import BertModel
torch.set_num_threads(4)
p=Path(os.environ['BERT_ENGLISH_DIR']);assert(p/'pytorch_model.bin').is_file()
model,info=BertModel.from_pretrained(str(p),local_files_only=True,output_loading_info=True)
missing=[k for k in info.get('missing_keys',[])if not(k[5:]if k.startswith('bert.')else k).startswith('pooler.')]
if missing or info.get('mismatched_keys')or info.get('error_msgs'):raise RuntimeError('Active BERT load failed: '+str(info))
assert model.config.vocab_size==30522 and model.config.hidden_size==768 and len(model.encoder.layer)==12
assert all(torch.isfinite(v).all() for v in model.parameters())
model.eval()
with torch.no_grad():output=model(input_ids=torch.tensor([[101,102]]),attention_mask=torch.ones(1,2,dtype=torch.long)).last_hidden_state
assert tuple(output.shape)==(1,2,768)and torch.isfinite(output).all()
env=Path('.env');text=env.read_text(encoding='utf-8-sig')if env.is_file()else''
backup=Path('outputs/config_backups')/('.env.before_english_bert_'+time.strftime('%Y%m%d_%H%M%S'));backup.parent.mkdir(parents=True,exist_ok=True)
if env.is_file():backup.write_bytes(env.read_bytes())
lines=[v for v in text.splitlines()if not v.strip().startswith(('export BERT_ENGLISH_DIR=','BERT_ENGLISH_DIR='))]
lines.append('export BERT_ENGLISH_DIR='+shlex.quote(str(p)))
tmp=env.with_name('.env.english_bert.tmp');tmp.write_text('\n'.join(lines)+'\n',encoding='utf8');os.replace(str(tmp),str(env))
report=dict(status='english_BERT_CPU_load_and_forward_passed',directory=str(p),torch=torch.__version__,missing_active_keys=missing,unused_checkpoint_keys=info.get('unexpected_keys',[]),output_shape=list(output.shape),conversion=json.loads((p/'conversion.json').read_text())if(p/'conversion.json').is_file()else None,training_performed=False,TEST_used=False,Chinese_BERT_changed=False)
Path('outputs/ENGLISH_BERT_LOAD_QA.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print('ENGLISH_BERT_READY:',p,flush=True)
PY
source scripts/common_complete.sh
bash scripts/check_resources.sh
"$PYTHON" - <<'PY'
import json
from pathlib import Path
r=json.loads(Path('outputs/resources.json').read_text(encoding='utf8'));blocked=[]
for ds in ('CH_SIMS','CH_SIMSV2','MOSI'):
    v=r['datasets'][ds];print(ds,'ready=',v.get('full_training_ready'),flush=True)
    if not v.get('full_training_ready'):blocked.append(ds)
if blocked:raise SystemExit('Resources still blocked: '+','.join(blocked)+'; no training started')
print('ALL_THREE_DATASETS_READY',flush=True)
PY
