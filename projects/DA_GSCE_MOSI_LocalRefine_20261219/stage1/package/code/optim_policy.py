"""Small tested policies; prediction, labels and architecture are unchanged."""
import json,hashlib,math
from pathlib import Path

def load_preset(path,name):
 p=Path(path);plan=json.loads(p.read_text(encoding='utf-8-sig'))
 if plan.get('TEST_used')is not False or plan.get('dataset')!='MOSI':raise ValueError('Expected MOSI TRAIN/VALID-only plan')
 matches=[r for r in plan['presets']if r['name']==name]
 if len(matches)!=1:raise ValueError('Unknown/duplicate preset '+name)
 r=dict(matches[0])
 for key in ['epochs','patience','batch_size','eval_batch_size','accumulation','cpu_threads']:
  if not isinstance(r[key],int)or r[key]<1:raise ValueError('Invalid '+key)
 if not(0<=r['dropout']<1)or min(r['lr'],r['bert_lr'])<=0:raise ValueError('Invalid dropout/lr')
 if r['weight_decay']<0 or not(0<=r['warmup_ratio']<1)or not(0<=r['end_lr_factor']<=1):raise ValueError('Invalid regularization/schedule')
 return r,hashlib.sha256(p.read_bytes()).hexdigest()

def planned_steps(n,batch_size,accumulation,epochs):
 return int(math.ceil(math.ceil(n/float(batch_size))/accumulation))*epochs

def lr_factor(step,total,scheduler,warmup_ratio,end_factor):
 if not(1<=step<=total):raise ValueError('Optimizer step out of declared budget')
 if scheduler=='constant':return 1.
 if scheduler!='warmup_linear':raise ValueError('Unknown scheduler')
 warm=int(math.ceil(total*warmup_ratio))
 if warm and step<=warm:return step/float(warm)
 if total==warm:return 1.
 progress=(step-warm)/float(total-warm)
 return 1.-(1.-end_factor)*progress

def optimizer_groups(named,bert_lr,head_lr,weight_decay,policy):
 if policy not in ('all','exclude_bias_norm'):raise ValueError('Unknown AdamW policy')
 groups=[]
 for prefix,lr in [('bert_last4',bert_lr),('receiver',head_lr)]:
  values=[(n,p)for n,p in named if n.startswith('bert.')==(prefix=='bert_last4')]
  if policy=='all':
   if values:groups.append(dict(name=prefix,params=[p for _,p in values],lr=lr,initial_lr=lr,weight_decay=weight_decay))
  else:
   for excluded in [False,True]:
    subset=[p for n,p in values if (n.endswith('bias')or p.ndim<=1)==excluded]
    if subset:groups.append(dict(name=prefix+('_no_decay'if excluded else'_decay'),params=subset,lr=lr,initial_lr=lr,weight_decay=0. if excluded else weight_decay))
 ids=[id(p)for g in groups for p in g['params']]
 if len(ids)!=len(named)or len(set(ids))!=len(ids):raise AssertionError('Optimizer parameter partition differs')
 return groups

def score_distribution(rows):
 import numpy as np
 p=np.asarray([r['prediction']for r in rows],dtype=np.float64)
 y=np.asarray([r['y']for r in rows],dtype=np.float64)
 return dict(N=len(p),prediction_mean=float(p.mean()),prediction_std=float(p.std()),label_mean=float(y.mean()),label_std=float(y.std()),fraction_abs_prediction_gt_2p95=float((abs(p)>2.95).mean()))
