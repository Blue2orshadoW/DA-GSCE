import os,sys,json,hashlib,random,time,uuid,threading
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'original'/'code'));sys.path.insert(0,str(ROOT/'original'))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
_write_lock=threading.RLock()
def write(p,v):
 with _write_lock:
  p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
  q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(str(q),str(p))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(4<<20),b''):h.update(c)
 return h.hexdigest()
def seed(n):
 random.seed(n);np.random.seed(n);torch.manual_seed(n)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(n)
def move(b,device):return {k:v.to(device) if torch.is_tensor(v) else v for k,v in b.items()}
def runtime(cpu_threads=4):
 torch.set_num_threads(cpu_threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 return {'python':sys.version.split()[0],'torch':torch.__version__,'numpy':np.__version__,'CUDA':torch.cuda.is_available(),'TF32':False}
def event(name,**kw):print(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),event=name,**kw),ensure_ascii=False),flush=True)
def score(y,p,dataset):
 y=np.asarray(y,np.float64);p=np.asarray(p,np.float64)
 c=lambda x:np.round(np.clip(x,-1,1)) if dataset=='MOSI' else np.searchsorted([-.1,.1],x,side='left')
 return dict(N=len(y),MAE=float(abs(y-p).mean()),Corr=float(np.corrcoef(y,p)[0,1]) if np.std(y)>0 and np.std(p)>0 else None,Acc3=float((c(y)==c(p)).mean()))

# Compatibility helpers used by the cached-resource and collection entries.
dump=write
def require(value,message):
 if not value:raise RuntimeError(message)
def write_csv(path,rows):
 import csv
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if not rows:return
 with path.open('w',encoding='utf-8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
