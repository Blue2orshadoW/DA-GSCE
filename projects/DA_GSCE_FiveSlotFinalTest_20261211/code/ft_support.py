"""Frozen final evaluation helpers. No dataset/model work at import time."""
import csv,hashlib,json,os,sys,zipfile,struct,ast
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REG=ROOT/'configs/FROZEN_REGISTRATION.json'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
 q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');os.replace(str(q),str(p))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def require(x,m):
 if not x:raise RuntimeError(m)
def csvrows(p):
 with Path(p).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def writecsv(p,rows):
 require(bool(rows),'Empty result CSV');p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def register():
 r=read(REG);require(len(r['jobs'])==18,'Frozen eighteen-run registry required')
 manifest=ROOT/'PACKAGE_MANIFEST.json'
 if manifest.is_file():
  for rel,h in read(manifest)['SHA256'].items():require(sha(ROOT/rel)==h,'Final evaluation package source drift: '+rel)
 require(len({j['job_id']for j in r['jobs']})==18,'Duplicate registered job')
 for rel,h in r.get('evaluation_source_SHA256',{}).items():require(sha(ROOT/rel)==h,'Final inference adapter changed: '+rel)
 for rel,h in r['source_SHA256'].items():require(sha(ROOT/rel)==h,'Frozen original source changed: '+rel)
 require(sha(ROOT/'code/ablation_model.py')==r['masked_wrapper_SHA256'],'Mask subclass changed')
 for j in r['jobs']:
  base=ROOT/j['reference']
  for fn,k in [('protocol.json','protocol_SHA256'),('complete.json','complete_SHA256'),('valid_predictions.csv','valid_CSV_SHA256')]:require(sha(base/fn)==j[k],'Reference file changed '+j['job_id']+'/'+fn)
  p=read(base/'protocol.json');require(p['data_manifest_SHA256']==r['assets'][j['dataset']]['data_manifest_SHA256'],'Cache identity differs across frozen jobs')
  for n,h in p['code_SHA256'].items():require(sha(ROOT/'original/code'/n)==h,'Frozen training source differs: '+n)
 return r
def setup():
 sys.path.insert(0,str(ROOT/'original'));sys.path.insert(0,str(ROOT/'original/code'))
def paths(value):
 p=Path(os.path.expandvars(os.path.expanduser(str(value))));out=[p];s=str(p).replace('\\','/')
 for prefix in ['/root/autodl-fs/','/autodl-fs/data/','/autodl-fs/']:
  if s.startswith(prefix):
   tail=s[len(prefix):];out.extend(Path(q)/tail for q in ['/root/autodl-fs','/autodl-fs/data','/autodl-fs']);break
 return out
def find(candidates,kind='file'):
 for value in candidates:
  if not value:continue
  for p in paths(value):
   if (p.is_file()if kind=='file'else p.is_dir()):return p.resolve()
 raise FileNotFoundError('Missing '+kind+': '+repr([str(c)for c in candidates]))
def npzheaders(p):
 result={}
 with zipfile.ZipFile(p)as z:
  for n in z.namelist():
   require(n.endswith('.npy'),'Unexpected NPZ member '+n)
   with z.open(n)as f:
    magic=f.read(8);require(magic[:6]==b'\x93NUMPY','Not NPY');v=magic[6:8];nbytes=2 if v==b'\x01\x00'else 4
    length=struct.unpack('<H'if nbytes==2 else'<I',f.read(nbytes))[0];require(length<65536,'Oversize NPY header')
    result[n[:-4]]=ast.literal_eval(f.read(length).decode('latin1').strip())
 return result
def checkpoint_candidates(j):
 key='WITH_ROOT'if j['variant']=='with_description'else'WITHOUT_ROOT';suffix=Path(j['dataset'])/'default/plain_concat'/('seed_'+str(j['seed']))/'best.pt'
 values=[]
 if os.environ.get(key):values.append(Path(os.environ[key])/suffix)
 values.append(Path(j['source_folder'])/'best.pt')
 if j['variant']=='with_description':values.extend(Path(p)/suffix for p in ['/root/DA_GSCE_CompleteModel_20261210/outputs/matrix','/root/autodl-tmp/DA_GSCE_CompleteModel_20261210_storage/outputs/matrix'])
 else:values.extend(Path(p)/suffix for p in ['/root/DA_GSCE_FiveSlotAblation_20261211/outputs/without_description','/root/autodl-tmp/DA_GSCE_FiveSlotAblation_20261211_storage/outputs/without_description'])
 return values
def check_assets(out,inventory_only=False):
 r=register();result=dict(status='checking',registration_SHA256=sha(REG),TEST_labels_read=False,TEST_PKL_deserialized=False,TEST_predictions_computed=False,jobs={},datasets={},errors=[])
 if inventory_only:
  result['status']='code_inventory_passed';result['note']='Cloud weights/data/BERT/cache not checked';dump(out,result);return result
 hashmemo={}
 def checked(p,h):
  k=str(p)
  if k not in hashmemo:hashmemo[k]=sha(p)
  require(hashmemo[k]==h,'SHA mismatch '+str(p));return p
 roots=[os.environ.get('TRAINVALID_CACHE_ROOT'),'/root/autodl-tmp/DA_GSCE_CompleteModel_20261210_storage/trainvalid','/root/DA_GSCE_ChineseFrontend_20261209/.cache/trainvalid']
 for ds,a in r['assets'].items():
  try:
   raw=checked(find([os.environ.get('RAW_'+ds),a['raw_default']]),a['raw_SHA256'])
   bank=checked(find([os.environ.get('TEST_BANK_'+ds),a['TEST_bank_default'],'/root/DA_GSCE_FrozenDescriptionExport_20261207/outputs/'+ds+'/test_label_free.npz','/root/autodl-tmp/DA_GSCE_FrozenDescriptionExport_20261207/outputs/'+ds+'/test_label_free.npz',ROOT/a['TEST_bank_package']]),a['TEST_bank_SHA256'])
   headers=npzheaders(bank);require(set(headers)=={'nodes','availability','ids','index'},'TEST bank must be label/prediction-free')
   require(tuple(headers['nodes']['shape'])==tuple(a['bank_shape'])and tuple(headers['availability']['shape'])==(a['TEST_N'],6),'TEST bank shape differs')
   cache=None
   for root in roots:
    if not root:continue
    q=Path(root)
    manifests=([q/'manifest.json']if(q/'manifest.json').is_file()else[])+list(q.glob('*/manifest.json'))
    for m in manifests:
     if sha(m)==a['data_manifest_SHA256']:cache=m.parent.resolve();break
    if cache:break
   require(cache is not None,'Missing matching TRAIN/VALID cache manifest for '+ds+'; expected '+a['data_manifest_SHA256'])
   manifest=read(cache/'manifest.json');norm=cache/'normalization.json';require(norm.is_file(),'Missing frozen TRAIN normalization')
   expected=manifest['cache_files_SHA256'].get('normalization.json');require(expected is not None,'Normalization must be hash-bound in trained cache');checked(norm,expected)
   result['datasets'][ds]=dict(raw=str(raw),bank=str(bank),bank_headers=headers,cache=str(cache),cache_manifest_SHA256=a['data_manifest_SHA256'],normalization=str(norm),normalization_SHA256=expected,TEST_N=a['TEST_N'])
  except Exception as e:result['errors'].append(ds+': '+repr(e))
 for j in r['jobs']:
  try:
   p=read(ROOT/j['reference']/'protocol.json');c=read(ROOT/j['reference']/'complete.json')
   cp=checked(find(checkpoint_candidates(j)),j['checkpoint_SHA256'])
   bert=find([os.environ.get('BERT_CHINESE_DIR'if j['dataset']!='MOSI'else'BERT_ENGLISH_DIR'),p['bert']],'directory')
   for n,h in p['pretrained_bert_files_SHA256'].items():checked(bert/n,h)
   require(p['arm']=='plain_concat'and p['seed']==j['seed']and p['dataset']==j['dataset'],'Wrong frozen reference')
   require(c['status']=='completed'and not p['TEST_used']and not c['TEST_used'],'TRAIN/VALID checkpoint required')
   result['jobs'][j['job_id']]=dict(checkpoint=str(cp),bert=str(bert),checkpoint_SHA256=j['checkpoint_SHA256'])
  except Exception as e:result['errors'].append(j['job_id']+': '+repr(e))
 result['status']='ready_for_VALID_replay_not_TEST_executed'if not result['errors']else'blocked_assets'
 dump(out,result);require(not result['errors'],'Asset preflight blocked; see '+str(out));return result