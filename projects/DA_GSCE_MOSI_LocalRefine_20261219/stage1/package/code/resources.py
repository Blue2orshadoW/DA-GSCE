"""Resolve registered TRAIN/VALID memmaps and exact pretrained BERT assets.

This module does not open prepared PKL files, download assets, or read TEST.
It accepts both CompleteModel and Supplement resource-report schemas.
"""
import hashlib,json,os,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATASETS=('CH_SIMS','CH_SIMSV2','MOSI')
ARMS=('all_sources','without_T','without_A_and_GA','without_V_and_GV')
_DIGEST={}
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(str(tmp),str(p))
def sha(path):
 p=Path(path).resolve();st=p.stat();key=(str(p),st.st_size,st.st_mtime_ns)
 if key not in _DIGEST:
  h=hashlib.sha256()
  with p.open('rb') as f:
   for block in iter(lambda:f.read(4<<20),b''):h.update(block)
  _DIGEST[key]=h.hexdigest()
 return _DIGEST[key]
def path_aliases(value):
 if not value:return []
 value=str(value);out=[Path(value)]
 aliases=('/root/autodl-fs/','/autodl-fs/data/','/autodl-fs/')
 for old in aliases:
  if value.startswith(old):
   rest=value[len(old):]
   out.extend(Path(prefix+rest) for prefix in aliases)
 # Earlier user paths sometimes omitted the leading /root/.
 if value.startswith('autodl-fs/'):out.extend(path_aliases('/root/'+value))
 seen=set();result=[]
 for p in out:
  key=str(p)
  if key not in seen:seen.add(key);result.append(p)
 return result

def resource_reports(explicit=None):
 candidates=[]
 if explicit:candidates.append(explicit)
 elif os.environ.get('RESOURCES_JSON'):candidates.append(os.environ['RESOURCES_JSON'])
 else:
  base=os.environ.get('COMPLETE_MODEL_ROOT','/root/DA_GSCE_CompleteModel_20261210')
  candidates += [str(Path(base)/'outputs/resources.json'),'/root/autodl-tmp/DA_GSCE_CompleteModel_20261210_storage/outputs/resources.json','/root/autodl-tmp/DA_GSCE_IS_Supplement_20261213_results/resources.json']
 reports=[];notes=[]
 for c in candidates:
  p=Path(c)
  if not p.is_file():notes.append({'path':str(p),'status':'missing'});continue
  try:
   obj=read(p)
   if not isinstance(obj.get('datasets'),dict):raise ValueError('No datasets mapping')
   reports.append((p.resolve(),obj));notes.append({'path':str(p.resolve()),'status':'read','SHA256':sha(p)})
  except Exception as e:notes.append({'path':str(p),'status':'invalid','error':str(e)})
 return reports,notes

def candidate_values(dataset,pins,reports):
 dp=pins['datasets'][dataset];cache=[];bert=[]
 if os.environ.get(dataset+'_CACHE'):cache.append(os.environ[dataset+'_CACHE'])
 if os.environ.get('TRAINVALID_ROOT'):cache.append(str(Path(os.environ['TRAINVALID_ROOT'])/dp['cache_suffix']))
 lang='BERT_ENGLISH_DIR' if dataset=='MOSI' else 'BERT_CHINESE_DIR'
 if os.environ.get(lang):bert.append(os.environ[lang])
 for report_path,report in reports:
  item=report['datasets'].get(dataset,{})
  v=item.get('cache',{}).get('path') or item.get('prepared_cache')
  if v:cache.append(v)
  v=item.get('bert',{}).get('directory') or item.get('resolved',{}).get('bert')
  if v:bert.append(v)
 cache += [dp['last_registered_cache'],str(Path('/root/autodl-tmp/DA_GSCE_CompleteModel_20261210_storage/trainvalid')/dp['cache_suffix']),str(Path('/root/DA_GSCE_ChineseFrontend_20261209/.cache/trainvalid')/dp['cache_suffix'])]
 bert.append(dp['last_registered_bert'])
 if dataset=='MOSI':bert += ['/root/autodl-tmp/TEXT_AutoDL_torch190_code_20261123/.cache/bert_compat/42a6c753381ba74055f7','/root/autodl-tmp/bert-base-uncased-official','/root/autodl-fs/MMSA/bert-base-uncased']
 else:bert += ['/root/autodl-fs/MMSA/bert-base-chinese']
 def unique(values):
  out=[];seen=set()
  for v in values:
   for p in path_aliases(v):
    if str(p) not in seen:seen.add(str(p));out.append(p)
  return out
 return unique(cache),unique(bert)

def audit_bert(directory,dataset,pins):
 p=Path(directory).resolve();dp=pins['datasets'][dataset]
 if not p.is_dir():raise FileNotFoundError('BERT directory absent: '+str(p))
 expected=dp['bert_files_SHA256']
 for name,digest in expected.items():
  path=p/name
  if not path.is_file():raise FileNotFoundError('Missing pinned BERT file: '+str(path))
  if sha(path)!=digest:raise ValueError('Pinned BERT SHA differs: '+str(path))
 # Transformers4.30.2 chooses safetensors before bin if it is present. The pinned
 # torch1.9 run used bin; never silently use a newer/mixed weight format.
 if (p/'model.safetensors').exists() or (p/'model.safetensors.index.json').exists():raise ValueError('A safetensors file would override the pinned bin loader; use the registered bin-only compatibility directory')
 if not any((p/n).is_file() for n in ('pytorch_model.bin','pytorch_model.bin.index.json')):raise FileNotFoundError('No Torch1.9-compatible local BERT binary weights: '+str(p))
 cfg=read(p/'config.json');language='english' if dataset=='MOSI' else 'chinese'
 if int(cfg.get('hidden_size',0))!=768 or int(cfg.get('num_hidden_layers',0))!=12:raise ValueError('Not the registered BERT-base architecture')
 return {'directory':str(p),'files_SHA256':expected,'language':language,'weight_format':'pytorch bin, pinned','actual_pretrained_forward_pending_smoke':True}

def disk_requirement(pending_fits):
 """Only best lossless deltas, no optimizer/last/full frozen BERT duplicates.
 Upper allowance: 29M trainable scalars*4 bytes +3MB buffers, then20% margin;
 1.75GiB covers two atomic temporary checkpoints and exports/logs.
 """
 if pending_fits<0:raise ValueError('pending_fits must be nonnegative')
 per=(29_000_000*4+3_000_000)*1.20/2**30
 return {'pending_fits':int(pending_fits),'estimated_checkpoint_GiB_per_fit':per,'margin_GiB':1.75,'required_GiB':pending_fits*per+1.75,'storage_policy':'one best lossless trainable-delta checkpoint per fit; no optimizer/last checkpoint or datasets in result archive'}

def validate_code_tree():
 required=['configs/resource_pins.json','original/code/model.py','original/code/receiver_complete.py','original/code/profiles.py','original/code/dataio.py','code/data_cache.py']
 missing=[n for n in required if not(ROOT/n).is_file()]
 return {'status':'passed' if not missing else 'failed','missing_files':missing}
