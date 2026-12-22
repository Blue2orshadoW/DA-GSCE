"""Independent per-dataset resource audit; partial availability is explicit."""
import os,sys,json,argparse,time
from pathlib import Path
import numpy as np,torch
from dataio import resolve_path,path_candidates,sha256,read_json,write_json,collate_batch
from profiles import PROFILES,get_profile,bert_candidates
from profile_data import inspect_profile_sources,prepare_profile_data
ROOT=Path(__file__).resolve().parents[1]
SKIP={'.venv','venv','.git','.cache','models','checkpoints','node_modules','__pycache__','bert-base-chinese','bert-base-uncased','bert-base-uncased-official'}
HASHES={}
def digest(p):
 p=Path(p).resolve();key=(str(p),p.stat().st_size,p.stat().st_mtime_ns)
 if key not in HASHES:HASHES[key]=sha256(p)
 return HASHES[key]
def roots():
 out=[ROOT/'assets',Path('/root/autodl-tmp'),Path('/root/autodl-fs/MMSA/DMD/dataset'),Path('/autodl-fs/data/MMSA/DMD/dataset'),Path('/root/autodl-fs/MMSA'),Path('/autodl-fs/data/MMSA')]
 parent=Path('/root')
 if parent.is_dir():out +=[p for p in parent.iterdir()if p.is_dir()and p.name.startswith(('DA_GSCE','RelationalGSCE','TEXT_AutoDL'))]
 seen=set();result=[]
 for p in out:
  if p.is_dir()and str(p.resolve())not in seen:seen.add(str(p.resolve()));result.append(p.resolve())
 return result

def discover_raw(profile,explicit=None,local=False):
 if explicit:
  p=resolve_path(explicit)
  if digest(p)!=profile['raw_SHA256']:raise ValueError('Explicit raw file SHA does not match '+profile['dataset'])
  return p,{'mode':'explicit','argument':str(explicit),'realpath':str(p),'SHA256':digest(p)}
 candidates=[]
 envs={'CH_SIMS':['SIMS_PKL','SIMS_RAW_PKL'],'CH_SIMSV2':['SIMS2_RAW_PKL','SIMS2_PKL'],'MOSI':['MOSI_PKL','MOSI_RAW_PKL']}
 candidates +=[os.environ[v]for v in envs[profile['dataset']]if os.environ.get(v)]
 candidates+=profile['raw_candidates']
 if local:candidates.insert(0,profile['local_raw_path'])
 checked=[];seen=set()
 def check(value):
  try:p=resolve_path(value)
  except FileNotFoundError:return None
  if str(p)in seen:return None
  seen.add(str(p));h=digest(p);checked.append({'realpath':str(p),'SHA256':h})
  return p if h==profile['raw_SHA256']else None
 for c in candidates:
  p=check(c)
  if p:return p,{'mode':'pinned candidate SHA','checked':checked,'realpath':str(p),'SHA256':digest(p)}
 # Only original-feature PKL names, bounded roots/depth. Never open weights.
 wanted={'CH_SIMS':{'unaligned_39.pkl'},'CH_SIMSV2':{'unaligned.pkl'},'MOSI':{'unaligned_50.pkl'}}[profile['dataset']]
 scanned=roots()
 for root in scanned:
  for base,dirs,files in os.walk(str(root)):
   depth=len(Path(base).relative_to(root).parts);dirs[:]=[d for d in dirs if d not in SKIP]if depth<6 else[]
   for name in files:
    if name in wanted:
     p=check(Path(base)/name)
     if p:return p,{'mode':'bounded original-PKL discovery, SHA-confirmed','roots':[str(v)for v in scanned],'checked':checked,'realpath':str(p),'SHA256':digest(p)}
 raise FileNotFoundError('Missing '+profile['dataset']+' original PKL with SHA256 '+profile['raw_SHA256']+'; checked '+repr(checked)+'; supply explicit --data-* path. No dataset download performed.')

def discover_descriptions(profile,explicit=None,local=False):
 candidates=[]
 if explicit:candidates=[resolve_path(explicit,'directory')]
 else:
  var=profile['dataset']+'_DESCRIPTIONS_DIR'
  if os.environ.get(var):candidates.append(Path(os.environ[var]))
  if local:candidates.append(Path(profile['local_description_dir']))
  candidates +=[ROOT/'assets'/profile['dataset']/'descriptions',ROOT/'assets/descriptions'/profile['dataset'],ROOT/'upload_assets'/profile['dataset']/'descriptions']
  for root in roots():
   for base,dirs,files in os.walk(str(root)):
    depth=len(Path(base).relative_to(root).parts);dirs[:]=[d for d in dirs if d not in SKIP]if depth<7 else[]
    if'train.npz'in files and'valid.npz'in files:candidates.append(Path(base))
 seen=set();checked=[]
 for folder in candidates:
  try:p=resolve_path(folder,'directory')
  except FileNotFoundError:continue
  if str(p)in seen:continue
  seen.add(str(p));tr=p/'train.npz';va=p/'valid.npz'
  if not tr.is_file()or not va.is_file():continue
  h=digest(tr);checked.append({'directory':str(p),'train_SHA256':h})
  if h==profile['description_SHA256']['train']and digest(va)==profile['description_SHA256']['valid']:return p,{'mode':'explicit SHA-confirmed'if explicit else'bounded candidate discovery, SHA-confirmed','realpath':str(p),'checked':checked,'SHA256':profile['description_SHA256']}
 raise FileNotFoundError('Missing '+profile['dataset']+' pure GA/GV train.npz + valid.npz with SHAs '+repr(profile['description_SHA256'])+'; no zero-fill, no download')

def require_runtime_weight_format(directory):
 """File existence is insufficient: Torch1.9 cannot use the safe torch reader."""
 from transformers.utils import is_safetensors_available
 p=Path(directory)
 binary=any((p/n).is_file()for n in ('pytorch_model.bin','pytorch_model.bin.index.json'))
 safe=any((p/n).is_file()for n in ('model.safetensors','model.safetensors.index.json'))
 safe_enabled=bool(is_safetensors_available());frombuffer=hasattr(torch,'frombuffer')
 if safe and (not binary or safe_enabled) and(not safe_enabled or not frombuffer):
  raise ValueError('BERT weights exist but the current Torch/Transformers runtime cannot load safetensors directly. Use the existing TEXT code/prepare_bert.py to create a separate bin-only compatibility directory, then set BERT_ENGLISH_DIR to its printed path; do not rename model.safetensors or upgrade torch.')
 if not binary and not safe:raise FileNotFoundError('No local BERT binary/safetensors checkpoint')
 return {'selected_format':'safetensors'if safe and safe_enabled else'pytorch_bin',
  'safetensors_enabled_in_transformers':safe_enabled,'torch_has_frombuffer':frombuffer,
  'weights_loaded':False,'scope':'runtime format compatibility gate only; actual forward remains required'}
def check_bert(profile,explicit=None):
 if profile['bert_language']=='chinese':
  from preflight import check_bert as chinese
  last=[]
  for value in([explicit]if explicit else bert_candidates('chinese')):
   if not value:continue
   try:
    directory,info=chinese(value);info['weight_format_QA']=require_runtime_weight_format(directory);return directory,info
   except(FileNotFoundError,ValueError)as e:last.append(str(e))
  raise FileNotFoundError('Chinese BERT unavailable/incompatible: '+repr(last))
 errors=[]
 for value in([explicit]if explicit else bert_candidates('english')):
  if not value:continue
  try:
   p=resolve_path(value,'directory');config=read_json(p/'config.json')
   with(p/'vocab.txt').open('r',encoding='utf8')as f:words=[line.rstrip('\n')for line in f.readlines()]
   expected={'hidden_size':768,'num_hidden_layers':12,'num_attention_heads':12,'vocab_size':30522}
   if any(config.get(k)!=v for k,v in expected.items())or config.get('max_position_embeddings',0)<50 or config.get('model_type','bert')!='bert'or len(words)!=30522:raise ValueError('Expected uncased English BERT base architecture/vocabulary')
   if any(words[i]!=s for i,s in [(0,'[PAD]'),(100,'[UNK]'),(101,'[CLS]'),(102,'[SEP]')]):raise ValueError('English BERT special token mapping differs')
   weights=[f for f in [p/'pytorch_model.bin',p/'model.safetensors']if f.is_file()];files=[p/'config.json',p/'vocab.txt']
   if not weights:
    for index in [p/'pytorch_model.bin.index.json',p/'model.safetensors.index.json']:
     if index.is_file():
      files.append(index);mapping=read_json(index).get('weight_map',{})
      for rel in sorted(set(mapping.values())):
       f=(p/rel).resolve()
       if p not in f.parents or not f.is_file():raise FileNotFoundError('Missing/unsafe English BERT shard')
       weights.append(f)
   if not weights:raise FileNotFoundError('Local English BERT weight file missing')
   files+=weights;format_QA=require_runtime_weight_format(p)
   return p,{'weight_format_QA':format_QA,'realpath':str(p),'language':'english','architecture':expected,'files_SHA256':{str(f.relative_to(p)):digest(f)for f in files},'pretrained_forward_QA':'not performed by resource preflight; must pass actual normal smoke','weights_loaded':False,'vocab_parser':'readlines + rstrip LF; no Unicode splitlines'}
  except(FileNotFoundError,ValueError)as e:errors.append(str(e))
 raise FileNotFoundError('English BERT unavailable/incompatible: '+repr(errors))

def data_batch_qa(store,profile,storage,splits):
 norm=read_json(store.path/'normalization.json');rows=[]
 for part,N in [('train',profile['TRAIN_N']),('valid',profile['VALID_N'])]:
  ds=store.dataset(part);assert len(ds)==N;batch=collate_batch([ds[i]for i in range(8)])
  assert batch['description'].shape==(8,2,128)and batch['text_ids'].shape==(8,profile['text_length'])
  if profile['dataset']=='MOSI':assert'unimodal_y'not in batch
  for i in [0,1,7]:
   item=ds[i];s=splits[part];assert item['id']==str(s['id'][i]);assert np.array_equal(item['text_ids'].numpy(),s['text_bert'][i,0]);assert np.array_equal(item['description'].numpy(),s['description'][i]);assert float(item['y'])==float(s['y'][i]);gaps={}
   for mod in ['audio','vision']:
    raw=np.nan_to_num(np.asarray(storage.values(s['source'][mod])[i]),nan=0.,posinf=0.,neginf=0.);mask=item[mod+'_mask'].numpy();mu=np.asarray(norm[mod]['mean']);std=np.asarray(norm[mod]['std']);expected=(np.clip((raw-mu)/std,-12,12)*mask[:,None]).astype(np.float32);gaps[mod]=float(abs(expected-item[mod].numpy()).max());assert gaps[mod]==0
   rows.append({'split':part,'row':i,'id':item['id'],'source_reconstruction_maxgaps':gaps,'tokens_GA_GV_y_exact':True})
  for mod in ['audio','vision']:
   assert torch.isfinite(batch[mod]).all()and not torch.any(batch[mod][~batch[mod+'_mask']])
 try:store.dataset('test')
 except ValueError:pass
 else:raise AssertionError('TEST constructor accepted')
 return {'status':'passed','real_input_records':rows,'real_batch_N_per_split':8,'TEST_constructor_rejected':True,'model_or_training_executed':False}

def main(a):
 start=time.perf_counter();results={};cuda_ok=not a.require_cuda or torch.cuda.is_available()
 for name in a.datasets:
  p=get_profile(name);ds=p['dataset'];r={'status':'blocked','data_ready':False,'full_training_ready':False,'resolved':{'data':None,'descriptions':None,'bert':None,'cache':str(Path(a.cache).resolve())},'errors':[],'warnings':[],'profile':p}
  explicit_raw=getattr(a,'data_'+ds);explicit_desc=getattr(a,'desc_'+ds)
  for resource,fn in [('data',lambda:discover_raw(p,explicit_raw,a.local_qa)),('descriptions',lambda:discover_descriptions(p,explicit_desc,a.local_qa)),('bert',lambda:check_bert(p,a.bert_chinese if p['bert_language']=='chinese'else a.bert_english))]:
   try:
    path,info=fn();r['resolved'][resource]=str(path);r[resource+'_resource']=info
   except Exception as e:r['errors'].append({'resource':resource,'error':type(e).__name__+': '+str(e)})
  if r['resolved']['data']and r['resolved']['descriptions']:
   try:
    profile,data,storage,splits,identity=inspect_profile_sources(ds,r['resolved']['data'],r['resolved']['descriptions']);r['identity']=identity;r['labels_available']=['global','T','A','V']if p['unimodal_labels_expected']else['global'];r['data_ready']=True;r['language_audit']={part:s['language_audit']for part,s in splits.items()}
    if a.prepare:
     store=prepare_profile_data(ds,data,r['resolved']['descriptions'],a.cache);r['prepared_cache']=str(store.path);r['real_data_QA']=data_batch_qa(store,p,storage,splits);r['mask_audit']=store.manifest['mask_audit']
   except Exception as e:r['data_ready']=False;r['errors'].append({'resource':'data_contract','error':type(e).__name__+': '+str(e)})
  if not cuda_ok:r['errors'].append({'resource':'CUDA','error':'required CUDA unavailable'})
  r['full_training_ready']=r['data_ready']and r['resolved']['bert']is not None and cuda_ok and not r['errors'];r['status']='ready'if r['full_training_ready']else'data_ready_bert_unverified'if r['data_ready']and a.data_qa_only else'blocked'
  if ds=='MOSI':r['warnings'].append('Original MOSI has no independent T/A/V labels: corresponding audit unavailable; global L1 training unaffected. No fabricated labels or extra loss.')
  results[ds]=r
 ready=[ds for ds,r in results.items()if r['full_training_ready']];dataready=[ds for ds,r in results.items()if r['data_ready']]
 status='ready'if len(ready)==len(results)else'partial_ready'if ready else'data_only_QA'if a.data_qa_only and dataready else'blocked'
 report={'status':status,'datasets':results,'ready_datasets':ready,'data_ready_datasets':dataready,'requested_datasets':a.datasets,'TEST_used':False,'TEST_arrays_materialized':False,'TEST_labels_read':False,'downloads_performed':False,'runtime':{'python':sys.version.split()[0],'torch':torch.__version__,'numpy':np.__version__,'CUDA_available':torch.cuda.is_available()},'seconds':time.perf_counter()-start};write_json(a.out,report);print(json.dumps({'status':status,'ready':ready,'data_ready':dataready,'out':str(a.out),'seconds':report['seconds']},ensure_ascii=False),flush=True)
 return 0 if ready or a.data_qa_only and dataready else 1
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--datasets',nargs='+',choices=list(PROFILES),default=list(PROFILES));parser.add_argument('--bert-chinese');parser.add_argument('--bert-english');parser.add_argument('--cache',default=str(ROOT/'.cache/trainvalid'));parser.add_argument('--out',default=str(ROOT/'outputs/preflight_complete.json'));parser.add_argument('--prepare',action='store_true');parser.add_argument('--require-cuda',action='store_true');parser.add_argument('--data-qa-only',action='store_true');parser.add_argument('--local-qa',action='store_true')
 for ds,short in [('CH_SIMS','sims'),('CH_SIMSV2','sims2'),('MOSI','mosi')]:
  parser.add_argument('--data-'+short,'--data-'+ds.lower().replace('_','-'),dest='data_'+ds);parser.add_argument('--descriptions-'+short,'--descriptions-'+ds.lower().replace('_','-'),dest='desc_'+ds)
 args=parser.parse_args();sys.exit(main(args))
