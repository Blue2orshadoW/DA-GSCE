"""CH-SIMSv2 TRAIN/VALID-only, source-complete portable data contract.

No pickle.load and no TEST array access. Numeric values are cleaned/standardized
with TRAIN valid-position population statistics and stored as float32 memmaps.
"""
import os,sys,json,hashlib,importlib.util,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
ROOT=Path(__file__).resolve().parents[1]
DATA_SHA256='c5327d86ff1521395935d7b2929a3d3a56a9770a32edeb1feb16eac89177f8c5'
DESC_SHA256={'train':'849c301657804ecf3d0495b8fa930f93e5e9bcd6a33bf5da0efb4b7a51c49209','valid':'48346460483bce4152a6a6b71d86558c32b3b9c336b159cdae7efd6b8a116168'}
COUNTS={'train':2722,'valid':647}
SCHEMA='ChineseFrontend_SIMSv2_full_positions_v2'

def sha256(path):
 h=hashlib.sha256()
 with Path(path).open('rb')as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write_json(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def path_candidates(value):
 raw=os.path.expandvars(os.path.expanduser(str(value)));c=[Path(raw)]
 # AutoDL presents /root/autodl-fs aliases and /autodl-fs/data mounts.
 norm=raw.replace('\\','/')
 if norm.startswith('autodl-fs/'):
  suffix=norm[len('autodl-fs/'):];c += [Path('/root/autodl-fs')/suffix,Path('/autodl-fs')/suffix,Path('/autodl-fs/data')/suffix]
 for prefix in ['/root/autodl-fs/','/autodl-fs/data/','/autodl-fs/']:
  if norm.startswith(prefix):
   suffix=norm[len(prefix):];c += [Path('/root/autodl-fs')/suffix,Path('/autodl-fs')/suffix,Path('/autodl-fs/data')/suffix];break
 seen=set();out=[]
 for p in c:
  key=str(p)
  if key not in seen:seen.add(key);out.append(p)
 return out
def resolve_path(value,kind='file'):
 if value is None:raise FileNotFoundError('Missing explicit '+kind+' resource path')
 candidates=path_candidates(value)
 matches=[p for p in candidates if p.is_dir()if kind=='directory']if kind=='directory'else[p for p in candidates if p.is_file()]
 if not matches:raise FileNotFoundError('Resource missing; checked: '+repr([str(p)for p in candidates]))
 # Multiple aliases of the same real path are harmless. Different actual files
 # are verified against the same mandatory SHA by the caller.
 return matches[0].resolve()
def _storage():
 p=ROOT/'vendor/safe_storage.py'
 if not p.is_file():raise FileNotFoundError('Required unchanged vendor/safe_storage.py missing')
 spec=importlib.util.spec_from_file_location('frontend_safe_storage',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def load_metadata(path):
 storage=_storage()
 with Path(path).open('rb')as f:obj=storage.MetadataReader(f,Path(path)).load()
 return obj,storage

def _ids(value,storage):
 a=storage.values(value)
 return np.asarray([str(v)if np.asarray(v).ndim==0 else'$_$'.join(map(str,v))for v in a])
def _clean(x):return np.nan_to_num(np.asarray(x),nan=0.,posinf=0.,neginf=0.)
def _mask(row,L):
 """Declared prefix only if storage supports it; otherwise explicit support proxy."""
 support=np.any(row!=0,axis=-1);declared=np.arange(len(row))<int(L);tail=support&~declared
 if not support.any()and int(L)>0:return np.zeros(len(row),bool),'zero_signal_unavailable_proxy',0
 if tail.any():return support,'nonzero_support_proxy',int(tail.sum())
 return declared,'verified_right_padded_declared_prefix',0

def inspect_sources(data_path,description_dir):
 data=resolve_path(data_path);descs=resolve_path(description_dir,'directory');h=sha256(data)
 if h!=DATA_SHA256:raise ValueError('SIMSv2 original PKL SHA mismatch: '+h)
 obj,storage=load_metadata(data);splits={};bankpaths={}
 for part,N in COUNTS.items():
  if part not in obj:raise KeyError('Required split absent: '+part)
  d=obj[part];ids=_ids(d['id'],storage)
  if len(ids)!=N or len(set(ids))!=N:raise ValueError('Wrong count/duplicate ID: '+part)
  fields={k:storage.description(d[k])for k in ['audio','vision','text_bert','audio_lengths','vision_lengths','regression_labels','regression_labels_T','regression_labels_A','regression_labels_V']}
  if tuple(d['audio'].shape)!=(N,925,25)or tuple(d['vision'].shape)!=(N,232,177)or tuple(d['text_bert'].shape)!=(N,3,50):raise ValueError('Unexpected original SIMSv2 tensor schema')
  tokens=np.asarray(storage.values(d['text_bert']))
  if not np.isfinite(tokens).all()or not np.array_equal(tokens,np.floor(tokens)):raise ValueError('Nonintegral/nonfinite text_bert values')
  tokens=tokens.astype(np.int64);attention=tokens[:,1]
  if not np.isin(attention,[0,1]).all()or not np.isin(tokens[:,2],[0,1]).all()or np.any(tokens[:,0]<0):raise ValueError('Invalid BERT IDs/masks')
  if np.any(np.diff(attention,axis=1)>0):raise ValueError('Text attention is not right padded')
  last=attention.sum(1)-1
  if np.any(last<1)or np.any(tokens[:,0,0]!=101):raise ValueError('Expected nonempty original Chinese BERT input starting with CLS')
  missing_sep=tokens[np.arange(N),0,last]!=102
  language_audit={'terminal_SEP_missing_N':int(missing_sep.sum()),'terminal_SEP_missing_IDs':ids[missing_sep].tolist(),'token_policy':'Original text_bert IDs/masks retained byte-exact as int64; missing SEP is recorded, never repaired or replaced','visible_length_min':int(last.min()+1),'visible_length_max':int(last.max()+1)}
  y=np.asarray(storage.values(d['regression_labels']),dtype=np.float32).reshape(-1)
  labels=np.stack([np.asarray(storage.values(d['regression_labels_'+m]),dtype=np.float32).reshape(-1)for m in ['T','A','V']],1)
  if not np.isfinite(y).all()or not np.isfinite(labels).all():raise ValueError('Nonfinite official labels')
  dp=descs/(part+'.npz')
  if not dp.is_file():raise FileNotFoundError('Required pure GA/GV bank missing: '+str(dp))
  dh=sha256(dp)
  if dh!=DESC_SHA256[part]:raise ValueError('Description bank SHA mismatch: '+part+' '+dh)
  with np.load(dp,allow_pickle=False)as z:
   if not np.array_equal(ids,z['ids'].astype(str)):raise ValueError('Description IDs/order mismatch: '+part)
   if not np.array_equal(y,z['y'].astype(np.float32).reshape(-1)):raise ValueError('Original dataset and description target versions differ: '+part)
   if z['nodes'].shape!=(N,6,128)or z['availability'].shape!=(N,6):raise ValueError('Description schema mismatch')
   desc=z['nodes'][:,[4,5]].astype(np.float32);av=z['availability'][:,[4,5]].astype(bool)
   if not np.isfinite(desc).all():raise ValueError('Nonfinite GA/GV representation')
  lengths={}
  for m,maxL in [('audio',925),('vision',232)]:
   lens=np.asarray(storage.values(d[m+'_lengths'])).reshape(-1)
   if lens.shape!=(N,)or not np.isfinite(lens).all()or not np.array_equal(lens,np.floor(lens))or np.any(lens<0)or np.any(lens>maxL):raise ValueError('Malformed declared length '+part+'/'+m)
   lengths[m]=lens.astype(np.int64)
  rawtext=np.asarray(storage.values(d['raw_text'])).astype(str)if 'raw_text'in d else np.full(N,'')
  splits[part]={'id':ids,'text_bert':tokens,'y':y,'unimodal_y':labels,'description':desc,'description_available':av,'lengths':lengths,'source':d,'raw_text':rawtext,'schema':fields,'language_audit':language_audit}
  bankpaths[part]={'path':str(dp),'realpath':str(dp.resolve()),'SHA256':dh,'source_order':['T','A','V','GR','GA','GV'],'used_indices':[4,5],'GR_used':False}
 return data,obj,storage,splits,{'input_argument':str(data_path),'data_realpath':str(data),'data_SHA256':h,'description_argument':str(description_dir),'description_realpath':str(descs),'banks':bankpaths,'TEST_arrays_materialized':False,'TEST_labels_read':False}

class PreparedData:
 def __init__(self,path):
  self.path=Path(path);self.manifest=read_json(self.path/'manifest.json')
  if self.manifest.get('status')!='complete'or self.manifest.get('schema')!=SCHEMA:raise ValueError('Incomplete/wrong cache manifest')
 def dataset(self,split):
  if split not in COUNTS:raise ValueError('Only TRAIN/VALID allowed; TEST locked')
  return SIMSv2Dataset(self.path,split)
class SIMSv2Dataset(Dataset):
 def __init__(self,cache_dir,split):
  if split not in COUNTS:raise ValueError('TEST locked')
  self.path=Path(cache_dir);self.split=split;self.arrays={}
  self.manifest=read_json(self.path/'manifest.json')
  if self.manifest.get('schema')!=SCHEMA or self.manifest.get('status')!='complete':raise ValueError('Incomplete/wrong dataset cache schema')
  for k in ['audio','vision','audio_mask','vision_mask','text_bert','description','description_available','y','unimodal_y','ids','raw_text','audio_lengths','vision_lengths']:
   self.arrays[k]=np.load(self.path/split/(k+'.npy'),mmap_mode='r',allow_pickle=False)
  self.ids=self.arrays['ids'];self.y=self.arrays['y'];self.unimodal_y=self.arrays['unimodal_y'];self.N=int(self.y.shape[0])
  if self.N!=COUNTS[split]:raise ValueError('Cache count differs')
 def __len__(self):return self.N
 def __getitem__(self,i):
  t=self.arrays['text_bert'][i]
  out={'text_ids':torch.tensor(t[0],dtype=torch.long),'attention_mask':torch.tensor(t[1],dtype=torch.long),'token_type_ids':torch.tensor(t[2],dtype=torch.long),'text_content_mask':torch.tensor((t[1]>0)&~np.isin(t[0],[0,101,102]),dtype=torch.bool),'id':str(self.ids[i]),'raw_text':str(self.arrays['raw_text'][i]),'index':int(i)}
  for k in ['audio','vision','audio_mask','vision_mask','description','description_available','y','unimodal_y','audio_lengths','vision_lengths']:
   out[k]=torch.from_numpy(np.array(self.arrays[k][i],copy=True))
  return out

def collate_batch(items):
 if not items:raise ValueError('Empty batch')
 out={k:torch.stack([v[k]for v in items])for k in items[0]if isinstance(items[0][k],torch.Tensor)}
 out.update(ids=[v['id']for v in items],raw_text=[v['raw_text']for v in items],indices=torch.tensor([v['index']for v in items],dtype=torch.long))
 for m in ['audio','vision']:
  mask=out[m+'_mask'];positions=torch.arange(mask.shape[1]).expand_as(mask);last=int(torch.where(mask,positions+1,torch.zeros_like(positions)).max())
  # Keep at least one padded position to support empty-source masked operators.
  last=max(1,last);out[m]=out[m][:,:last].contiguous();out[m+'_mask']=mask[:,:last].contiguous()
 return out

def prepare_data(data_path,description_dir,cache_dir,expected_data_sha=DATA_SHA256):
 if expected_data_sha!=DATA_SHA256:raise ValueError('This registered experiment only accepts pinned original SIMSv2')
 data,obj,storage,splits,identity=inspect_sources(data_path,description_dir);code_pins={str(p.relative_to(ROOT)):sha256(p)for p in [Path(__file__).resolve(),ROOT/'vendor/safe_storage.py']};dest=Path(cache_dir)/('simsv2_'+DATA_SHA256[:12]+'_fullseq_v2')
 if (dest/'manifest.json').is_file():
  old=read_json(dest/'manifest.json')
  if old.get('schema')!=SCHEMA or old.get('status')!='complete'or old['identity']['data_SHA256']!=identity['data_SHA256']or old['identity']['banks']['train']['SHA256']!=DESC_SHA256['train']or old['identity']['banks']['valid']['SHA256']!=DESC_SHA256['valid']:raise ValueError('Existing cache contract differs')
  if old.get('preprocessing_code_SHA256')!=code_pins:raise ValueError('Preprocessing implementation changed; use a fresh cache_dir')
  for rel,h in old['cache_files_SHA256'].items():
   if sha256(dest/rel)!=h:raise ValueError('Cache file SHA mismatch '+rel)
  return PreparedData(dest)
 if dest.exists()and any(dest.iterdir()):raise FileExistsError('Partial cache preserved; inspect it or use a new cache_dir: '+str(dest))
 dest.mkdir(parents=True,exist_ok=True);start=time.perf_counter();norm={};mask_records={};masks={}
 # Masks are checked against actual storage for every TRAIN/VALID source row.
 for part,s in splits.items():
  masks[part]={};mask_records[part]={}
  for m in ['audio','vision']:
   a=storage.values(s['source'][m]);mask=np.zeros(a.shape[:2],bool);kinds={};tailtotal=insidezero=allzero=nonfinite=0
   for i in range(COUNTS[part]):
    original=np.asarray(a[i]);nonfinite+=int((~np.isfinite(original)).sum());row=_clean(original);mask[i],kind,tail=_mask(row,int(s['lengths'][m][i]));kinds[kind]=kinds.get(kind,0)+1;tailtotal+=tail;insidezero+=int((mask[i]&~np.any(row!=0,axis=1)).sum());allzero+=int(not np.any(row!=0))
   masks[part][m]=mask;mask_records[part][m]={'mode_counts':kinds,'tail_nonzero_positions':tailtotal,'zero_positions_retained_inside_declared_prefix':insidezero,'entire_zero_rows':allzero,'nonfinite_values_cleaned_to_zero':nonfinite,'valid_positions':int(mask.sum()),'meaning':'Declared prefix only after storage check; whole-clean-row zero plus length>0 becomes zero_signal_unavailable_proxy (mask false). Nonzero tail uses nonzero-support proxy. Neither proxy establishes physical media absence or label error.'}
 for m in ['audio','vision']:
  a=storage.values(splits['train']['source'][m]);mask=masks['train'][m];total=np.zeros(a.shape[-1],np.float64);squares=np.zeros_like(total);n=0
  for i in range(COUNTS['train']):
   x=_clean(a[i])[mask[i]].astype(np.float64,copy=False);total+=x.sum(0);squares+=np.square(x).sum(0);n+=len(x)
  if n==0:raise ValueError('No TRAIN source positions '+m)
  mean=total/n;var=np.maximum(squares/n-mean*mean,0.);std=np.maximum(np.sqrt(var),1e-5)
  if not np.isfinite(mean).all()or not np.isfinite(std).all():raise ValueError('Nonfinite TRAIN normalization '+m)
  norm[m]={'mean':mean.tolist(),'std':std.tolist(),'positions_N':n,'population_ddof':0,'std_floor':1e-5,'fit_split':'train','definition':'clean original valid-position population, not per-video mean statistics; standardization after raw-position cleaning, clip[-12,12], masked padding zero'}
 write_json(dest/'normalization.json',norm)
 for part,s in splits.items():
  folder=dest/part;folder.mkdir(parents=True,exist_ok=True)
  for k,v in [('ids',s['id']),('raw_text',s['raw_text']),('text_bert',s['text_bert']),('description',s['description']),('description_available',s['description_available']),('y',s['y']),('unimodal_y',s['unimodal_y']),('audio_lengths',s['lengths']['audio']),('vision_lengths',s['lengths']['vision'])]:np.save(folder/(k+'.npy'),v,allow_pickle=False)
  for m in ['audio','vision']:
   a=storage.values(s['source'][m]);mask=masks[part][m];mu=np.asarray(norm[m]['mean']);std=np.asarray(norm[m]['std']);out=np.lib.format.open_memmap(folder/(m+'.npy'),mode='w+',dtype=np.float32,shape=a.shape)
   for i in range(COUNTS[part]):out[i]=(np.clip((_clean(a[i])-mu)/std,-12,12)*mask[i,:,None]).astype(np.float32)
   out.flush();del out;np.save(folder/(m+'_mask.npy'),mask,allow_pickle=False)
 files={str(p.relative_to(dest)):sha256(p)for p in dest.rglob('*')if p.is_file()}
 manifest={'schema':SCHEMA,'status':'complete','identity':identity,'N':COUNTS,'preprocessing_code_SHA256':code_pins,'language_audit':{p:s['language_audit']for p,s in splits.items()},'source_shapes':{p:{m:list(s['source'][m].shape)for m in ['audio','vision','text_bert']}for p,s in splits.items()},'ID_and_description_y_alignment':'exact full array equality for TRAIN and VALID; original official global labels float32; no other dataset labels','normalization':'TRAIN-only raw valid-position population; float64 moments, clean NaN/Inf0, std>=1e-5, clip[-12,12], float32 cache','normalization_file':'normalization.json','mask_audit':mask_records,'cache_files_SHA256':files,'elapsed_seconds':time.perf_counter()-start,'GR_used':False,'TEST_arrays_materialized':False,'TEST_labels_read':False,'zero_signal_policy':'All-zero cleaned A/V rows with positive declared length have mask all false, excluded from TRAIN moments; samples and independently available GA/GV remain. Numeric availability proxy, not real media absence or wrong sentiment label.','backend':'restricted MetadataReader plus read-only source memmaps; only normalized TRAIN/VALID caches materialized'}
 write_json(dest/'manifest.json',manifest);return PreparedData(dest)

def build_dataloaders(store,batch_size=32,num_workers=0,seed=2026):
 gen=torch.Generator();gen.manual_seed(int(seed))
 return(DataLoader(store.dataset('train'),batch_size=batch_size,shuffle=True,num_workers=num_workers,collate_fn=collate_batch,generator=gen,pin_memory=torch.cuda.is_available()),DataLoader(store.dataset('valid'),batch_size=batch_size,shuffle=False,num_workers=num_workers,collate_fn=collate_batch,pin_memory=torch.cuda.is_available()))


