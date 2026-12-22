"""Profile adapter, preserving SIMSv2's accepted dataio bytes and numbers."""
import json,time
from pathlib import Path
import numpy as np,torch
from torch.utils.data import Dataset
import dataio
from dataio import resolve_path,sha256,read_json,write_json,collate_batch,_clean,_mask
from profiles import get_profile
ROOT=Path(__file__).resolve().parents[1]
SCHEMA='CompleteModel_full_raw_TRAIN_VALID_v1'

def inspect_profile_sources(dataset,data_path,description_dir):
 p=get_profile(dataset);ds=p['dataset']
 if ds=='CH_SIMSV2':
  data,obj,storage,splits,identity=dataio.inspect_sources(data_path,description_dir)
  return p,data,storage,splits,identity
 data=resolve_path(data_path);descs=resolve_path(description_dir,'directory');h=sha256(data)
 if h!=p['raw_SHA256']:raise ValueError(ds+' raw PKL SHA differs: '+h)
 obj,storage=dataio.load_metadata(data);splits={};banks={}
 for part,N in [('train',p['TRAIN_N']),('valid',p['VALID_N'])]:
  d=obj[part];ids=dataio._ids(d['id'],storage)
  if len(ids)!=N or len(set(ids))!=N:raise ValueError(ds+' wrong count/duplicate ID '+part)
  for mod,length,dim in [('audio',p['audio_length'],p['audio_dim']),('vision',p['vision_length'],p['vision_dim'])]:
   if tuple(d[mod].shape)!=(N,length,dim):raise ValueError(ds+' source shape differs: '+mod)
  t=np.asarray(storage.values(d['text_bert']))
  if t.shape!=(N,3,p['text_length'])or not np.isfinite(t).all()or not np.array_equal(t,np.floor(t)):raise ValueError('Malformed original text_bert '+ds+'/'+part)
  t=t.astype(np.int64);mask=t[:,1];last=mask.sum(1)-1
  if not np.isin(mask,[0,1]).all()or not np.isin(t[:,2],[0,1]).all()or np.any(np.diff(mask,axis=1)>0)or np.any(last<1)or np.any(t[:,0,0]!=101)or np.any(t[:,0]<0)or np.any(t[:,0]>=p['bert_vocab_size']):raise ValueError('Invalid BERT IDs/masks '+ds+'/'+part)
  absent=t[np.arange(N),0,last]!=102;language={'terminal_SEP_missing_N':int(absent.sum()),'terminal_SEP_missing_IDs':ids[absent].tolist(),'token_policy':'retain original text_bert values exactly as integer tokens; do not add SEP or retokenize','visible_length_min':int(last.min()+1),'visible_length_max':int(last.max()+1)}
  y=np.asarray(storage.values(d['regression_labels']),np.float32).reshape(-1)
  if y.shape!=(N,)or not np.isfinite(y).all()or np.max(abs(y))>p['scale']+1e-5:raise ValueError('Malformed official global labels')
  available_labels=[k for k in ['T','A','V']if'regression_labels_'+k in d]
  if p['unimodal_labels_expected']and len(available_labels)!=3:raise KeyError('Missing expected independent labels '+ds)
  uni=np.stack([np.asarray(storage.values(d['regression_labels_'+m]),np.float32).reshape(-1)for m in ['T','A','V']],1)if len(available_labels)==3 else None
  if uni is not None and(uni.shape!=(N,3)or not np.isfinite(uni).all()):raise ValueError('Malformed independent labels')
  dp=descs/(part+'.npz')
  if not dp.is_file():raise FileNotFoundError('Missing pure GA/GV '+str(dp))
  dh=sha256(dp)
  if dh!=p['description_SHA256'][part]:raise ValueError(ds+' description SHA differs: '+part)
  with np.load(dp,allow_pickle=False)as z:
   if not np.array_equal(ids,z['ids'].astype(str))or not np.array_equal(y,z['y'].astype(np.float32).reshape(-1)):raise ValueError(ds+' description ID/order/target-version mismatch '+part)
   if z['nodes'].shape!=(N,6,128)or z['availability'].shape!=(N,6):raise ValueError('Invalid six-source description bank')
   desc=z['nodes'][:,[4,5]].astype(np.float32);av=z['availability'][:,[4,5]].astype(bool)
   if not np.isfinite(desc).all():raise ValueError('Nonfinite description')
  lens={}
  for m,L in [('audio',p['audio_length']),('vision',p['vision_length'])]:
   a=np.asarray(storage.values(d[m+'_lengths'])).reshape(-1)
   if a.shape!=(N,)or not np.isfinite(a).all()or not np.array_equal(a,np.floor(a))or np.any(a<0)or np.any(a>L):raise ValueError('Invalid numeric source length')
   lens[m]=a.astype(np.int64)
  raw=np.asarray(storage.values(d['raw_text'])).astype(str)if'raw_text'in d else np.full(N,'')
  splits[part]={'id':ids,'text_bert':t,'y':y,'unimodal_y':uni,'description':desc,'description_available':av,'lengths':lens,'source':d,'raw_text':raw,'language_audit':language,'labels_available':['global']+available_labels}
  banks[part]={'path':str(dp),'realpath':str(dp.resolve()),'SHA256':dh,'source_order':['T','A','V','GR','GA','GV'],'used_indices':[4,5],'GR_used':False}
 return p,data,storage,splits,{'input_argument':str(data_path),'data_realpath':str(data),'data_SHA256':h,'description_realpath':str(descs),'banks':banks,'TEST_arrays_materialized':False,'TEST_labels_read':False}

class ProfileStore:
 def __init__(self,path,profile):
  self.path=Path(path);self.profile=profile;self.manifest=read_json(self.path/'manifest.json')
  if self.manifest.get('schema')!=SCHEMA or self.manifest.get('status')!='complete'or self.manifest['dataset']!=profile['dataset']:raise ValueError('Invalid profile cache')
 def dataset(self,split):return ProfileDataset(self.path,split,self.profile['dataset'])
class ProfileDataset(Dataset):
 def __init__(self,path,split,dataset=None):
  if split not in ['train','valid']:raise ValueError('Only TRAIN/VALID; TEST locked')
  self.path=Path(path);self.split=split;self.manifest=read_json(self.path/'manifest.json');self.profile=get_profile(self.manifest['dataset'])
  if self.manifest.get('schema')!=SCHEMA or self.manifest.get('status')!='complete'or(dataset is not None and self.profile['dataset']!=dataset):raise ValueError('Cache schema/dataset mismatch')
  keys=['audio','vision','audio_mask','vision_mask','text_bert','description','description_available','y','ids','raw_text','audio_lengths','vision_lengths']
  if self.manifest['labels_available']==['global','T','A','V']:keys+=['unimodal_y']
  self.arrays={k:np.load(self.path/split/(k+'.npy'),mmap_mode='r',allow_pickle=False)for k in keys};self.ids=self.arrays['ids'];self.y=self.arrays['y'];self.N=len(self.y)
  if self.N!=self.profile['TRAIN_N'if split=='train'else'VALID_N']:raise ValueError('Cache count mismatch')
 def __len__(self):return self.N
 def __getitem__(self,i):
  t=self.arrays['text_bert'][i];out={'text_ids':torch.tensor(t[0],dtype=torch.long),'attention_mask':torch.tensor(t[1],dtype=torch.long),'token_type_ids':torch.tensor(t[2],dtype=torch.long),'text_content_mask':torch.tensor((t[1]>0)&~np.isin(t[0],[0,101,102]),dtype=torch.bool),'id':str(self.ids[i]),'raw_text':str(self.arrays['raw_text'][i]),'index':int(i)}
  for k in self.arrays:
   if k not in ['ids','raw_text','text_bert']:out[k]=torch.from_numpy(np.array(self.arrays[k][i],copy=True))
  return out

def prepare_profile_data(dataset,data_path,description_dir,cache_dir):
 profile=get_profile(dataset)
 if profile['dataset']=='CH_SIMSV2':
  store=dataio.prepare_data(data_path,description_dir,cache_dir);store.profile=profile;return store
 p,data,storage,splits,identity=inspect_profile_sources(dataset,data_path,description_dir);ds=p['dataset'];dest=Path(cache_dir)/(ds.lower()+'_'+p['raw_SHA256'][:12]+'_fullseq_v1')
 codepins={str(f.relative_to(ROOT)):sha256(f)for f in [Path(__file__).resolve(),ROOT/'code/profiles.py',ROOT/'code/dataio.py',ROOT/'vendor/safe_storage.py']}
 if(dest/'manifest.json').is_file():
  m=read_json(dest/'manifest.json')
  if m.get('schema')!=SCHEMA or m.get('status')!='complete'or m.get('preprocessing_code_SHA256')!=codepins or m['identity']['data_SHA256']!=identity['data_SHA256']:raise ValueError('Existing profile cache implementation/identity differs')
  for rel,h in m['cache_files_SHA256'].items():
   if sha256(dest/rel)!=h:raise ValueError('Cached file changed '+rel)
  return ProfileStore(dest,p)
 if dest.exists()and any(dest.iterdir()):raise FileExistsError('Partial cache preserved, use a new cache_dir: '+str(dest))
 dest.mkdir(parents=True,exist_ok=True);started=time.perf_counter();masks={};audit={};norm={}
 for part,s in splits.items():
  masks[part]={};audit[part]={}
  for mod in ['audio','vision']:
   a=storage.values(s['source'][mod]);mask=np.zeros(a.shape[:2],bool);modes={};tail=zero_inside=nonfinite=0;zero_ids=[]
   for i in range(len(s['id'])):
    original=np.asarray(a[i]);nonfinite+=int((~np.isfinite(original)).sum());row=_clean(original);mask[i],mode,t=_mask(row,int(s['lengths'][mod][i]));modes[mode]=modes.get(mode,0)+1;tail+=t;zero_inside+=int((mask[i]&~np.any(row!=0,axis=1)).sum())
    if mode=='zero_signal_unavailable_proxy':zero_ids.append(str(s['id'][i]))
   masks[part][mod]=mask;audit[part][mod]={'mode_counts':modes,'tail_nonzero_positions':tail,'valid_positions':int(mask.sum()),'zero_signal_unavailable_N':len(zero_ids),'zero_signal_unavailable_IDs':zero_ids,'zero_positions_retained_inside_nonempty_source':zero_inside,'nonfinite_values_cleaned_to_zero':nonfinite,'meaning':'whole-zero is numeric unavailability proxy, not physical media absence/label error; prefix only when storage-compatible, otherwise nonzero-support proxy preserves nonzero tail'}
 for mod in ['audio','vision']:
  a=storage.values(splits['train']['source'][mod]);n=0;total=np.zeros(a.shape[-1],np.float64);ss=np.zeros_like(total)
  for i in range(p['TRAIN_N']):
   v=_clean(a[i])[masks['train'][mod][i]].astype(np.float64,copy=False);total+=v.sum(0);ss+=np.square(v).sum(0);n+=len(v)
  if not n:raise ValueError('No valid TRAIN positions '+mod)
  mu=total/n;std=np.maximum(np.sqrt(np.maximum(ss/n-mu*mu,0)),1e-5)
  if not np.isfinite(mu).all()or not np.isfinite(std).all():raise ValueError('Nonfinite TRAIN moments')
  norm[mod]={'mean':mu.tolist(),'std':std.tolist(),'positions_N':n,'population_ddof':0,'std_floor':1e-5,'fit_split':'train'}
 write_json(dest/'normalization.json',norm)
 for part,s in splits.items():
  folder=dest/part;folder.mkdir(parents=True,exist_ok=True)
  arrays={k:s[k]for k in ['text_bert','description','description_available','y','raw_text']};arrays.update(ids=s['id'],audio_lengths=s['lengths']['audio'],vision_lengths=s['lengths']['vision'])
  if s['unimodal_y']is not None:arrays['unimodal_y']=s['unimodal_y']
  for key,v in arrays.items():np.save(folder/(key+'.npy'),v,allow_pickle=False)
  for mod in ['audio','vision']:
   a=storage.values(s['source'][mod]);mu=np.asarray(norm[mod]['mean']);std=np.asarray(norm[mod]['std']);out=np.lib.format.open_memmap(folder/(mod+'.npy'),mode='w+',dtype=np.float32,shape=a.shape)
   for i in range(len(s['id'])):out[i]=(np.clip((_clean(a[i])-mu)/std,-12,12)*masks[part][mod][i,:,None]).astype(np.float32)
   out.flush();del out;np.save(folder/(mod+'_mask.npy'),masks[part][mod],allow_pickle=False)
 labels=splits['train']['labels_available'];assert splits['valid']['labels_available']==labels
 m={'status':'complete','schema':SCHEMA,'dataset':ds,'profile':p,'identity':identity,'N':{'train':p['TRAIN_N'],'valid':p['VALID_N']},'labels_available':labels,'unimodal_label_evaluation':'available for audit only'if len(labels)==4 else'blocked: original MOSI PKL contains no T/A/V labels; global training unaffected','mask_audit':audit,'language_audit':{part:s['language_audit']for part,s in splits.items()},'preprocessing_code_SHA256':codepins,'normalization':'same rule as accepted S2: TRAIN valid raw positions, float64 population moments, std>=1e-5, clean0 then standardize then clip12, masked padding0, float32 memmap','no_temporal_compression':True,'GR_used':False,'TEST_arrays_materialized':False,'TEST_labels_read':False,'elapsed_seconds':time.perf_counter()-started,'cache_files_SHA256':{str(f.relative_to(dest)):sha256(f)for f in dest.rglob('*')if f.is_file()}}
 write_json(dest/'manifest.json',m);return ProfileStore(dest,p)
