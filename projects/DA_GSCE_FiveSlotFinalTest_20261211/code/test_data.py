"""TEST adapter: original sequences + frozen TRAIN moments + pure GA/GV.
MetadataReader supplies opaque proxies; target arrays are never materialized here.
Only score_targets() may materialize the test regression target, after predictions.
"""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from ft_support import setup,read,require
setup()
from dataio import _clean,_mask,_ids,load_metadata,collate_batch,PreparedData
from profile_data import ProfileDataset
from profiles import get_profile
FEATURE_FIELDS=('id','text_bert','audio','vision','audio_lengths','vision_lengths')

def valid_dataset(ds,cache):
 m=read(Path(cache)/'manifest.json')
 return PreparedData(cache).dataset('valid')if m['schema']=='ChineseFrontend_SIMSv2_full_positions_v2'else ProfileDataset(cache,'valid',ds)

class TestFeatures(Dataset):
 def __init__(self,ds,assets,expected):
  self.profile=get_profile(ds);self.N=int(expected['TEST_N']);self.norm=read(assets['normalization'])
  obj,storage=load_metadata(assets['raw'])
  require('test'in obj,'Original PKL lacks test split');d=obj['test']
  # Keep only declared inference fields. Neither a target proxy nor its values
  # are retained by this Dataset; metadata byte payload != materialized targets.
  require(all(k in d for k in FEATURE_FIELDS),'Missing original TEST input field')
  self.fields={k:d[k]for k in FEATURE_FIELDS};del d,obj
  self.arrays={k:storage.values(v)for k,v in self.fields.items()if k!='id'}
  self.ids=_ids(self.fields['id'],storage)
  require(len(self.ids)==self.N and len(set(self.ids))==self.N,'Wrong TEST count/duplicate IDs')
  p=self.profile
  for k,L,D in [('audio',p['audio_length'],p['audio_dim']),('vision',p['vision_length'],p['vision_dim'])]:require(tuple(self.arrays[k].shape)==(self.N,L,D),'Raw TEST source shape differs '+k)
  t=np.asarray(self.arrays['text_bert']);require(t.shape==(self.N,3,p['text_length']),'Original TEST text_bert shape differs')
  require(np.isfinite(t).all()and np.array_equal(t,np.floor(t)),'Invalid TEST token integers')
  self.text=t.astype(np.int64)
  require(np.isin(self.text[:,1],[0,1]).all()and np.isin(self.text[:,2],[0,1]).all(),'Invalid TEST attention/type mask')
  require(not np.any(np.diff(self.text[:,1],axis=1)>0),'TEST token mask not right padded')
  require(np.all(self.text[:,0]>=0)and np.all(self.text[:,0]<p['bert_vocab_size']),'TEST vocabulary mismatch')
  with np.load(assets['bank'],allow_pickle=False)as z:
   require(set(z.files)=={'nodes','availability','ids','index'},'TEST bank contains non-input fields')
   require(np.array_equal(self.ids,z['ids'].astype(str)),'Raw/description TEST ID or order mismatch')
   self.desc=z['nodes'][:,[4,5]].astype(np.float32);self.available=z['availability'][:,[4,5]].astype(bool)
  require(np.isfinite(self.desc).all(),'Nonfinite TEST descriptions')
  for k in ['audio','vision']:
   mu=np.asarray(self.norm[k]['mean']);sd=np.asarray(self.norm[k]['std']);require(len(mu)==self.arrays[k].shape[-1]and np.all(sd>=1e-5),'TRAIN normalization shape/floor')
  self.target_arrays_materialized=False
 def __len__(self):return self.N
 def __getitem__(self,i):
  t=self.text[i];out={'id':str(self.ids[i]),'index':int(i),'raw_text':'','text_ids':torch.tensor(t[0],dtype=torch.long),'attention_mask':torch.tensor(t[1],dtype=torch.long),'token_type_ids':torch.tensor(t[2],dtype=torch.long),'text_content_mask':torch.tensor((t[1]>0)&~np.isin(t[0],[0,101,102]),dtype=torch.bool),'description':torch.from_numpy(self.desc[i].copy()),'description_available':torch.from_numpy(self.available[i].copy())}
  for k in ['audio','vision']:
   a=_clean(self.arrays[k][i]);rawL=np.asarray(self.arrays[k+'_lengths']).reshape(-1)[i]
   require(np.isfinite(rawL)and rawL==np.floor(rawL)and 0<=rawL<=len(a),'Invalid TEST declared length '+k)
   mask,mode,tail=_mask(a,int(rawL));mu=np.asarray(self.norm[k]['mean']);sd=np.asarray(self.norm[k]['std'])
   normalized=(np.clip((a-mu)/sd,-12,12)*mask[:,None]).astype(np.float32)
   out[k]=torch.from_numpy(normalized);out[k+'_mask']=torch.from_numpy(mask.copy())
  require(not any('label'in k or k in ('y','unimodal_y')for k in out),'Target entered TEST item')
  return out

def score_targets(ds,assets,expected,authorize=False):
 require(authorize,'Explicit final scoring authorization is required')
 obj,storage=load_metadata(assets['raw']);d=obj['test'];ids=_ids(d['id'],storage)
 y=np.asarray(storage.values(d['regression_labels']),np.float32).reshape(-1)
 require(len(ids)==expected['TEST_N']and y.shape==(expected['TEST_N'],),'TEST target shape mismatch')
 require(np.isfinite(y).all()and np.max(abs(y))<=get_profile(ds)['scale']+1e-5,'Invalid official TEST targets')
 return ids,y

def valid_transform_check(ds,assets):
 """Real VALID-only equivalence QA of the new sequence normalization path."""
 cached=valid_dataset(ds,assets['cache']);obj,storage=load_metadata(assets['raw']);source=obj['valid']
 converted=TestFeatures.__new__(TestFeatures);converted.profile=get_profile(ds);converted.N=len(cached);converted.norm=read(assets['normalization']);converted.fields={k:source[k]for k in FEATURE_FIELDS}
 converted.arrays={k:storage.values(v)for k,v in converted.fields.items()if k!='id'};converted.ids=_ids(converted.fields['id'],storage);converted.text=np.asarray(converted.arrays['text_bert']).astype(np.int64)
 converted.desc=np.asarray(cached.arrays['description']);converted.available=np.asarray(cached.arrays['description_available']);converted.target_arrays_materialized=False
 indices=sorted(set([0,1,len(cached)-2,len(cached)-1]));keys=['text_ids','attention_mask','token_type_ids','text_content_mask','audio','audio_mask','vision','vision_mask','description','description_available'];checks=[]
 for i in indices:
  a=converted[i];b=cached[i];require(a['id']==b['id'],'VALID converter ID mismatch')
  for k in keys:require(torch.equal(a[k],b[k]),'New TEST transformation differs from original VALID cache: '+ds+'/'+str(i)+'/'+k)
  checks.append(dict(index=i,id=a['id'],all_ten_input_fields_exact=True))
 return dict(status='passed',split='VALID_only',normalization_refit=False,TEST_input_values_read=False,checks=checks)
