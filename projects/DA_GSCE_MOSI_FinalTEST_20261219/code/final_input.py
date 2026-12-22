"""MOSI inference fields only; reuse frozen TRAIN preprocessing and pure GA/GV.
The only TEST target materialization is the explicit score_targets_after_seal().
"""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from dataio import load_metadata,_clean,_mask,_ids
FIELDS=('id','text_bert','audio','vision','audio_lengths','vision_lengths')
def need(v,m):
 if not v:raise ValueError(m)
def read(p):
 import json
 return json.loads(Path(p).read_text(encoding='utf-8-sig'))
class InferenceFeatures(Dataset):
 def __init__(self,assets,split,description=None,available=None):
  self.split=split;self.norm=read(assets['normalization'])
  need(all(self.norm[k]['fit_split']=='train'for k in ('audio','vision')),'Need frozen TRAIN moments')
  obj,storage=load_metadata(assets['raw']);d=obj[split]
  need(all(k in d for k in FIELDS),'Missing source inference field')
  fields={k:d[k]for k in FIELDS};del d,obj
  self.ids=_ids(fields['id'],storage)
  self.a={k:storage.values(v)for k,v in fields.items()if k!='id'}
  self.N=len(self.ids);need(self.N==(686 if split=='test'else 229),'Wrong split count')
  need(len(set(self.ids))==self.N,'Duplicate IDs')
  need(self.a['audio'].shape==(self.N,375,5)and self.a['vision'].shape==(self.N,500,20),'MOSI source shapes differ')
  t=np.asarray(self.a['text_bert'])
  need(t.shape==(self.N,3,50)and np.isfinite(t).all()and np.array_equal(t,np.floor(t)),'Invalid token inputs')
  self.text=t.astype(np.int64)
  need(np.isin(self.text[:,1],[0,1]).all()and np.isin(self.text[:,2],[0,1]).all(),'Invalid attention/type mask')
  need(not np.any(np.diff(self.text[:,1],axis=1)>0),'Token attention not right padded')
  need(np.all(self.text[:,0]>=0)and np.all(self.text[:,0]<30522),'Vocabulary mismatch')
  if split=='test':
   need(description is None and available is None,'TEST descriptions must use registered bank')
   with np.load(assets['bank'],allow_pickle=False)as z:
    need(set(z.files)=={'nodes','availability','ids','index'},'Bank contains unexpected fields')
    need(z['nodes'].shape==(686,6,128)and z['availability'].shape==(686,6),'Bank shape differs')
    need(np.array_equal(self.ids,z['ids'].astype(str)),'Raw/bank TEST ID order differs')
    need(np.array_equal(z['index'],np.arange(686)),'Bank index differs')
    self.description=z['nodes'][:,[4,5]].astype(np.float32);self.available=z['availability'][:,[4,5]].astype(bool)
  else:
   self.description=np.asarray(description,np.float32);self.available=np.asarray(available,bool)
  need(self.description.shape==(self.N,2,128)and self.available.shape==(self.N,2),'Description shape differs')
  need(np.isfinite(self.description).all(),'Nonfinite descriptions')
  self.labels_materialized=False
 def __len__(self):return self.N
 def __getitem__(self,i):
  t=self.text[i]
  out=dict(id=str(self.ids[i]),index=i,raw_text='',text_ids=torch.tensor(t[0],dtype=torch.long),attention_mask=torch.tensor(t[1],dtype=torch.long),token_type_ids=torch.tensor(t[2],dtype=torch.long),text_content_mask=torch.tensor((t[1]>0)&~np.isin(t[0],[0,101,102]),dtype=torch.bool),description=torch.from_numpy(self.description[i].copy()),description_available=torch.from_numpy(self.available[i].copy()))
  for k in ('audio','vision'):
   a=_clean(self.a[k][i]);length=np.asarray(self.a[k+'_lengths']).reshape(-1)[i]
   need(np.isfinite(length)and length==np.floor(length)and 0<=length<=len(a),'Invalid length '+k)
   mask,_,_=_mask(a,int(length));mu=np.asarray(self.norm[k]['mean']);sd=np.asarray(self.norm[k]['std'])
   need(len(mu)==a.shape[-1]and np.all(sd>=1e-5),'Invalid frozen norm')
   out[k]=torch.from_numpy((np.clip((a-mu)/sd,-12,12)*mask[:,None]).astype(np.float32))
   out[k+'_mask']=torch.from_numpy(mask.copy())
  need(not any(k in ('y','unimodal_y')or'label'in k for k in out),'Label entered input')
  return out
def full_valid_transform_check(assets,cache):
 from data_cache import CachedDataset
 ds=CachedDataset(cache,'valid','MOSI')
 raw=InferenceFeatures(assets,'valid',ds.a['description'],ds.a['description_available'])
 keys=('text_ids','attention_mask','token_type_ids','text_content_mask','audio','audio_mask','vision','vision_mask','description','description_available')
 for i in range(229):
  a,b=ds[i],raw[i];need(a['id']==b['id'],'VALID raw/cache ID differs')
  for k in keys:need(torch.equal(a[k],b[k]),'VALID raw/cache inputs differ: '+str(i)+'/'+k)
 return dict(status='passed',N=229,all_ten_fields_exact=True,TEST_inputs_used=False,TRAIN_moments_refit=False)
def score_targets_after_seal(assets,registration,sealed):
 need(sealed.get('all_six_predictions_sealed')is True and sealed.get('registration_SHA256')==registration,'Need sealed six predictions before targets')
 obj,storage=load_metadata(assets['raw']);d=obj['test'];ids=_ids(d['id'],storage)
 y=np.asarray(storage.values(d['regression_labels']),np.float32).reshape(-1)
 need(len(ids)==686 and y.shape==(686,)and np.isfinite(y).all()and np.max(abs(y))<=3.+1e-5,'Invalid official TEST labels')
 return ids,y
