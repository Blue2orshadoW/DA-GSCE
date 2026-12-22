"""Read only existing pinned TRAIN/VALID memmaps. No TEST dataset constructor."""
from pathlib import Path
import numpy as np,torch
from torch.utils.data import Dataset
from common import ROOT,read,sha
from profiles import get_profile
from dataio import collate_batch
class CachedDataset(Dataset):
 def __init__(self,folder,split,dataset):
  if split not in ('train','valid'):raise ValueError('TEST remains locked')
  self.root=Path(folder);self.profile=get_profile(dataset);self.split=split
  keys=('text_bert','description','description_available','audio','vision','audio_mask','vision_mask','y','ids','raw_text')
  self.a={k:np.load(self.root/split/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in keys}
  self.N=len(self.a['y']);assert self.N==self.profile['TRAIN_N' if split=='train' else 'VALID_N']
  if len(set(map(str,self.a['ids'])))!=self.N:raise ValueError('Duplicate ID')
 def __len__(self):return self.N
 def __getitem__(self,i):
  t=self.a['text_bert'][i];b={'id':str(self.a['ids'][i]),'raw_text':str(self.a['raw_text'][i]),'index':int(i),'text_ids':torch.tensor(t[0],dtype=torch.long),'attention_mask':torch.tensor(t[1],dtype=torch.long),'token_type_ids':torch.tensor(t[2],dtype=torch.long),'text_content_mask':torch.tensor((t[1]>0)&~np.isin(t[0],[0,101,102]),dtype=torch.bool)}
  for k in ('description','description_available','audio','vision','audio_mask','vision_mask','y'):b[k]=torch.from_numpy(np.array(self.a[k][i],copy=True))
  return b
def audit_cache(folder,dataset,check_files=True):
 p=Path(folder).resolve();m=read(p/'manifest.json');pr=get_profile(dataset)
 expected='ChineseFrontend_SIMSv2_full_positions_v2' if dataset=='CH_SIMSV2' else 'CompleteModel_full_raw_TRAIN_VALID_v1'
 if m.get('schema')!=expected or m.get('status')!='complete':raise ValueError('Not an accepted full-sequence cache')
 if m['identity']['data_SHA256']!=pr['raw_SHA256']:raise ValueError('Original PKL identity differs')
 for split in ('train','valid'):
  if m['identity']['banks'][split]['SHA256']!=pr['description_SHA256'][split]:raise ValueError('GA/GV bank version differs')
 if m.get('TEST_arrays_materialized') or m.get('TEST_labels_read') or m.get('GR_used'):raise ValueError('Input scope differs')
 for rel,h in m['preprocessing_code_SHA256'].items():
  rel=rel.replace('\\','/');f=ROOT/'original'/rel
  if not f.is_file() or sha(f)!=h:raise ValueError('Cache preprocessing implementation differs: '+rel)
 if check_files:
  for rel,h in m['cache_files_SHA256'].items():
   f=p/rel.replace('\\','/')
   if not f.is_file() or sha(f)!=h:raise ValueError('Cached input changed: '+rel)
 sizes={}
 for split in ('train','valid'):
  d=CachedDataset(p,split,dataset);sizes[split]=len(d)
  for i in (0,len(d)-1):
   b=d[i]
   if b['description'].shape!=(2,128):raise ValueError('Not independent GA/GV128')
   if not all(bool(torch.isfinite(b[k]).all()) for k in ('description','audio','vision','y')):raise ValueError('Nonfinite cached input')
 return {'path':str(p),'manifest_SHA256':sha(p/'manifest.json'),'schema':expected,'N':sizes,'all_input_files_SHA_checked':check_files,'raw_SHA256':pr['raw_SHA256'],'description_SHA256':pr['description_SHA256'],'TEST_used':False}
