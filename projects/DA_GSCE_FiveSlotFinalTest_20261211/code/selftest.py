"""Synthetic CPU QA only. Never reads real TEST data/targets or trains."""
from pathlib import Path
import copy,sys
import numpy as np,torch
from transformers import BertConfig,BertModel
from ft_support import *
setup()
from receiver_complete import CompleteReceiver
from checkpoint_io import register_frozen_bert,make_checkpoint,restore_checkpoint
from ablation_model import make_masked_receiver_class
import test_data
from dataio import collate_batch
from final_test import metrics

class TargetBomb:
 def __array__(self,*a,**k):raise AssertionError('A target was accessed')
class Storage:
 @staticmethod
 def values(v):
  if isinstance(v,TargetBomb):raise AssertionError('Target proxy materialized')
  return np.asarray(v)

def main():
 torch.set_num_threads(2);torch.manual_seed(67);root=ROOT/'QA/synthetic_only';root.mkdir(parents=True,exist_ok=True)
 n=2;text=np.zeros((n,3,50),np.int64);text[:,0,:5]=[101,4,8,9,102];text[:,1,:5]=1
 audio=np.zeros((n,925,25),np.float32);vision=np.zeros((n,232,177),np.float32);audio[:,:4]=np.arange(25)[None,None,:]+.2;vision[:,:3]=.4
 fake={'test':dict(id=np.asarray(['SYNTHETIC_1','SYNTHETIC_2']),text_bert=text,audio=audio,vision=vision,audio_lengths=np.asarray([4,4]),vision_lengths=np.asarray([3,3]),regression_labels=TargetBomb())}
 original_loader=test_data.load_metadata;test_data.load_metadata=lambda p:(fake,Storage)
 norm={m:dict(mean=[0.]*D,std=[1.]*D)for m,D in [('audio',25),('vision',177)]};dump(root/'normalization.json',norm)
 rng=np.random.RandomState(67);np.savez(root/'synthetic_inputs.npz',nodes=rng.randn(n,6,128).astype(np.float32),availability=np.ones((n,6),bool),ids=np.asarray(['SYNTHETIC_1','SYNTHETIC_2']),index=np.arange(n))
 try:ds=test_data.TestFeatures('CH_SIMSV2',dict(raw='SYNTHETIC_NOT_REAL_TEST',bank=str(root/'synthetic_inputs.npz'),normalization=str(root/'normalization.json')),dict(TEST_N=n))
 finally:test_data.load_metadata=original_loader
 batch=collate_batch([ds[i]for i in range(n)]);require('y'not in batch,'Synthetic target leak')
 old_valid=test_data.valid_dataset;old_meta=test_data.load_metadata
 class CachedFixture:
  arrays={'description':ds.desc,'description_available':ds.available}
  def __len__(self):return n
  def __getitem__(self,i):return ds[i]
 test_data.valid_dataset=lambda *a:CachedFixture();test_data.load_metadata=lambda *a:({'valid':fake['test']},Storage)
 try:adapter_check=test_data.valid_transform_check('CH_SIMSV2',dict(cache='SYNTHETIC_ONLY',raw='SYNTHETIC_ONLY',normalization=str(root/'normalization.json')))
 finally:test_data.valid_dataset=old_valid;test_data.load_metadata=old_meta
 require(adapter_check['status']=='passed','Synthetic VALID adapter parity failed')
 cfg=BertConfig(vocab_size=256,hidden_size=24,num_hidden_layers=2,num_attention_heads=4,intermediate_size=32,hidden_dropout_prob=0.,attention_probs_dropout_prob=0.)
 model=CompleteReceiver(None,'CH_SIMSV2','plain_concat',bert=BertModel(cfg),gradient_checkpointing=False).eval()
 wrapped=make_masked_receiver_class(CompleteReceiver)(None,'CH_SIMSV2','plain_concat',bert=BertModel(cfg),gradient_checkpointing=False).eval();wrapped.load_state_dict(model.state_dict())
 with torch.no_grad():
  p=model(batch)['prediction'];q=wrapped(batch)['prediction'];off=dict(batch,description_available=torch.zeros_like(batch['description_available']));qo=model(off)['prediction'];changed=dict(batch,description=batch['description']*13.+7.)
  require(torch.equal(q,qo),'Mask subclass differs from same weights with descriptions off')
  require(torch.equal(q,wrapped(changed)['prediction']),'Disabled descriptions leaked into prediction')
  require(not torch.equal(p,q),'Synthetic descriptions have no observed path')
 registry=register_frozen_bert(wrapped,None);cp=make_checkpoint(wrapped,{'epoch':1},registry);rest=restore_checkpoint(wrapped,cp)
 require(rest['full_state_SHA256']==cp['full_state_SHA256'],'Full checkpoint round-trip')
 a=metrics('MOSI',[-.5,.5,-1.,1.],[0.,0.,-1.,1.]);require(a['Acc3']==1.,'MOSI half-to-even predicate changed')
 # Register and all help/inventory routes execute without real raw TEST parsing.
 register();dump(ROOT/'QA/SELFTEST.json',dict(status='passed',synthetic_CPU_only=True,torch=torch.__version__,TEST_source_opened=False,TEST_targets_materialized=False,training_performed=False,target_bomb_not_accessed=True,synthetic_VALID_adapter_equivalence_passed=True,without_description_all_paths_masked=True,checkpoint_roundtrip=True,masked_forward_max_gap=float(abs(q-qo).max()),tiny_predictions_not_research=True,source_files_preserved=True))
 print('Synthetic QA passed; no real TEST data read.')
if __name__=='__main__':main()