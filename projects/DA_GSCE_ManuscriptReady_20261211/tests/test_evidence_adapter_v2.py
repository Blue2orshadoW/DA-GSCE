"""Real cached VALID inputs + RANDOM tiny BERT mechanism QA, never performance.
No fitting, no TEST, no predictor or original source modification.
"""
import os,sys,hashlib,json,unittest
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
ROOT=Path(__file__).resolve().parents[1]
LEGACY=Path(os.environ.get('DA_GSCE_LEGACY_ROOT',r'F:\MSA新方向\DA_GSCE_CompleteModel_20261210'))
if (ROOT/'code/receiver_complete.py').is_file():LEGACY=ROOT
sys.path.insert(0,str(LEGACY/'code'));sys.path.insert(0,str(ROOT/'code'));sys.path.insert(0,str(LEGACY))
import numpy as np
import torch
from transformers import BertConfig,BertModel
from receiver_complete import make_receiver
from profiles import get_profile
from evidence_adapter_v2 import EvidenceAdapterV2
from dataio import collate_batch

QA=ROOT/'QA/evidence_adapter_v2';QA.mkdir(parents=True,exist_ok=True)
REPORT=[]
CACHE_NAMES={'CH_SIMS':'ch_sims_c9e20c13ec04_fullseq_v1','CH_SIMSV2':'simsv2_c5327d86ff15_fullseq_v2','MOSI':'mosi_78e0f8b5ef8f_fullseq_v1'}

def state_sha(model):
 h=hashlib.sha256()
 for name,t in model.state_dict().items():h.update(name.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

def one(x,i,b):
 if torch.is_tensor(x):return x[i:i+1] if x.ndim and len(x)==b else x
 if isinstance(x,dict):return {k:one(v,i,b) for k,v in x.items()}
 if isinstance(x,tuple):return tuple(one(v,i,b) for v in x)
 return x

def masks(n):return ((np.arange(1<<n,dtype=np.uint32)[:,None]>>np.arange(n-1,-1,-1,dtype=np.uint32))&1).astype(bool)

def cached_batch(ds):
 cache=Path(os.environ.get('DA_GSCE_QA_CACHE_ROOT',str(LEGACY/'QA/data_local/cache')))/CACHE_NAMES[ds]
 if not (cache/'manifest.json').is_file():raise FileNotFoundError('Required existing real QA cache: '+str(cache))
 if ds=='CH_SIMSV2':
  from dataio import PreparedData
  store=PreparedData(cache)
 else:
  from profile_data import ProfileStore
  store=ProfileStore(cache,get_profile(ds))
 batch=collate_batch([store.dataset('valid')[i] for i in range(2)])
 # The model never receives labels; IDs remain only for QA reporting.
 return {k:v for k,v in batch.items() if k not in ('y','unimodal_y','indices')}

def make(ds,arm):
 p=get_profile(ds);torch.manual_seed(20261211)
 bert=BertModel(BertConfig(vocab_size=p['bert_vocab_size'],hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,max_position_embeddings=512))
 model=make_receiver(None,ds,arm,bert=bert).eval();model.requires_grad_(False)
 assert model.config['bert_injected'] is True
 return model

class AdapterTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

 def test_real_inputs_forward_lift_and_exhaustive_trace(self):
  for ds in ('CH_SIMS','CH_SIMSV2','MOSI'):
   batch=cached_batch(ds)
   for arm in ('full','plain_concat'):
    with self.subTest(dataset=ds,arm=arm):
     model=make(ds,arm);before=state_sha(model);nparam=sum(p.numel() for p in model.parameters())
     adapter=EvidenceAdapterV2(model)
     with torch.no_grad():
      reference=model(batch)['prediction'];e=adapter.form_evidence(batch)
      factual=adapter.read_evidence(e)['prediction'];coarse=adapter.read_coarse_evidence(e['coarse_evidence'])['prediction']
     scale=float(model.scale)
     factual_gap=float((factual-reference).abs().max())/scale
     coarse_gap=float((coarse-reference).abs().max())/scale
     original_gap=float((e['original_forward_prediction']-reference).abs().max())/scale
     self.assertLessEqual(max(factual_gap,coarse_gap,original_gap),2e-5)
     self.assertEqual(adapter.slot_count,5 if arm=='plain_concat' else 3)
     self.assertTrue(all(n==1 for n in e['formation_hook_calls'].values()))
     self.assertTrue(torch.allclose(adapter.coarse_vectors_from_children(e),e['coarse_evidence']['vectors'],rtol=0,atol=2e-6))
     if arm=='plain_concat':
      for j in (12,13):
       slot=j-9
       v=e['vectors'][:,j].reshape(len(reference),5,64)
       self.assertTrue(torch.equal(v[:,slot],e['description'][:,j-12]))
       for k in range(5):
        if k!=slot:self.assertEqual(int(torch.count_nonzero(v[:,k])),0)
     max_lift=max_trace=0.;native_queries=0
     for row in range(2):
      ee=one(e,row,2);cm=masks(8);lift=adapter.lift_coarse_mask(torch.from_numpy(cm))
      with torch.no_grad():
       c=adapter.read_coarse_evidence(ee['coarse_evidence'],cm)['prediction']
       f=adapter.read_evidence(ee,lift)['prediction']
      max_lift=max(max_lift,float((c-f).abs().max())/scale)
      tr=adapter.extract_trace(ee);fm=masks(tr.n);expanded=np.zeros((len(fm),adapter.n),bool);expanded[:,tr.unit_indices]=fm
      chunks=[]
      with torch.no_grad():
       for start in range(0,len(fm),512):chunks.append(adapter.read_evidence(ee,expanded[start:start+512])['prediction'].cpu().double().numpy()/scale)
      native=np.concatenate(chunks);tr.scale=1.
      replay=np.concatenate([tr.scores(fm[i:i+2048]) for i in range(0,len(fm),2048)])
      gap=float(abs(native-replay).max());max_trace=max(max_trace,gap);native_queries+=len(native)
      ct=adapter.extract_coarse_trace(ee['coarse_evidence']);ct.scale=1.
      compact=cm[:,ct.unit_indices]
      self.assertLessEqual(float(abs(c.cpu().double().numpy()/scale-ct.scores(compact)).max()),2e-5)
      self.assertTrue(np.isfinite(replay).all())
      self.assertLessEqual(gap,2e-5)
     self.assertLessEqual(max_lift,2e-5);self.assertEqual(state_sha(model),before);self.assertEqual(sum(p.numel() for p in model.parameters()),nparam)
     REPORT.append(dict(dataset=ds,arm=arm,real_VALID_rows=2,predictor='RANDOM tiny BERT mechanism QA, not trained performance',slot_count=adapter.slot_count,factual_forward_gap_q=factual_gap,original_formula_gap_q=original_gap,coarse_forward_gap_q=coarse_gap,coarse_to_fine_lift_max_gap_q=max_lift,native_trace_exhaustive_max_gap_q=max_trace,native_fine_queries=native_queries,parameter_state_unchanged=True))

 def test_absence_empty_children_and_masks(self):
  ds='CH_SIMSV2';base=cached_batch(ds)
  for arm in ('full','plain_concat'):
   model=make(ds,arm);adapter=EvidenceAdapterV2(model)
   for condition in ('no_audio','no_GA','all_absent','one_position','zero_sequence_lengths'):
    batch={k:(v.clone() if torch.is_tensor(v) else v) for k,v in base.items()}
    if condition=='no_audio':batch['audio_mask'].fill_(False)
    if condition=='no_GA':batch['description_available'][:,0]=False
    if condition=='all_absent':
     for k in ('attention_mask','text_content_mask','audio_mask','vision_mask','description_available'):batch[k].fill_(False)
    if condition=='one_position':
     batch['attention_mask'].fill_(False);batch['attention_mask'][:,1]=True;batch['text_content_mask'].fill_(False);batch['text_content_mask'][:,1]=True
     for k in ('audio_mask','vision_mask'):batch[k].fill_(False);batch[k][:,0]=True
     batch['description_available'].fill_(False)
    if condition=='zero_sequence_lengths':
     for k in ('text_ids','attention_mask','token_type_ids','text_content_mask','audio','audio_mask','vision','vision_mask'):batch[k]=batch[k][:,:0]
     batch['description_available'].fill_(False)
    with self.subTest(arm=arm,condition=condition),torch.no_grad():
     ref=model(batch)['prediction'];e=adapter.form_evidence(batch);p=adapter.read_evidence(e)['prediction']
     self.assertLessEqual(float((p-ref).abs().max()),2e-5)
     if condition in ('all_absent','zero_sequence_lengths'):self.assertEqual(int(e['present'].sum()),0)
     if condition=='one_position':self.assertEqual(int(e['present'].sum()),6)
     for row in range(2):
      ee=one(e,row,2);trace=adapter.extract_trace(ee);fm=masks(trace.n);expanded=np.zeros((len(fm),14),bool);expanded[:,trace.unit_indices]=fm
      n=adapter.read_evidence(ee,expanded)['prediction'].cpu().double().numpy();self.assertLessEqual(float(abs(n-trace.scores(fm)).max()),2e-5)
     with self.assertRaises(ValueError):adapter.read_evidence(e,np.full((1,14),float('nan')))
     with self.assertRaises(ValueError):adapter.read_evidence(e,np.full((1,14),.5))
     with self.assertRaises(ValueError):adapter.read_evidence(e,np.ones((1,8)))
   with self.assertRaises(ValueError):EvidenceAdapterV2(model,split_factor=3)
   model.train()
   with self.assertRaises(RuntimeError):adapter.form_evidence(base)

if __name__=='__main__':
 suite=unittest.defaultTestLoader.loadTestsFromTestCase(AdapterTests)
 result=unittest.TextTestRunner(verbosity=2).run(suite)
 report=dict(status='passed' if result.wasSuccessful() else 'failed',scope='real cached VALID inputs plus RANDOM tiny BERT mechanism QA only; no trained receiver performance measured',tests_run=result.testsRun,checks=REPORT,TRAINING_performed=False,TEST_used=False,legacy_root=str(LEGACY),adapter_SHA256=hashlib.sha256((ROOT/'code/evidence_adapter_v2.py').read_bytes()).hexdigest())
 (QA/'RESULT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
 sys.exit(0 if result.wasSuccessful() else 1)
