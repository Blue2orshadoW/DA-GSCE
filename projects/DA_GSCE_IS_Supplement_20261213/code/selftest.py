"""Local invariants using genuine cached inputs and an explicitly tiny random encoder."""
import copy,argparse,tempfile
from pathlib import Path
import numpy as np,torch
from transformers import BertModel,BertConfig
from common import ROOT,read,write,seed,runtime
from data_cache import CachedDataset,collate_batch
from model_supplement import SupplementReceiver
from checkpoint_io import register_frozen_bert,save_checkpoint,restore_checkpoint,state_sha
from run_matrix import tasks

def main(a):
 runtime(2);p=Path(a.output);p.mkdir(parents=True,exist_ok=True);r=read(a.resources);checks=[]
 tt=tasks(['CH_SIMS','CH_SIMSV2','MOSI'],[2026,2027,2028],'all');assert len(tt)==48 and len({t['job_id'] for t in tt})==48
 write(ROOT/'configs/TASK_REGISTRATION_48.json',{'tasks':tt,'core':36,'sensitivity_noncentral':12,'baseline_replay_candidates':9,'new_fits_if_all_baselines_replay':39,'TEST_locked':True})
 ds='CH_SIMSV2';cache=r['datasets'][ds]['cache']['path'];b=collate_batch([CachedDataset(cache,'train',ds)[i] for i in range(2)])
 # Identical RNG gives identical shared tensors across true module ablations.
 models=[]
 for arm in ['baseline','no_local_AV_identity','linear_readout']:
  seed(2026);bert=BertModel(BertConfig(vocab_size=21128,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64));models.append(SupplementReceiver(None,ds,arm,77,bert=bert))
 base=models[0].state_dict()
 for m in models[1:]:
  mismatches=[k for k,v in m.state_dict().items() if k in base and not torch.equal(v,base[k])];assert not mismatches
  checks.append({'check':'paired_shared_initialization','arm':m.experiment_arm,'mismatches':mismatches})
 no=models[1];x=b['audio'];valid=b['audio_mask'];projected=no.audio_project(x);projected=torch.where(valid[...,None],projected,torch.zeros_like(projected));pos=torch.arange(x.shape[1],dtype=torch.float32)[:,None];ang=pos*no.av_frequency[None,:];pe=projected.new_zeros((x.shape[1],64));pe[:,0::2]=ang.sin();pe[:,1::2]=ang.cos();expect=torch.where(valid[...,None],projected+pe[None],torch.zeros_like(projected));got,_=no._av(x,valid,'audio');assert torch.equal(got,expect)
 checks.append({'check':'no_local_retains_sinusoidal_position_and_projection','max_gap':float(abs(got-expect).max())})
 model=models[0];model.train();opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0005);o=model(b)['prediction'];loss=(o-b['y']).abs().mean();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();frozen=register_frozen_bert(model,None);path=p/'lossless_QA.pt';save_checkpoint(path,model,{'epoch':1,'optimizer':opt.state_dict()},frozen);expected=state_sha(model.state_dict());audit=restore_checkpoint(models[2],path,bert_dir=None);assert audit['full_state_SHA256']==expected
 checks.append({'check':'checkpoint_roundtrip_state','status':'exact','format':audit['checkpoint_format'],'injected_QA_encoder':True})
 errors=torch.tensor([-.5,0.,.5]);y=torch.zeros(3);a1=errors.abs().mean();a2=torch.nn.functional.smooth_l1_loss(errors,y,beta=.3);assert abs(float(a1)-1/3)<1e-6 and abs(float(a2)-(.35+.35)/3)<1e-6
 checks.append({'check':'L1_vs_SmoothL1_formula','L1':float(a1),'SmoothL1_beta0_3':float(a2)})
 try:CachedDataset(cache,'test',ds)
 except ValueError:checks.append({'check':'TEST_constructor_rejected','status':'passed'})
 else:raise AssertionError('TEST opened')
 path.unlink();write(p/'SELFTEST.json',{'status':'passed','checks':checks,'scope':'real cached inputs; random tinyBERT mechanics only; no research performance','formal_pretrained_test':False,'TEST_used':False})
 print('SELFTEST passed',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--resources',required=True);p.add_argument('--output',required=True);main(p.parse_args())
