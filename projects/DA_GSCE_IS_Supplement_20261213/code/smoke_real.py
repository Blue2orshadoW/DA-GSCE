"""Real input batches; normal cloud entry requires pinned pretrained encoders."""
import argparse,copy,gc
from pathlib import Path
import torch
from torch import nn
from common import ROOT,read,write,seed,move,runtime,event
from data_cache import CachedDataset,collate_batch
from model_supplement import SupplementReceiver
from receiver_complete import CompleteReceiver
from checkpoint_io import state_sha

def check(ds,cache,bert_dir,device,injected=False):
 batch=collate_batch([CachedDataset(cache,'train',ds)[i] for i in range(2)]);b=move(batch,device);results=[];base=None
 for arm,width in [('baseline',77),('no_local_AV_identity',77),('linear_readout',77),('baseline',48),('baseline',112)]:
  seed(2026)
  bert=None
  if injected:
   from transformers import BertConfig,BertModel
   bert=BertModel(BertConfig(vocab_size=30522 if ds=='MOSI' else 21128,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,max_position_embeddings=512))
  m=SupplementReceiver(bert_dir,ds,arm,width,bert=bert).to(device)
  assert m.blackbox[0].in_features==320 and m.blackbox[0].out_features==width
  before=state_sha(m.state_dict());original_calls={'audio':0,'vision':0};handles=[]
  for name in ['audio','vision']:
   module=getattr(m,name+'_context')
   if isinstance(module,nn.TransformerEncoder):handles.append(module.register_forward_hook(lambda module,args,output,k=name:original_calls.__setitem__(k,original_calls[k]+1)))
  m.train();out=m(b);loss=(out['prediction']-b['y']).abs().mean();assert torch.isfinite(loss);loss.backward()
  grads={name:float(sum(p.grad.detach().abs().sum() for n,p in m.named_parameters() if n.startswith(name) and p.grad is not None)) for name in ['bert.','audio_project.','vision_project.','description_project.','blackbox.']}
  if any(v<=0 for v in grads.values()):raise RuntimeError('Required path has no gradient')
  assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in m.parameters())
  if arm=='no_local_AV_identity':assert original_calls=={'audio':0,'vision':0}
  else:assert original_calls=={'audio':1,'vision':1}
  assert state_sha(m.state_dict())==before
  for h in handles:h.remove()
  m.eval()
  with torch.no_grad():
   o=m(b);e=o['evidence'];z=torch.cat([e['source_pooled'].flatten(1),e['description'].flatten(1)],-1)
   replay=(m.blackbox(z).squeeze(-1)+m.bias).tanh()*m.scale
   gap=float((replay-o['prediction']).abs().max());assert gap==0
  if arm=='baseline' and width==77:
   if not injected:
    registry=next(x for x in read(ROOT/'configs/baseline_registry.json') if x['dataset']==ds and x['seed']==2026)
    assert before==registry['expected_initial_state_SHA256']
   # Verify original forward from the very same tensors without copying/training them.
   original_prediction=CompleteReceiver.forward(m,b)['prediction'];assert torch.equal(original_prediction,o['prediction'])
  results.append({'dataset':ds,'arm':arm,'actual_head_width':width,'input_ids':batch['ids'],'input_description_shape':list(batch['description'].shape),'input_audio_shape':list(batch['audio'].shape),'input_vision_shape':list(batch['vision'].shape),'gradients_nonzero':grads,'original_AV_Transformer_calls':original_calls,'readout_replay_gap':gap,'parameters_registered':sum(p.numel() for p in m.parameters()),'parameters_trainable':sum(p.numel() for p in m.parameters() if p.requires_grad),'weights_updated':False,'bert_injected_tiny_QA':injected})
  del m,bert;gc.collect()
  if torch.cuda.is_available():torch.cuda.empty_cache()
 return results

def main(a):
 runtime(2);resources=read(a.resources);rows=[]
 for ds in a.datasets:
  r=resources['datasets'][ds];rows+=check(ds,r['cache']['path'],r['bert']['directory'],a.device,a.inject_tiny_qa)
 status='passed_real_input_tiny_encoder_mechanism_QA_NOT_pretrained_smoke' if a.inject_tiny_qa else 'passed_real_pretrained_batch'
 report={'status':status,'checks':rows,'TRAIN_or_VALID_input_scope':'first two TRAIN records from accepted full cache','formal_training':False,'TEST_used':False,'real_pretrained_loading':not a.inject_tiny_qa}
 write(a.out,report);event('real_batch_smoke',status=status,N_checks=len(rows),out=a.out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--resources',required=True);p.add_argument('--out',required=True);p.add_argument('--datasets',nargs='+',default=['CH_SIMS','CH_SIMSV2','MOSI']);p.add_argument('--device',default='cuda:0');p.add_argument('--inject-tiny-qa',action='store_true');main(p.parse_args())
