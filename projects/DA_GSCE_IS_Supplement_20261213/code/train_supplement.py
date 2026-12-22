"""Normal paired TRAIN/VALID entry. No TEST route and no silent numerical skips."""
import argparse,os,csv,time,math,json
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
from common import ROOT,read,write,sha,seed,move,runtime,event,score
from model_supplement import SupplementReceiver
from data_cache import CachedDataset,collate_batch
from checkpoint_io import register_frozen_bert,save_checkpoint,restore_checkpoint,state_sha

@torch.no_grad()
def evaluate(model,loader,device,dataset,features=False):
 model.eval();rows=[];zs=[];hs=[]
 for batch in loader:
  b=move(batch,device);out=model(b);p=out['prediction'].float().cpu().numpy()
  for i,id in enumerate(batch['ids']):
   y=float(batch['y'][i]);pred=float(p[i]);rows.append(dict(id=str(id),y=y,prediction=pred,absolute_error=abs(y-pred)))
  if features:
   e=out['evidence'];z=torch.cat([e['source_pooled'].flatten(1),e['description'].flatten(1)],-1)
   h=model.blackbox[1](model.blackbox[0](z));zs.append(z.cpu().numpy());hs.append(h.cpu().numpy())
 met=score([r['y'] for r in rows],[r['prediction'] for r in rows],dataset)
 return met,rows,({'z320':np.concatenate(zs),'hidden':np.concatenate(hs),'ids':np.asarray([r['id'] for r in rows]),'y':np.asarray([r['y'] for r in rows],np.float32)} if features else None)

def save_csv(path,rows):
 with Path(path).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def load_resources(args):
 r=read(args.resources)
 if r['status']!='ready_for_real_smoke':raise ValueError('Preflight not ready')
 return r['datasets'][args.dataset]

def main(a):
 runtime(a.cpu_threads)
 if a.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 res=load_resources(a);cache=res['cache']['path'];bert=res['bert']['directory'];folder=Path(a.output).resolve()/a.job_id;folder.mkdir(parents=True,exist_ok=True)
 tr=CachedDataset(cache,'train',a.dataset);va=CachedDataset(cache,'valid',a.dataset)
 if a.smoke:tr=torch.utils.data.Subset(tr,range(8));va=torch.utils.data.Subset(va,range(8))
 seed(a.seed);model=SupplementReceiver(bert,a.dataset,a.arm,a.actual_head_width).to(a.device)
 if model.config['bert_injected']:raise RuntimeError('Injected encoder cannot enter normal smoke/formal training')
 initial_hash=state_sha(model.state_dict());frozen=register_frozen_bert(model,bert)
 named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];enc=[p for n,p in named if n.startswith('bert.')];head=[p for n,p in named if not n.startswith('bert.')]
 opt=torch.optim.AdamW([{'params':enc,'lr':a.bert_lr,'name':'bert_last4'},{'params':head,'lr':a.lr,'name':'receiver'}],weight_decay=a.weight_decay)
 loader=DataLoader(va,batch_size=a.eval_batch_size,shuffle=False,num_workers=0,collate_fn=collate_batch)
 contract={'dataset':a.dataset,'seed':a.seed,'arm':a.arm,'actual_head_width':a.actual_head_width,'loss':a.loss,'smooth_l1_beta':a.smooth_l1_beta,'lr':a.lr,'bert_lr':a.bert_lr,'weight_decay':a.weight_decay,'epochs':a.epochs,'patience':a.patience,'batch_size':a.batch_size,'eval_batch_size':a.eval_batch_size,'accumulation':a.accumulation,'cache_manifest_SHA256':res['cache']['manifest_SHA256'],'BERT_files':res['bert']['files_SHA256'],'code_SHA256':{n:sha(ROOT/n) for n in ['code/common.py','code/model_supplement.py','code/train_supplement.py','code/data_cache.py','original/code/model.py','original/code/receiver_complete.py','original/code/checkpoint_io.py','original/code/dataio.py','original/code/profiles.py','original/vendor/safe_storage.py']},'TEST_used':False,'smoke':a.smoke}
 import hashlib
 contract_hash=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
 protocol={'contract':contract,'contract_SHA256':contract_hash,'initial_state_SHA256':initial_hash,'parameters':{'registered':sum(p.numel() for p in model.parameters()),'trainable':sum(p.numel() for n,p in named)},'model_config':model.config,'selection':'full VALID minimum native MAE; improvement>1e-6; patience6; no TEST model selection','shared_initialization':'construct accepted final five-slot receiver first; shared tensor values identical for a paired seed; alternative readout widths necessarily change readout shape','resources':{'cache':cache,'bert':bert}}
 existing=folder/'protocol.json'
 if existing.exists() and read(existing)['contract_SHA256']!=contract_hash:raise RuntimeError('Preserve incompatible prior run; use a new result directory')
 write(existing,protocol)
 if (folder/'complete.json').is_file():
  c=read(folder/'complete.json')
  if c.get('contract_SHA256')!=contract_hash:raise RuntimeError('Completed result contract differs')
  event('completed_reused',job_id=a.job_id);return
 # Baseline reuse must restore the exact final checkpoint and reproduce every VALID prediction.
 registration=next(v for v in read(ROOT/'configs/baseline_registry.json') if v['dataset']==a.dataset and v['seed']==a.seed)
 original_protocol=read(ROOT/registration['protocol_path'])
 defaults_match=all(getattr(a,k)==original_protocol[k] for k in ['lr','bert_lr','weight_decay','epochs','patience','batch_size','eval_batch_size','accumulation'])
 exact_baseline=a.arm=='baseline' and a.actual_head_width==77 and a.loss=='l1' and defaults_match and not a.smoke
 cpinfo=res['baseline_checkpoints'][str(a.seed)]
 if exact_baseline and initial_hash!=registration['expected_initial_state_SHA256']:raise RuntimeError('Final baseline initialization differs from registered origin')
 if exact_baseline and cpinfo['eligible_for_replay']:
  replay_started=time.perf_counter()
  path=Path(cpinfo['path']);assert sha(path)==registration['expected_checkpoint_SHA256'];audit=restore_checkpoint(model,path,bert_dir=bert)
  if audit['full_state_SHA256']!=registration['expected_full_state_SHA256']:raise RuntimeError('Baseline restored full-state hash differs')
  met,rows,feat=evaluate(model,loader,a.device,a.dataset,True)
  with (ROOT/registration['predictions_path']).open(encoding='utf-8-sig',newline='') as f:ref=list(csv.DictReader(f))
  if [r['id'] for r in rows]!=[r['id'] for r in ref] or any(r['y']!=float(s['y']) for r,s in zip(rows,ref)):raise ValueError('Baseline VALID ID or target version differs')
  gap=max(abs(r['prediction']-float(s['prediction'])) for r,s in zip(rows,ref))
  if gap>1e-6 or abs(met['MAE']-registration['expected_VALID_MAE'])>1e-6:raise ValueError('Original baseline does not reproduce full VALID')
  save_csv(folder/'valid_predictions.csv',rows);np.savez_compressed(folder/'valid_representations.npz',**feat)
  write(folder/'checkpoint_pointer.json',{'path':str(path),'SHA256':sha(path),'full_state_SHA256':audit['full_state_SHA256']})
  complete=read(ROOT/registration['complete_path']);complete.update(arm=a.arm,dataset=a.dataset,job_id=a.job_id,contract_SHA256=contract_hash,origin='registered_final_baseline_restored_and_full_VALID_replayed',VALID=met,baseline_replay_max_abs_gap=gap,training_performed=False,TEST_used=False,parameters=protocol['parameters'])
  complete['historical_training_seconds']=complete.get('seconds');complete['seconds']=time.perf_counter()-replay_started;complete['timing_scope']='checkpoint restore plus full VALID replay/export; excludes model construction/preflight; historical training recorded separately'
  write(folder/'complete.json',complete);event('baseline_replay_passed',job_id=a.job_id,metrics=met,max_gap=gap);return
 started=time.perf_counter();best=math.inf;remaining=a.patience;hist=[];first=1;best_epoch=None
 if (folder/'resume.pt').is_file():
  p=folder/'resume.pt'
  if sha(p)!=read(folder/'resume_integrity.json')['SHA256']:raise RuntimeError('Resume file integrity differs')
  cp=torch.load(p,map_location='cpu')
  if cp['contract_SHA256']!=contract_hash:raise RuntimeError('Resume contract differs')
  restore_checkpoint(model,cp,bert_dir=bert);opt.load_state_dict(cp['optimizer'])
  for state in opt.state.values():
   for k,v in state.items():
    if torch.is_tensor(v):state[k]=v.to(a.device)
  first=cp['epoch']+1;best=cp['best'];best_epoch=cp['best_epoch'];remaining=cp['remaining'];hist=cp['history'];event('epoch_resume',job_id=a.job_id,next_epoch=first)
 first_grad=read(folder/'first_gradient.json') if (folder/'first_gradient.json').is_file() else None
 event('training_started',job_id=a.job_id,arm=a.arm,actual_head_width=a.actual_head_width,loss=a.loss,TRAIN=len(tr),VALID=len(va),parameters=protocol['parameters'])
 for epoch in range(first,(1 if a.smoke else a.epochs)+1):
  if remaining<=0:break
  model.train();gen=torch.Generator();gen.manual_seed(a.seed*10000+epoch);tl=DataLoader(tr,batch_size=a.batch_size,shuffle=True,generator=gen,num_workers=0,collate_fn=collate_batch)
  opt.zero_grad(set_to_none=True);loss_sum=0.;mae_sum=0.;seen=0;st=time.perf_counter()
  for j,batch in enumerate(tl):
   seed(a.seed*1000000+epoch*10000+j);b=move(batch,a.device);out=model(b);err=(out['prediction'].float()-b['y']).abs()
   raw=err.mean() if a.loss=='l1' else torch.nn.functional.smooth_l1_loss(out['prediction'].float(),b['y'],beta=a.smooth_l1_beta)
   group_start=(j//a.accumulation)*a.accumulation;group_N=min(a.batch_size*a.accumulation,len(tr)-group_start*a.batch_size);loss=raw*(len(batch['ids'])/float(group_N))
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; nothing skipped')
   loss.backward();loss_sum+=float(raw.detach())*len(batch['ids']);mae_sum+=float(err.detach().sum());seen+=len(batch['ids'])
   if (j+1)%a.accumulation==0 or j+1==len(tl):
    train=[p for n,p in named]
    try:norm=torch.nn.utils.clip_grad_norm_(train,1.,error_if_nonfinite=True)
    except RuntimeError as error:
     bad=[{'name':n,'nonfinite_elements':int((~torch.isfinite(p.grad)).sum())} for n,p in named if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
     write(folder/'numerical_failure.json',{'job_id':a.job_id,'epoch':epoch,'batch':j+1,'batch_ids':batch['ids'],'bad_parameters':bad,'error':str(error),'weights_updated_for_rejected_step':False,'samples_skipped':False,'TEST_used':False})
     raise
    if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient; update rejected')
    if first_grad is None:
     checks={}
     for group in ['bert.','audio_project.','vision_project.','description_project.','blackbox.']:
      gg=[p.grad for n,p in named if n.startswith(group) and p.grad is not None];checks[group]={'tensors':len(gg),'finite':all(bool(torch.isfinite(g).all()) for g in gg),'abs_sum':sum(float(g.detach().abs().sum()) for g in gg)}
     if any(not v['finite'] or not v['tensors'] or v['abs_sum']==0 for v in checks.values()):raise RuntimeError('Required module lacks finite nonzero gradient')
     first_grad=checks;write(folder/'first_gradient.json',checks)
    opt.step();opt.zero_grad(set_to_none=True)
   if j==0 or (j+1)%100==0:event('train_progress',job_id=a.job_id,epoch=epoch,batch=j+1,batches=len(tl),loss=float(raw.detach()))
  met,rows,_=evaluate(model,loader,a.device,a.dataset);selected=met['MAE']<best-1e-6
  if selected:best=met['MAE'];best_epoch=epoch;remaining=a.patience;save_checkpoint(folder/'best.pt',model,{'epoch':epoch,'contract_SHA256':contract_hash,'config':protocol},frozen)
  else:remaining-=1
  rec={'epoch':epoch,'TRAIN_loss':loss_sum/seen,'TRAIN_MAE':mae_sum/seen,'VALID':met,'selected':selected,'epoch_seconds':time.perf_counter()-st,'peak_GPU_allocated_GiB':torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None};hist.append(rec);write(folder/'history.json',hist);event('epoch',job_id=a.job_id,**rec)
  save_checkpoint(folder/'resume.pt',model,{'epoch':epoch,'optimizer':opt.state_dict(),'contract_SHA256':contract_hash,'best':best,'best_epoch':best_epoch,'remaining':remaining,'history':hist},frozen);write(folder/'resume_integrity.json',{'SHA256':sha(folder/'resume.pt')})
 cp=torch.load(folder/'best.pt',map_location='cpu');restore=restore_checkpoint(model,cp,bert_dir=bert);met,rows,feat=evaluate(model,loader,a.device,a.dataset,True)
 old=next(h for h in hist if h['epoch']==cp['epoch'])['VALID'];gap=abs(met['MAE']-old['MAE'])
 if gap>1e-6:raise RuntimeError('Selected checkpoint VALID does not replay')
 save_csv(folder/'valid_predictions.csv',rows);np.savez_compressed(folder/'valid_representations.npz',**feat)
 complete={'status':'smoke_passed' if a.smoke else 'completed','job_id':a.job_id,'dataset':a.dataset,'arm':a.arm,'seed':a.seed,'VALID':met,'selected_epoch':cp['epoch'],'epochs_trained':len(hist),'parameters':protocol['parameters'],'contract_SHA256':contract_hash,'checkpoint_SHA256':sha(folder/'best.pt'),'full_state_SHA256':restore['full_state_SHA256'],'selected_reload_MAE_gap':gap,'seconds':time.perf_counter()-started,'training_performed':True,'TEST_used':False}
 write(folder/'complete.json',complete);event('completed',**complete)
 # Only this package's restart snapshot is deleted after its verified selected checkpoint and predictions exist.
 if not a.keep_completed_resume:(folder/'resume.pt').unlink();(folder/'resume_integrity.json').unlink()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--resources',required=True);p.add_argument('--dataset',required=True,choices=['CH_SIMS','CH_SIMSV2','MOSI']);p.add_argument('--arm',choices=['baseline','no_local_AV_identity','linear_readout'],default='baseline');p.add_argument('--loss',choices=['l1','smooth_l1'],default='l1');p.add_argument('--smooth-l1-beta',type=float,default=.3);p.add_argument('--actual-head-width',type=int,default=77);p.add_argument('--seed',type=int,choices=[2026,2027,2028],default=2026);p.add_argument('--lr',type=float,default=.0005);p.add_argument('--bert-lr',type=float,default=.00002);p.add_argument('--weight-decay',type=float,default=.0001);p.add_argument('--epochs',type=int,default=32);p.add_argument('--patience',type=int,default=6);p.add_argument('--batch-size',type=int,default=4);p.add_argument('--eval-batch-size',type=int,default=4);p.add_argument('--accumulation',type=int,default=8);p.add_argument('--cpu-threads',type=int,default=4);p.add_argument('--device',default='cuda:0');p.add_argument('--output',required=True);p.add_argument('--job-id',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--keep-completed-resume',action='store_true');a=p.parse_args()
 try:main(a)
 except Exception as e:event('failed',job_id=a.job_id,error=repr(e),TEST_used=False);raise
