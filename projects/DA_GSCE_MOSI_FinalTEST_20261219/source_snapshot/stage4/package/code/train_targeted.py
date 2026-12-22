"""Conditional native-L1 MOSI encoder12 training scope; unchanged inference, TRAIN/VALID only."""
import argparse,csv,gzip,hashlib,json,math,os,sys,time,traceback
from contextlib import nullcontext
from ema_policy import ModelEMA
from last12_scope_policy import apply_last12_blocks,name_encoder12_optimizer_groups,validate_conditional_plan,expected_initial_for_seed
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from optim_policy import load_preset,optimizer_groups,lr_factor,planned_steps,score_distribution
from common import ROOT,read,write,sha,seed,move,runtime,event,score,write_csv,require
from data_cache import CachedDataset,collate_batch
from expanded_metrics import compute_metrics
from receiver_complete import CompleteReceiver
from modality_model import make_modality_receiver_class
from checkpoint_io import register_frozen_bert,save_checkpoint,restore_checkpoint,state_sha
ARMS=('all_sources','without_T','without_A_and_GA','without_V_and_GV')
BITS={'all_sources':'11111','without_T':'01111','without_A_and_GA':'10101','without_V_and_GV':'11010'}

def prediction_rows(model,loader,device,dataset,features=False):
 rows=[];zs=[];hs=[]
 model.eval()
 with torch.no_grad():
  for batch in loader:
   out=model(move(batch,device));p=out['prediction'].float().cpu().numpy()
   for i,id in enumerate(batch['ids']):
    y=float(batch['y'][i]);pred=float(p[i]);rows.append(dict(id=str(id),source_id=str(id).split('$_$')[0],y=y,prediction=pred,absolute_error=abs(y-pred)))
   if features:
    e=out['evidence'];z=torch.cat([e['source_pooled'].flatten(1),e['description'].flatten(1)],-1);h=model.blackbox[1](model.blackbox[0](z));zs.append(z.cpu().numpy());hs.append(h.cpu().numpy())
 require(rows and len({r['id']for r in rows})==len(rows),'Empty or duplicate evaluation IDs')
 met=score([r['y']for r in rows],[r['prediction']for r in rows],dataset)
 secondary=compute_metrics([r['y']for r in rows],[r['prediction']for r in rows],dataset)
 require(secondary['N']==met['N'] and abs(secondary['MAE']-met['MAE'])<=1e-12,'Expanded metric MAE/count differs')
 met.update({k:v for k,v in secondary.items() if k not in ('N','MAE','Corr','Acc3')})
 feat=dict(ids=np.asarray([r['id']for r in rows]),y=np.asarray([r['y']for r in rows],np.float32),z320=np.concatenate(zs),hidden77=np.concatenate(hs))if features else None
 return met,rows,feat

def zipped_csv(path,rows):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with gzip.open(path,'wt',encoding='utf-8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def gradient_check(model,arm,observed=None):
 result={};active={'bert.':arm!='without_T','audio_project.':arm!='without_A_and_GA','vision_project.':arm!='without_V_and_GV','description_project.':True,'blackbox.':True}
 for prefix,needed in active.items():
  needed=needed and (observed is None or observed.get(prefix,False))
  gg=[p.grad for n,p in model.named_parameters()if p.requires_grad and n.startswith(prefix)and p.grad is not None]
  finite=all(bool(torch.isfinite(g).all())for g in gg);mass=sum(float(g.detach().abs().sum())for g in gg)
  result[prefix]=dict(gradient_tensors=len(gg),finite=finite,absolute_sum=mass,expected_active=needed)
  require(finite,'Nonfinite module gradient '+prefix)
  if needed:require(mass>0,'Active input/head lacks gradient '+prefix)
 require(all(p.grad is None or bool(torch.isfinite(p.grad).all())for p in model.parameters()),'Nonfinite gradient')
 return result

def first_batch_check(model,batch,arm):
 was=model.training;model.eval()
 with torch.no_grad():
  out=model(batch);e=out['evidence'];checks={}
  for source,idx in [('T',0),('A',1),('V',2)]:
   if BITS[arm][idx]=='0':checks[source+'_zero']=bool((e['source_pooled'][:,idx]==0).all())
  for key,j,bit in [('GA',0,3),('GV',1,4)]:
   if BITS[arm][bit]=='0':checks[key+'_zero']=bool((e['description'][:,j]==0).all())
  checks['finite_prediction']=bool(torch.isfinite(out['prediction']).all());checks['head_input320']=model.blackbox[0].in_features==320;checks['head_hidden77']=model.blackbox[0].out_features==77
 require(all(checks.values()),'Real input path check failed '+str(checks));model.train(was);return checks

def main(a):
 preset,plan_digest=load_preset(a.plan,a.preset)
 resolved=read(a.plan);validate_conditional_plan(resolved)
 for key,value in preset.items():
  if key!='name':setattr(a,key,value)
 require(a.preset=='last12_blocks','Only the single conditional last12_blocks candidate is registered')
 require(not a.use_ema,'Conditional encoder12 uses raw weights and original native L1')
 require((a.epochs==32 and a.patience==6 and a.seed in resolved.get('seeds',[2026])) or a.smoke,'Budget is32epochs/patience6 with a declared seed')
 require(a.dataset=='MOSI' and a.arm=='all_sources','This package optimizes only complete MOSI; no TEST or modality selection')
 rt=runtime(a.cpu_threads);require(torch.__version__.startswith('2.8.'),'Local probe requires the recorded Torch2.8 runtime; not the cloud numerical protocol')
 require(not a.device.startswith('cuda')or torch.cuda.is_available(),'CUDA unavailable')
 resource_report=read(a.resources);require(resource_report.get('status')=='ready_for_local_probe' and resource_report.get('local_exploration') is True,'An audited local-only resource receipt is required');res=resource_report['datasets'][a.dataset];cache=res['cache']['path'];bert=res['bert']['directory'];folder=Path(a.output).resolve()
 require(not folder.exists()or not any(folder.iterdir()),'Output is nonempty; use workflow for preserved task-level resume: '+str(folder));folder.mkdir(parents=True,exist_ok=True)
 tr=CachedDataset(cache,'train',a.dataset);va=CachedDataset(cache,'valid',a.dataset);Ntr,Nva=len(tr),len(va)
 if a.smoke:
  tr=torch.utils.data.Subset(tr,range(min(8,Ntr)));va=torch.utils.data.Subset(va,range(min(8,Nva)))
 seed(a.seed);cls=make_modality_receiver_class(CompleteReceiver);model=cls(bert,dataset=a.dataset,arm='plain_concat',head_width=128,modality_variant=a.arm,gradient_checkpointing=True).to(a.device)
 require(not model.config['bert_injected'],'Real data smoke and training require real local pretrained BERT')
 model.blackbox[2].p=a.dropout;model.config['head_dropout']=a.dropout
 scope_report=apply_last12_blocks(model)
 initial=state_sha(model.state_dict());require(initial==expected_initial_for_seed(resolved,a.seed),'Conditional encoder12 initialization differs from matched raw control');frozen=register_frozen_bert(model,bert);require(initial==state_sha(model.state_dict()),'Registry changed initial tensors')
 named=[(n,p)for n,p in model.named_parameters()if p.requires_grad]
 groups=name_encoder12_optimizer_groups(optimizer_groups(named,a.bert_lr,a.lr,a.weight_decay,a.decay_policy))
 opt=torch.optim.AdamW(groups,weight_decay=0.)
 ema=ModelEMA(model,decay=a.ema_decay)if a.use_ema else None
 opt_step=0;total_steps=planned_steps(len(tr),a.batch_size,a.accumulation,1 if a.smoke else a.epochs)
 write(folder/'optimizer_groups.json',[dict(name=g['name'],lr=g['lr'],weight_decay=g['weight_decay'],parameter_count=sum(p.numel()for p in g['params']))for g in groups])
 config=dict(vars(a),actual_head=dict(input=320,hidden=77),legacy_parent_constructor_head_width=128,parameters=dict(registered=sum(p.numel()for p in model.parameters()),trainable=sum(p.numel()for n,p in named)),initial_state_SHA256=initial,model_config=model.config,cache_manifest_SHA256=sha(Path(cache)/'manifest.json'),BERT_files_SHA256=res['bert']['files_SHA256'],code_SHA256={p.relative_to(ROOT).as_posix():sha(p)for p in sorted((ROOT/'code').glob('*.py'))},original_code_SHA256=read(ROOT/'configs/original_code_SHA256.json'),plan_SHA256=plan_digest,preset=a.preset,optimizer_schedule=dict(name=a.scheduler,planned_optimizer_steps=total_steps,warmup_ratio=a.warmup_ratio,end_lr_factor=a.end_lr_factor,decay_policy=a.decay_policy),selection=dict(metric='full VALID native MAE',min_delta=1e-6,patience=a.patience,max_epochs=a.epochs),precision='FP32; TF32 disabled; no silent sample skips',TEST_used=False,TRAIN_N=len(tr),VALID_N=len(va),input_mask_T_A_V_GA_GV=BITS[a.arm],scope='LOCAL_TORCH28_REAL_PRETRAINED_SMOKE'if a.smoke else'LOCAL_TORCH28_EXPLORATORY_TRAIN_VALID_NOT_CLOUD_PROTOCOL',checkpoint_policy='one selected best only; every epoch metric and VALID predictions retained')
 config['training_scope']=scope_report;config['conditional_activation']=resolved['activation'];config['base_raw']=resolved['base_raw'];config['loss_protocol']=dict(name='native_L1',formula='mean(abs(p_joint-y_global))',TRAIN_only=True,auxiliary_weight=0.)
 write(folder/'training_scope.json',scope_report)
 write(folder/'config.json',config);write(folder/'initial_state.json',dict(initial_state_SHA256=initial,parameters=config['parameters'],shared_initialization_expected=True))
 order=[]
 for split,ds in [('train',tr),('valid',va)]:
  for i in range(len(ds)):
   item=ds[i];order.append(dict(split=split,index=i,id=item['id'],source_id=item['id'].split('$_$')[0]))
 write_csv(folder/'sample_order.csv',order)
 vl=DataLoader(va,batch_size=a.eval_batch_size,shuffle=False,num_workers=0,collate_fn=collate_batch)
 from input_audit import audit_inputs,audit_forward
 write(folder/'input_audit.json',audit_inputs(tr,va,a.smoke))
 first_batch=move(next(iter(vl)),a.device);pathcheck=first_batch_check(model,first_batch,a.arm);pathcheck.update(audit_forward(model,first_batch));write(folder/'first_batch_path_check.json',pathcheck)
 started=time.perf_counter();best=math.inf;left=a.patience;history=[];first_grad=None;orders={};best_epoch=None
 event('training_started',job_id=a.job_id,dataset=a.dataset,arm=a.arm,seed=a.seed,TRAIN=len(tr),VALID=len(va),initial_state_SHA256=initial,parameters=config['parameters'])
 for epoch in range(1,(1 if a.smoke else a.epochs)+1):
  model.train();gradnorms=[];epoch_lrs=[];g=torch.Generator();g.manual_seed(a.seed*10000+epoch);tl=DataLoader(tr,batch_size=a.batch_size,shuffle=True,generator=g,num_workers=0,collate_fn=collate_batch)
  opt.zero_grad(set_to_none=True);total=0.;seen=0;t0=time.perf_counter();orderhash=hashlib.sha256();observed={k:False for k in ['bert.','audio_project.','vision_project.','description_project.','blackbox.']}
  for j,batch in enumerate(tl):
   seed(a.seed*1000000+epoch*10000+j);orderhash.update(json.dumps(batch['ids'],ensure_ascii=False,separators=(',',':')).encode('utf-8'))
   b=move(batch,a.device)
   observed['bert.']|=BITS[a.arm][0]=='1' and bool(b['text_content_mask'].any())
   observed['audio_project.']|=BITS[a.arm][1]=='1' and bool(b['audio_mask'].any())
   observed['vision_project.']|=BITS[a.arm][2]=='1' and bool(b['vision_mask'].any())
   observed['description_project.']|=any(BITS[a.arm][3+j]=='1' and bool(b['description_available'][:,j].any())for j in [0,1])
   observed['blackbox.']=True
   out=model(b);raw=(out['prediction'].float()-b['y']).abs().mean();groupstart=(j//a.accumulation)*a.accumulation;groupN=min(a.batch_size*a.accumulation,len(tr)-groupstart*a.batch_size);loss=raw*(len(batch['ids'])/float(groupN))
   require(bool(torch.isfinite(loss)),'Nonfinite loss; no samples skipped');loss.backward();total+=float(raw.detach())*len(batch['ids']);seen+=len(batch['ids'])
   if (j+1)%a.accumulation==0 or j+1==len(tl):
    try:norm=torch.nn.utils.clip_grad_norm_([p for n,p in named],1.,error_if_nonfinite=True)
    except RuntimeError as e:
     write(folder/'numerical_failure.json',dict(epoch=epoch,batch=j+1,ids=batch['ids'],error=str(e),bad_parameters=[n for n,p in named if p.grad is not None and not bool(torch.isfinite(p.grad).all())],samples_skipped=False,TEST_used=False));raise
    require(bool(torch.isfinite(norm)),'Nonfinite gradient norm')
    if first_grad is None:first_grad=gradient_check(model,a.arm,observed);write(folder/'first_gradient.json',first_grad)
    opt_step+=1;factor=lr_factor(opt_step,total_steps,a.scheduler,a.warmup_ratio,a.end_lr_factor)
    for group in opt.param_groups:group['lr']=group['initial_lr']*factor
    gradnorms.append(float(norm.detach()));epoch_lrs.append([g['lr']for g in opt.param_groups])
    opt.step()
    if ema is not None:
     ema.update(model);require(ema.update_count==opt_step,'EMA update count differs from TRAIN optimizer steps')
    opt.zero_grad(set_to_none=True)
   if j==0 or (j+1)%100==0:event('train_progress',job_id=a.job_id,epoch=epoch,batch=j+1,batches=len(tl),loss=float(raw.detach()),seconds=time.perf_counter()-t0)
  model.eval()
  rawmet,rawrows,_=prediction_rows(model,vl,a.device,a.dataset)if ema is not None else(None,None,None)
  if rawrows is not None:zipped_csv(folder/'epochs'/('raw_valid_epoch_%03d.csv.gz'%epoch),rawrows)
  with (ema.average_parameters(model)if ema is not None else nullcontext()):
   met,rows,_=prediction_rows(model,vl,a.device,a.dataset);require(met['N']==len(va),'VALID count drift')
   zipped_csv(folder/'epochs'/('valid_epoch_%03d.csv.gz'%epoch),rows)
   chosen=met['MAE']<best-1e-6
   if chosen:
    best=met['MAE'];best_epoch=epoch;left=a.patience;save_checkpoint(folder/'best.pt',model,dict(epoch=epoch,job_id=a.job_id,config=config,selected_weight_state='EMA'if ema is not None else'raw',ema_update_count=ema.update_count if ema is not None else 0,ema_metadata=ema.metadata()if ema is not None else None),frozen)
   else:left-=1
  rec=dict(epoch=epoch,ema_beta=ema.last_beta if ema is not None else None,RAW_VALID_diagnostic_only=rawmet,selection_weight_state='EMA'if ema is not None else'raw',ema_update_count=ema.update_count if ema is not None else 0,TRAIN_MAE=total/seen,TRAIN_objective=total/seen,TRAIN_auxiliary=0.,training_scope=scope_report,VALID=met,optimizer_steps_total=opt_step,gradient_norm_mean=float(np.mean(gradnorms)),gradient_clipped_fraction=float(np.mean(np.asarray(gradnorms)>1.)),learning_rates_last=epoch_lrs[-1],VALID_score_distribution=score_distribution(rows),selected=chosen,epoch_seconds=time.perf_counter()-t0,elapsed_seconds=time.perf_counter()-started,peak_GPU_allocated_GiB=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda')else None)
  history.append(rec);orders[str(epoch)]=orderhash.hexdigest();write(folder/'history.json',history);write(folder/'train_order_SHA_by_epoch.json',orders)
  with(folder/'metrics.jsonl').open('a',encoding='utf-8')as f:f.write(json.dumps(rec,allow_nan=False)+'\n')
  event('epoch',job_id=a.job_id,dataset=a.dataset,arm=a.arm,seed=a.seed,**rec)
  if left<=0:break
 cp=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);apply_last12_blocks(model);audit=restore_checkpoint(model,cp,bert_dir=bert)
 met,rows,feat=prediction_rows(model,vl,a.device,a.dataset,True);old=next(h for h in history if h['epoch']==cp['epoch']);gap=abs(met['MAE']-old['VALID']['MAE']);require(gap<=1e-6,'Selected checkpoint VALID replay failed')
 with gzip.open(folder/'epochs'/('valid_epoch_%03d.csv.gz'%cp['epoch']),'rt',encoding='utf-8')as f:oldrows=list(csv.DictReader(f))
 require([r['id']for r in rows]==[r['id']for r in oldrows],'Selected IDs differ');maxgap=max(abs(r['prediction']-float(o['prediction']))for r,o in zip(rows,oldrows));require(maxgap<=1e-6,'Selected per-example replay mismatch')
 write_csv(folder/'valid_predictions.csv',rows);np.savez_compressed(folder/'valid_representations.npz',**feat)
 trainloader=DataLoader(tr,batch_size=a.eval_batch_size,shuffle=False,num_workers=0,collate_fn=collate_batch);trainmet,trainrows,_=prediction_rows(model,trainloader,a.device,a.dataset);write_csv(folder/'train_predictions.csv',trainrows)
 complete=dict(training_scope=scope_report,conditional_activation=resolved['activation'],base_raw=resolved['base_raw'],loss_protocol=config['loss_protocol'],selected_EMA_metadata=cp.get('ema_metadata'),selected_weight_state=cp.get('selected_weight_state','raw'),selected_ema_update_count=cp.get('ema_update_count',0),preset=a.preset,plan_SHA256=plan_digest,optimizer_steps=opt_step,TRAIN_score_distribution=score_distribution(trainrows),VALID_score_distribution=score_distribution(rows),status='smoke_passed'if a.smoke else'completed',job_id=a.job_id,dataset=a.dataset,arm=a.arm,seed=a.seed,VALID=met,TRAIN_selected_in_sample=trainmet,selected_epoch=int(cp['epoch']),epochs_trained=len(history),parameters=config['parameters'],initial_state_SHA256=initial,checkpoint_SHA256=sha(folder/'best.pt'),full_state_SHA256=audit['full_state_SHA256'],selected_reload_MAE_gap=gap,selected_reload_prediction_max_gap=maxgap,seconds=time.perf_counter()-started,training_performed=True,smoke=a.smoke,TEST_used=False,epoch_predictions_saved=len(history),code_SHA256=config['code_SHA256'],input_mask=BITS[a.arm])
 complete['artifacts_SHA256']={p.relative_to(folder).as_posix():sha(p)for p in folder.rglob('*')if p.is_file()and p.suffix!='.pt'and p.name not in ['COMPLETE.json','SMOKE_COMPLETE.json','FAILED.json']}
 write(folder/'SMOKE_COMPLETE.json'if a.smoke else folder/'COMPLETE.json',complete);event('completed',**complete)

def parser():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',default=str(ROOT/'configs/TRAINING_PLAN.json'));p.add_argument('--preset',required=True);p.add_argument('--resources',required=True);p.add_argument('--dataset',choices=['CH_SIMS','CH_SIMSV2','MOSI'],required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--seed',type=int,default=2026);p.add_argument('--job-id',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--smoke',action='store_true')
 for name,value,typ in [('epochs',32,int),('patience',6,int),('batch-size',4,int),('eval-batch-size',4,int),('accumulation',8,int),('cpu-threads',4,int),('lr',5e-4,float),('bert-lr',2e-5,float),('weight-decay',1e-4,float)]:p.add_argument('--'+name,type=typ,default=value)
 return p
if __name__=='__main__':
 a=parser().parse_args()
 try:main(a)
 except Exception as e:
  f=Path(a.output);f.mkdir(parents=True,exist_ok=True);write(f/'FAILED.json',dict(status='failed',job_id=a.job_id,error=repr(e),traceback=traceback.format_exc(),TEST_used=False));event('failed',job_id=a.job_id,error=repr(e),TEST_used=False);raise

