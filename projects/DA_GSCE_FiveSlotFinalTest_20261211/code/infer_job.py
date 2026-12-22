"""Internal immutable inference worker; never opens TEST target arrays."""
import argparse,time
from pathlib import Path
from ft_support import *

def main(a):
 import numpy as np,torch
 from torch.utils.data import DataLoader
 setup()
 from receiver_complete import CompleteReceiver
 from checkpoint_io import restore_checkpoint
 from ablation_model import make_masked_receiver_class
 from test_data import valid_dataset,TestFeatures,collate_batch,valid_transform_check
 r=register();j=next(x for x in r['jobs']if x['job_id']==a.job);resources=read(a.resources);require(resources['registration_SHA256']==sha(REG),'Preflight registration drift');asset=resources['datasets'][j['dataset']];jr=resources['jobs'][j['job_id']];p=read(ROOT/j['reference']/'protocol.json');c=read(ROOT/j['reference']/'complete.json')
 torch.set_num_threads(a.cpu_threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 require(torch.cuda.is_available()or a.device=='cpu','CUDA not available')
 parent=CompleteReceiver if j['variant']=='with_description'else make_masked_receiver_class(CompleteReceiver)
 model=parent(jr['bert'],j['dataset'],'plain_concat',head_width=128,gradient_checkpointing=True)
 restore=restore_checkpoint(model,jr['checkpoint'],bert_dir=jr['bert']);require(restore['full_state_SHA256']==c['full_state_SHA256'],'Loaded state differs from frozen run')
 for v in model.parameters():v.requires_grad_(False)
 model.to(a.device).eval();adapter_qa=valid_transform_check(j['dataset'],asset)if a.stage=='valid'else None;dataset=valid_dataset(j['dataset'],asset['cache'])if a.stage=='valid'else TestFeatures(j['dataset'],asset,r['assets'][j['dataset']])
 folder=Path(a.output)/a.stage/j['job_id'];folder.mkdir(parents=True,exist_ok=True);result=[];started=time.perf_counter()
 loader=DataLoader(dataset,batch_size=int(p['eval_batch_size']),shuffle=False,num_workers=0,collate_fn=collate_batch)
 with torch.no_grad():
  for bi,batch in enumerate(loader):
   # Hard inference allow-list: no annotation or ID participates in forward.
   keys=['text_ids','attention_mask','token_type_ids','text_content_mask','audio','audio_mask','vision','vision_mask','description','description_available']
   inputs={k:batch[k].to(a.device)for k in keys};require('y'not in inputs and 'unimodal_y'not in inputs,'Target leak')
   out=model(inputs);pred=out['prediction'].detach().cpu().double().numpy();alpha=out['alpha'].detach().cpu().numpy()
   require(np.isfinite(pred).all(),'Nonfinite prediction')
   if j['variant']=='without_description':require(not out['evidence']['description_available'].any()and not out['evidence']['description'].any()and not out['alpha'].any(),'Without-description forward did not mask every description path')
   for i,sid in enumerate(batch['ids']):
    av=batch['description_available'][i].numpy().astype(bool);effective=out['evidence']['description_available'][i].cpu().numpy().astype(bool)
    row=dict(id=sid,prediction=float(pred[i]),GA_input_available=bool(av[0]),GV_input_available=bool(av[1]),GA_effective_available=bool(effective[0]),GV_effective_available=bool(effective[1]),description_fallback=bool(not av.any()),T_available=bool(batch['text_content_mask'][i].any()),A_available=bool(batch['audio_mask'][i].any()),V_available=bool(batch['vision_mask'][i].any()),alpha_GA=float(alpha[i,0]),alpha_GV=float(alpha[i,1]))
    if a.stage=='valid':row['y']=float(batch['y'][i])
    result.append(row)
   if bi==0 or(bi+1)%50==0:print(json.dumps(dict(event='inference_progress',stage=a.stage,job=a.job,rows=len(result),N=len(dataset))),flush=True)
 require(len(result)==len(dataset)and len({x['id']for x in result})==len(result),'Incomplete inference')
 report=dict(status='completed',registration_SHA256=sha(REG),resources_SHA256=sha(a.resources),job_id=a.job,stage=a.stage,N=len(result),checkpoint_SHA256=j['checkpoint_SHA256'],full_state_SHA256=restore['full_state_SHA256'],seconds=time.perf_counter()-started,TEST_labels_materialized=False,training_performed=False,weight_updates=0,device=a.device,selected_epoch=c['selected_epoch'],registered_parameters=p['parameters']['registered'],trained_parameters=p['parameters']['trainable'],peak_GPU_GiB=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda')else 0)
 if a.stage=='valid':
  ref=csvrows(ROOT/j['reference']/'valid_predictions.csv');require([x['id']for x in ref]==[x['id']for x in result],'VALID ID order drift')
  old=np.asarray([float(x['prediction'])for x in ref]);new=np.asarray([x['prediction']for x in result]);y=np.asarray([x['y']for x in result]);yy=np.asarray([float(x['y'])for x in ref]);require(np.array_equal(y,yy),'VALID label version mismatch')
  gap=float(abs(old-new).max());maegap=abs(float(abs(y-new).mean())-float(abs(y-old).mean()));require(gap<=r['VALID_prediction_tolerance_native']and maegap<=r['VALID_MAE_tolerance'],'VALID numerical replay failed')
  report.update(max_prediction_gap=gap,MAE_gap=maegap,VALID_passed=True,VALID_adapter_equivalence=adapter_qa)
 else:require(dataset.target_arrays_materialized is False,'TEST target materialized during inference')
 writecsv(folder/'predictions.csv',result);report['predictions_SHA256']=sha(folder/'predictions.csv');dump(folder/'COMPLETE.json',report);print('COMPLETE '+json.dumps(report),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',required=True);p.add_argument('--stage',choices=['valid','test'],required=True);p.add_argument('--resources',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--cpu-threads',type=int,default=4);a=p.parse_args()
 if a.stage=='test':require(__import__('os').environ.get('FROZEN_FINAL_TEST_CHILD_AUTH')=='EXPLICIT_USER_RUN','TEST worker cannot run without the explicit final-run orchestrator')
 main(a)