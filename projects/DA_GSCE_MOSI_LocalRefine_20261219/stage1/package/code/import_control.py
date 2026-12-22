"""Import a pinned slow_head control by full VALID replay, without copying weights."""
import argparse,copy,csv,json,os,shutil,time,traceback
from pathlib import Path
from resources import ROOT,read,write,sha
DEFAULT_PREVIOUS='/root/autodl-tmp/DA_GSCE_MOSI_TrainAudit_20261218_results'

def require(v,message):
 if not v:raise RuntimeError(message)
def reference(seed_value):
 obj=read(ROOT/'configs/CONTROL_REFERENCE.json');require(obj.get('TEST_used')is False and obj['N']==229,'Unexpected control reference scope');return obj['seeds'][str(seed_value)]
def locate_control(seed_value):
 """Pure stdlib probe. Existing wrong SHAs fail; missing files permit fresh fitting."""
 ref=reference(seed_value);roots=[];override=os.environ.get('PREVIOUS_RESULTS')
 if override:roots.append(Path(override)/'runs/MOSI/slow_head'/('seed_'+str(seed_value))/'attempt_001')
 roots.append(Path(ref['origin_checkpoint_path']).parent)
 if ref.get('origin_result_dir'):roots.append(Path(ref['origin_result_dir']))
 seen=set();notes=[]
 for root in roots:
  if str(root)in seen:continue
  seen.add(str(root));cp=root/'best.pt'
  if not cp.is_file():notes.append(dict(path=str(cp),status='missing'));continue
  require(sha(cp)==ref['origin_checkpoint_SHA256'],'Existing control checkpoint SHA differs: '+str(cp))
  missing=[]
  for name,key in [('config.json','origin_config_SHA256'),('COMPLETE.json','origin_complete_SHA256')]:
   p=root/name
   if not p.is_file():missing.append(str(p));continue
   require(sha(p)==ref[key],'Existing control metadata SHA differs: '+str(p))
  if missing:notes.append(dict(path=str(root),status='metadata_missing',missing=missing));continue
  p=root/'valid_predictions.csv'
  if not p.is_file():notes.append(dict(path=str(p),status='missing'));continue
  old=read(root/'COMPLETE.json');cfg=read(root/'config.json')
  require(old['preset']=='slow_head'and int(old['seed'])==seed_value and old.get('TEST_used')is False,'Control source identity differs')
  require(old['full_state_SHA256']==ref['origin_full_state_SHA256']and old['initial_state_SHA256']==ref['initial_state_SHA256'],'Control model-state provenance differs')
  with p.open(encoding='utf-8-sig',newline='')as f:rr=list(csv.DictReader(f))
  verify_rows(rr,ref['rows'],1e-12)
  return dict(available=True,root=str(root.resolve()),checkpoint=str(cp.resolve()),notes=notes)
 return dict(available=False,notes=notes)
def verify_rows(rows,expected,tolerance=1e-6):
 require(len(rows)==len(expected)==229,'Control prediction count must be229')
 require([str(x['id'])for x in rows]==[str(x['id'])for x in expected],'Control VALID order differs')
 for row,other in zip(rows,expected):
  require(abs(float(row['y'])-float(other['y']))<=1e-7,'Control labels differ')
  require(abs(float(row['prediction'])-float(other['prediction']))<=tolerance,'Control prediction differs')

def import_control(a):
 probe=locate_control(a.seed);out=Path(a.output).resolve()
 if not probe['available']:return dict(status='unavailable',seed=a.seed,probe=probe,training_performed=False,TEST_used=False)
 ref=reference(a.seed);source=Path(probe['root']);old=read(source/'COMPLETE.json');cfg=read(source/'config.json');plan=read(a.plan);settings=next(x for x in plan['presets']if x['name']=='slow_head')
 for key in ['epochs','patience','batch_size','accumulation','lr','bert_lr','weight_decay','dropout','scheduler','decay_policy']:
  require(cfg[key]==settings[key],'Control protocol differs for '+key)
 require(not out.exists()or not any(out.iterdir()),'Preserve existing import output: '+str(out));out.mkdir(parents=True,exist_ok=True)
 from common import seed,move,runtime,score,write_csv
 import numpy as np
 import torch
 from torch.utils.data import DataLoader
 from data_cache import CachedDataset,collate_batch
 from receiver_complete import CompleteReceiver
 from modality_model import make_modality_receiver_class
 from checkpoint_io import restore_checkpoint,state_sha
 started=time.perf_counter();runtime(4);resources=read(a.resources);require(resources['status']=='ready_for_real_smoke','Passed resource preflight required');res=resources['datasets']['MOSI'];bert=res['bert']['directory']
 seed(a.seed);cls=make_modality_receiver_class(CompleteReceiver);model=cls(bert,dataset='MOSI',arm='plain_concat',head_width=128,modality_variant='all_sources',gradient_checkpointing=True).to(a.device)
 require(state_sha(model.state_dict())==ref['initial_state_SHA256'],'Current constructor initialization differs from the paired control')
 audit=restore_checkpoint(model,probe['checkpoint'],bert_dir=bert);before=state_sha(model.state_dict());require(before==ref['origin_full_state_SHA256'],'Control restored state differs')
 ds=CachedDataset(res['cache']['path'],'valid','MOSI');loader=DataLoader(ds,batch_size=4,shuffle=False,num_workers=0,collate_fn=collate_batch);rows=[];model.eval()
 with torch.no_grad():
  for batch in loader:
   inputs={k:v for k,v in batch.items()if k not in ['y','unimodal_y','ids','indices','raw_text']};pred=model(move(inputs,a.device))['prediction'].float().cpu().numpy()
   for i,id_value in enumerate(batch['ids']):
    yy=float(batch['y'][i]);pp=float(pred[i]);require(np.isfinite(pp),'Nonfinite control replay');rows.append(dict(id=str(id_value),source_id=str(id_value).split('$_$')[0],y=yy,prediction=pp,absolute_error=abs(yy-pp)))
 verify_rows(rows,ref['rows']);require(state_sha(model.state_dict())==before,'Control replay changed weights')
 met=score([x['y']for x in rows],[x['prediction']for x in rows],'MOSI');met['Acc7']=float((np.rint(np.clip([x['y']for x in rows],-3,3))==np.rint(np.clip([x['prediction']for x in rows],-3,3))).mean())
 require(abs(met['MAE']-ref['VALID']['MAE'])<=1e-6 and abs(met['Corr']-ref['VALID']['Corr'])<=1e-6,'Control metrics replay differs')
 # Keep exact original metadata; the top-level current receipt is an import wrapper.
 shutil.copyfile(source/'config.json',out/'ORIGIN_config.json');shutil.copyfile(source/'COMPLETE.json',out/'ORIGIN_COMPLETE.json')
 for name in ['sample_order.csv','train_order_SHA_by_epoch.json','history.json','train_predictions.csv']:
  if(source/name).is_file():shutil.copyfile(source/name,out/name)
 codes={p.relative_to(ROOT).as_posix():sha(p)for p in sorted((ROOT/'code').glob('*.py'))}
 wrapper=dict(cfg);wrapper.update(preset='slow_head',seed=a.seed,job_id=a.job_id,output=str(out),plan_SHA256=sha(Path(a.plan)),code_SHA256=codes,metadata_wrapper_only=True,training_performed=False,imported_control=True,actual_training_plan_SHA256=ref['origin_plan_SHA256'],actual_training_code_SHA256=old['code_SHA256'],checkpoint_reference=probe['checkpoint'],current_importer_code_SHA256=codes,origin_config_SHA256=ref['origin_config_SHA256'],origin_complete_SHA256=ref['origin_complete_SHA256'],TEST_used=False)
 write(out/'config.json',wrapper);write_csv(out/'valid_predictions.csv',rows)
 replay=dict(status='passed',N=229,checkpoint_SHA256=ref['origin_checkpoint_SHA256'],full_state_SHA256=before,state_after_SHA256=state_sha(model.state_dict()),prediction_max_abs_gap=max(abs(float(x['prediction'])-float(y['prediction']))for x,y in zip(rows,ref['rows'])),labels_or_ids_passed_to_model=False,training_performed=False,TEST_used=False,restoration=audit)
 write(out/'CONTROL_REPLAY.json',replay)
 complete=dict(status='completed',job_id=a.job_id,preset='slow_head',seed=a.seed,dataset='MOSI',arm='all_sources',training_performed=False,imported_control=True,selected_weight_state='raw',VALID=met,TRAIN_selected_in_sample=old.get('TRAIN_selected_in_sample'),selected_epoch=old['selected_epoch'],epochs_trained=old['epochs_trained'],parameters=old['parameters'],initial_state_SHA256=old['initial_state_SHA256'],checkpoint_reference=probe['checkpoint'],checkpoint_SHA256=ref['origin_checkpoint_SHA256'],full_state_SHA256=before,seconds=time.perf_counter()-started,original_training_seconds=old['seconds'],selected_reload_prediction_max_gap=replay['prediction_max_abs_gap'],selected_reload_MAE_gap=abs(met['MAE']-ref['VALID']['MAE']),plan_SHA256=sha(Path(a.plan)),code_SHA256=codes,actual_training_plan_SHA256=ref['origin_plan_SHA256'],actual_training_code_SHA256=old['code_SHA256'],control_reference_SHA256=sha(ROOT/'configs/CONTROL_REFERENCE.json'),origin_complete_SHA256=ref['origin_complete_SHA256'],origin_config_SHA256=ref['origin_config_SHA256'],TEST_used=False)
 complete['artifacts_SHA256']={p.relative_to(out).as_posix():sha(p)for p in out.rglob('*')if p.is_file()}
 write(out/'COMPLETE.json',complete);return complete

def main(a):
 try:
  result=import_control(a);print(json.dumps(result,ensure_ascii=False),flush=True);return 0 if result['status']=='completed'else 3
 except Exception as e:
  out=Path(a.output);out.mkdir(parents=True,exist_ok=True);write(out/'CONTROL_IMPORT_FAILED.json',dict(status='failed',error=repr(e),traceback=traceback.format_exc(),training_performed=False,TEST_used=False));raise
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--resources',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',required=True);p.add_argument('--job-id',required=True);p.add_argument('--plan',default=str(ROOT/'configs/TRAINING_PLAN.json'));p.add_argument('--device',default='cuda:0');raise SystemExit(main(p.parse_args()))
