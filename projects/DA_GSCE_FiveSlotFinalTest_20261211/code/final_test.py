"""Single frozen final TEST confirmation. Default preflight never parses TEST PKL.
No optimizer, model selection, threshold fitting, or training is implemented.
"""
import argparse,concurrent.futures,os,subprocess,sys,time,tarfile,statistics
from pathlib import Path
from ft_support import *

def metrics(ds,y,p):
 import numpy as np
 y=np.asarray(y,np.float64);p=np.asarray(p,np.float64)
 out=dict(N=len(y),MAE=float(abs(y-p).mean()),Corr=float(np.corrcoef(y,p)[0,1])if np.std(y)>0 and np.std(p)>0 else None)
 out['Acc3']=float((np.rint(np.clip(y,-1,1))==np.rint(np.clip(p,-1,1))).mean())if ds=='MOSI'else float((np.searchsorted([-.1,.1],y,side='left')==np.searchsorted([-.1,.1],p,side='left')).mean())
 return out

def collect(out):
 out=Path(out);archive=out/'DA_GSCE_FiveSlotFinalTest_review.tar.gz';members=[]
 for folder in [ROOT/'code',ROOT/'scripts',ROOT/'configs',ROOT/'reference',ROOT/'QA',out]:
  for p in folder.rglob('*'):
   if not p.is_file()or '__pycache__'in p.parts or p.suffix in ['.pyc','.pt','.pth','.pkl','.npz']or p.name in [archive.name,'COLLECTION_RECEIPT.json','ACTIVE.lock']:continue
   if str(p).startswith(str(out)):name='outputs/'+str(p.relative_to(out)).replace('\\','/')
   else:name=str(p.relative_to(ROOT)).replace('\\','/')
   members.append((p,name))
 with tarfile.open(archive,'w:gz')as t:
  for p,n in members:t.add(p,arcname=n,recursive=False)
 receipt=dict(archive=str(archive),bytes=archive.stat().st_size,SHA256=sha(archive),status=read(out/'STATUS.json').get('status')if(out/'STATUS.json').is_file()else'preflight_only',original_data_weights_BERT_excluded=True)
 dump(out/'COLLECTION_RECEIPT.json',receipt);print(json.dumps(dict(event='archive_ready',**receipt)),flush=True)

def phase(stage,resources,out,gpus):
 r=register();reports=[]
 def lane(gpu,jobs):
  rr=[]
  for j in jobs:
   folder=out/stage/j['job_id'];done=folder/'COMPLETE.json'
   if done.is_file():
    z=read(done);p0=read(ROOT/j['reference']/'protocol.json');expected_N=p0['valid_N']if stage=='valid'else r['assets'][j['dataset']]['TEST_N'];require(z.get('registration_SHA256')==sha(REG)and z.get('resources_SHA256')==sha(resources)and z.get('job_id')==j['job_id']and z.get('stage')==stage and z.get('N')==expected_N and z.get('full_state_SHA256')==j['full_state_SHA256']and z['checkpoint_SHA256']==j['checkpoint_SHA256']and sha(folder/'predictions.csv')==z['predictions_SHA256']and(stage!='valid'or z.get('VALID_passed')is True),'Existing inference artifact changed or incomplete');rr.append(z);continue
   log=out/'logs'/(stage+'__'+j['job_id']+'.log');log.parent.mkdir(parents=True,exist_ok=True)
   cmd=[sys.executable,str(ROOT/'code/infer_job.py'),'--job',j['job_id'],'--stage',stage,'--resources',str(resources),'--output',str(out),'--device','cuda:0']
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1')
   if stage=='test':env['FROZEN_FINAL_TEST_CHILD_AUTH']='EXPLICIT_USER_RUN'
   print(json.dumps(dict(event='inference_started',stage=stage,job=j['job_id'],gpu=str(gpu),log=str(log))),flush=True)
   with log.open('w',encoding='utf8')as f:p=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,cwd=str(ROOT))
   require(p.returncode==0,'Inference failed: '+str(log));z=read(done);rr.append(z)
   print(json.dumps(dict(event='inference_completed',stage=stage,job=j['job_id'],N=z['N'],seconds=z['seconds'])),flush=True)
  return rr
 with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus))as pool:
  futures=[pool.submit(lane,g,r['jobs'][i::len(gpus)])for i,g in enumerate(gpus)]
  for f in futures:reports.extend(f.result())
 require(len(reports)==18,'All eighteen frozen jobs required');return reports

def score_all(resources,out):
 import numpy as np
 from test_data import score_targets
 r=register();assets=read(resources);sealed={}
 for j in r['jobs']:
  f=out/'test'/j['job_id'];z=read(f/'COMPLETE.json');require(z.get('registration_SHA256')==sha(REG)and z.get('resources_SHA256')==sha(resources)and z['TEST_labels_materialized']is False and sha(f/'predictions.csv')==z['predictions_SHA256'],'Unsealed or labeled inference');sealed[j['job_id']]=z['predictions_SHA256']
 dump(out/'PREDICTIONS_SEALED_BEFORE_TARGETS.json',dict(registration_SHA256=sha(REG),predictions_SHA256=sealed,TEST_target_arrays_materialized=False,training_performed=False))
 targets={}
 for ds,a in r['assets'].items():targets[ds]=score_targets(ds,assets['datasets'][ds],a,authorize=True)
 per=[];predmaps={}
 for j in r['jobs']:
  rr=csvrows(out/'test'/j['job_id']/'predictions.csv');ids,y=targets[j['dataset']];require(list(ids)==[x['id']for x in rr],'Scoring TEST ID order drift')
  p=np.asarray([float(x['prediction'])for x in rr]);m=metrics(j['dataset'],y,p);predmaps[j['job_id']]=(p,y)
  z=read(out/'test'/j['job_id']/'COMPLETE.json');per.append(dict(dataset=j['dataset'],variant=j['variant'],seed=j['seed'],**m,registered_parameters=z['registered_parameters'],trained_parameters=z['trained_parameters'],selected_epoch=z['selected_epoch'],seconds=z['seconds'],peak_GPU_GiB=z['peak_GPU_GiB'],description_fallback_N=sum(x['description_fallback']=='True'for x in rr),checkpoint_SHA256=j['checkpoint_SHA256']))
  scored=[dict(x,y=float(y[i]),absolute_error=abs(float(y[i])-float(p[i])))for i,x in enumerate(rr)];writecsv(out/'scored_predictions'/(j['job_id']+'.csv'),scored)
 writecsv(out/'TEST_PER_RUN.csv',per)
 def stats(rr,key):
  v=[float(x[key])for x in rr if x[key]is not None];return (statistics.mean(v),statistics.stdev(v))if len(v)>1 else((v[0],0.)if v else(None,None))
 main=[];abl=[];paired=[]
 for ds in r['assets']:
  a=[x for x in per if x['dataset']==ds and x['variant']=='with_description'];b=[x for x in per if x['dataset']==ds and x['variant']=='without_description'];row=dict(dataset=ds,N_per_seed=r['assets'][ds]['TEST_N'],n_seeds=3,receiver='frozen_five_slot_plain_concat')
  for k in ['MAE','Corr','Acc3']:row[k+'_mean'],row[k+'_sample_SD']=stats(a,k)
  row.update(registered_parameters=a[0]['registered_parameters'],trained_parameters=a[0]['trained_parameters'],selected_epochs=';'.join(str(x['selected_epoch'])for x in sorted(a,key=lambda x:x['seed'])));main.append(row)
  z=dict(dataset=ds,N_per_seed=r['assets'][ds]['TEST_N'],n_paired_seeds=3)
  for k in ['MAE','Corr','Acc3']:
   z['with_'+k+'_mean'],z['with_'+k+'_sample_SD']=stats(a,k);z['without_'+k+'_mean'],z['without_'+k+'_sample_SD']=stats(b,k)
  delta=[]
  for seed in [2026,2027,2028]:
   p,y=predmaps[ds+'__with_description__'+str(seed)];p0,y0=predmaps[ds+'__without_description__'+str(seed)];require(np.array_equal(y,y0),'Paired target mismatch');d=abs(y-p0)-abs(y-p);delta.append(float(d.mean()))
   for i,sid in enumerate(targets[ds][0]):paired.append(dict(dataset=ds,seed=seed,id=str(sid),with_prediction=float(p[i]),without_prediction=float(p0[i]),y=float(y[i]),error_without_minus_with=float(d[i])))
  z['MAE_benefit_without_minus_with_mean']=statistics.mean(delta);z['MAE_benefit_sample_SD']=statistics.stdev(delta);abl.append(z)
 writecsv(out/'TABLE_MAIN_TEST.csv',main);writecsv(out/'TABLE_DESCRIPTION_TRAINING_ABLATION_TEST.csv',abl);writecsv(out/'PAIRED_TEST_ERRORS.csv',paired)
 return per

def main(a):
 out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True);resources=out/'PRECHECK.json'
 if a.command=='collect':collect(out);return
 if a.command=='preflight':check_assets(resources,a.inventory_only);print('Preflight completed. TEST PKL not deserialized; no TEST inference.');return
 require(a.command in ['valid-only','evaluate'],'Unknown command')
 if a.command=='evaluate':require(a.authorize_final_test,'Run evaluate only with --authorize-final-test; TEST remains locked otherwise')
 if(out/'STATUS.json').is_file()and read(out/'STATUS.json').get('status')=='final_TEST_completed_frozen18':
  register();require(read(out/'STATUS.json').get('registration_SHA256')==sha(REG),'Completed results belong to a different frozen registration; preserve them and use a new output directory');print('Frozen final results already completed; no repeated TEST evaluation');collect(out);return
 lock=out/'ACTIVE.lock';fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  resources_obj=check_assets(resources)
  dump(out/'STATUS.json',dict(status='VALID_replay_running',registration_SHA256=sha(REG),TEST_started=False,training_performed=False))
  reports=phase('valid',resources,out,a.gpus);require(all(x.get('VALID_passed')for x in reports),'VALID gate failed')
  dump(out/'ALL_18_VALID_PASSED.json',dict(status='passed',N_jobs=18,reports=reports,TEST_labels_read=False))
  if a.command=='valid-only':dump(out/'STATUS.json',dict(status='VALID_replay_completed_TEST_locked',TEST_started=False));return
  dump(out/'STATUS.json',dict(status='frozen_TEST_inference_running',registration_SHA256=sha(REG),TEST_started=True,model_selection=False,training_performed=False))
  phase('test',resources,out,a.gpus);score_all(resources,out)
  dump(out/'STATUS.json',dict(status='final_TEST_completed_frozen18',registration_SHA256=sha(REG),N_jobs=18,training_performed=False,TEST_for_model_selection=False,targets_used_only_after_predictions_sealed=True,scope='prediction confirmation and matched description-training ablation; not new modality ablations or sensitivity analysis'))
 except Exception as e:
  dump(out/'FAILURE.json',dict(error=repr(e),training_performed=False));dump(out/'STATUS.json',dict(status='partial_or_failed_final_TEST_not_complete',error=repr(e),training_performed=False,TEST_for_model_selection=False));raise
 finally:
  lock.unlink();collect(out)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['preflight','valid-only','evaluate','collect']);p.add_argument('--output',default=os.environ.get('OUTPUT_DIR',str(ROOT/'outputs/final_confirmation')));p.add_argument('--inventory-only',action='store_true');p.add_argument('--authorize-final-test',action='store_true');p.add_argument('--gpus',nargs='+',default=['0','1']);main(p.parse_args())