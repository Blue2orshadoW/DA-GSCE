"""Fixed nine-job evidence orchestration and figure-source export. No training."""
import argparse,concurrent.futures,os,subprocess,sys,time,tarfile,statistics
from pathlib import Path
from closure_support import *

def metric(ds,y,p):
 import numpy as np
 y=np.asarray(y,np.float64);p=np.asarray(p,np.float64)
 return dict(N=len(y),MAE=float(abs(y-p).mean()),Corr=float(np.corrcoef(y,p)[0,1])if np.std(y)>0 and np.std(p)>0 else None,Acc3=float((np.rint(np.clip(y,-1,1))==np.rint(np.clip(p,-1,1))).mean())if ds=='MOSI'else float((np.searchsorted([-.1,.1],y,side='left')==np.searchsorted([-.1,.1],p,side='left')).mean()))

def build_tables(out):
 import numpy as np
 r=register();cases=[];runs=[];fun=[];effects=[];curves=[];all_complete=True
 for task in r['jobs']:
  base=out/'jobs'/task['job_id'];marker=base/'COMPLETE.json'
  if not marker.is_file():all_complete=False;continue
  c=read(marker);require(c['evidence_registration_SHA256']==sha(REG)and c['N']==task['N'],'Existing job from another protocol');folder=out/c['artifact_dir']
  for rel,h in c['files_SHA256'].items():require(sha(folder/rel)==h,'Evidence artifact changed '+task['job_id']+'/'+rel)
  summary=read(folder/'summary.json');runs.append(summary)
  rr=[json.loads(v)for v in(folder/'per_example.jsonl').read_text(encoding='utf8').splitlines()if v]
  require(len(rr)==task['N'],'Incomplete TEST records');sources=rows(folder/'source_interventions.csv');require(len(sources)==task['N']*32,'All 32 formed-source states required')
  for z in rr:
   f=z['fine_certificate'];w=z['coarse_K_in_fine_backgrounds']['witness'];flip=False;candidate=bool(z['coarse_K_verified']and z['coarse_K_in_fine_backgrounds']['counterexamples']>0);native_refuted=bool(candidate and w and w.get('native_refutes')is True)
   if w:
    native=w['native_raw_score'];cat=int(np.rint(np.clip(native,-1,1)))if task['dataset']=='MOSI'else(-1 if native<=-.1 else 0 if native<=.1 else 1);flip=cat!=f['category']
   cases.append(dict(dataset=task['dataset'],seed=task['seed'],id=z['id'],y=z['target_y'],prediction_native=z['prediction_native'],locked_prediction=z['locked_TEST_prediction'],absolute_error=abs(z['target_y']-z['prediction_native']),units=z['units_present'],S_size=len(f['S']),S_status=f['S_status'],K_size=len(f['K']),K_status=f['K_status'],D_size=len(f['D'])if f['D_solver_result']['found']else None,D_status=f['D_status'],D_budget_exhausted=f['D_solver_result']['budget_exhausted'],D_joint_verified=f['D_status']=='minimum_cardinality_verified'and len(f['D'])>=2,coupled_K_fraction=z['K_bound_control']['coupled']['fraction'],independent_K_fraction=z['K_bound_control']['independent_neuron']['fraction'],coarse_K_trace_refinement_candidate=candidate,coarse_K_native_refinement_refuted=native_refuted,coarse_K_refinement_unresolved=bool(candidate and not native_refuted),returned_counterexample_class_flip=bool(native_refuted and flip),returned_counterexample_strength_only=bool(native_refuted and not flip),native_trace_gap_q=z['fine_native_trace_max_abs_gap'],trace_states=z['finite_check']['states'],native_reference_states=z['fine_native_reference_states'],solver_score_states=z['solver_query_counts'].get('score_states',0),solver_score_calls=z['solver_query_counts'].get('score_calls',0),solver_completion_bounds=z['solver_query_counts'].get('completion_bounds',0),solver_removal_bounds=z['solver_query_counts'].get('removal_bounds',0),D_solver_readouts=f['D_solver_result']['counts'].get('readouts',0),D_solver_bound_evaluations=f['D_solver_result']['counts'].get('bound_evaluations',0),seconds=z['seconds']))
  for method in ['SCD','LOO_additive','score_IG_additive']:
   mm=[m for z in rr for m in z['methods']if m['method']==method];n=sum(x['native_states']for x in mm);fun.append(dict(dataset=task['dataset'],seed=task['seed'],method=method,N=len(rr),native_states=n,score_MAE_q=sum(x['sum_abs_error']for x in mm)/n,max_error_q=max(x['max_abs_error']for x in mm),native_scale=rr[0]['native_scale'],comparison='same fixed native joint-state library; additive reconstruction controls'))
  for state in range(32):
   ss=[x for x in sources if int(x['state_id'])==state];y=[float(x['y'])for x in ss];pred=[float(x['native_score'])for x in ss];delta=np.asarray([abs(float(x['y'])-float(x['native_score']))-abs(float(x['y'])-float(x['factual_native']))for x in ss]);m=metric(task['dataset'],y,pred)
   effects.append(dict(dataset=task['dataset'],seed=task['seed'],state_id=state,requested_bits=ss[0]['requested_bits'],kept_sources=ss[0]['kept_sources'],**m,MAE_delta_state_minus_factual=float(delta.mean()),state_better_N=int((delta< -1e-4).sum()),state_worse_N=int((delta>1e-4).sum()),near_zero_N=int((abs(delta)<=1e-4).sum()),sum_error_reduction=float(-delta[delta<0].sum()),sum_error_increase=float(delta[delta>0].sum()),scope='fixed formed-evidence input intervention; no retraining',descriptive_near_zero_native_threshold=1e-4))
 writecsv(out/'DIAGNOSIS_PER_CASE.csv',cases);writecsv(out/'FUNCTIONAL_REPLAY_PER_RUN.csv',fun);writecsv(out/'FORMED_INPUT_INTERVENTIONS_PER_RUN.csv',effects)
 averages=[]
 for ds in ['CH_SIMS','CH_SIMSV2','MOSI']:
  for state in range(32):
   a=[v for v in effects if v['dataset']==ds and v['state_id']==state]
   if not a:continue
   q=dict(dataset=ds,state_id=state,requested_bits=a[0]['requested_bits'],kept_sources=a[0]['kept_sources'],n_seeds=len(a),N_per_seed=a[0]['N'],scope='fixed formed-evidence intervention; not a trained modality ablation')
   for k in ['MAE','Corr','Acc3','MAE_delta_state_minus_factual']:
    values=[v[k]for v in a if v[k]is not None];q[k+'_mean']=statistics.mean(values)if values else None;q[k+'_sample_SD']=statistics.stdev(values)if len(values)>1 else None
   averages.append(q)
 writecsv(out/'FORMED_INPUT_INTERVENTIONS_MEAN_SD.csv',averages)
 flat=[dict(job_id=s['job_id'],dataset=s['dataset'],seed=s['seed'],N=s['N'],epsilon_q=s['epsilon_q'],max_native_trace_gap_q=s['max_native_trace_gap_q'],native_reference_states=s['native_reference_states'],finite_trace_states=s['exhaustive_trace_states'],diagnostic_replay_native_states=s['diagnostic_replay_native_states'],additional_factual_and_TRAIN_QA_native_head_states=s['additional_factual_and_TRAIN_QA_native_head_states'],total_native_head_state_evaluations=s['total_native_head_state_evaluations'],seconds=s['seconds'],peak_GPU_allocated_GiB=s['peak_GPU_allocated_GiB'],text_rows_available=s['text_rows_available'],S_status_counts=json.dumps(s['S_status_counts']),K_status_counts=json.dumps(s['K_status_counts']),D_status_counts=json.dumps(s['D_status_counts']))for s in runs];writecsv(out/'EVIDENCE_PER_RUN.csv',flat)
 return dict(status='completed_fixed9_TEST_evidence'if all_complete and len(runs)==9 else'partial_or_failed',jobs_completed=len(runs),expected_jobs=9,model_sample_records=sum(s['N']for s in runs),training_performed=False,new_model_selection=False,epsilon_grid_run=False,D_budget_grid_run=False,scope='full TEST S/K/D, native-reference replay, bounds, fine-background witnesses and formed-source interventions; no new predictive training',evidence_registration_SHA256=sha(REG))

def collect(out):
 out=Path(out);status=build_tables(out);dump(out/'FINAL_EVIDENCE_STATUS.json',status);main=out/'DA_GSCE_TestEvidenceClosure_review.tar.gz';trace=out/'DA_GSCE_TestEvidenceClosure_traces.tar.gz'
 with tarfile.open(main,'w:gz')as t:
  for folder in [ROOT/'code',ROOT/'diagnosis_lib',ROOT/'configs',ROOT/'scripts']:
   for p in folder.rglob('*'):
    if p.is_file()and'__pycache__'not in p.parts and p.suffix not in ['.pyc','.npz']:t.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
  for p in (ROOT/'QA').glob('*.json'):
   t.add(p,arcname='QA/'+p.name,recursive=False)
  for p in out.iterdir():
   if p.is_file()and p.suffix in ['.csv','.json']and p.name!='COLLECTION_RECEIPT.json':t.add(p,arcname='outputs/'+p.name,recursive=False)
  for p in(out/'logs').glob('*'):
   if p.is_file():t.add(p,arcname='outputs/'+str(p.relative_to(out)),recursive=False)
  for task in register()['jobs']:
   marker=out/'jobs'/task['job_id']/'COMPLETE.json'
   if not marker.is_file():continue
   t.add(marker,arcname='outputs/'+str(marker.relative_to(out)),recursive=False)
   folder=out/read(marker)['artifact_dir']
   for p in folder.rglob('*'):
    if p.is_file()and p.suffix!='.npz':t.add(p,arcname='outputs/'+str(p.relative_to(out)),recursive=False)
 with tarfile.open(trace,'w:gz')as t:
  for task in register()['jobs']:
   marker=out/'jobs'/task['job_id']/'COMPLETE.json'
   if not marker.is_file():continue
   folder=out/read(marker)['artifact_dir']
   for n in ['trace_coefficients.npz','trace_coefficients_manifest.json']:
    p=folder/n;t.add(p,arcname='outputs/'+str(p.relative_to(out)),recursive=False)
  t.add(REG,arcname='configs/FROZEN_EVIDENCE_TASKS.json',recursive=False)
 receipt=dict(status=status['status'],main=dict(path=str(main),bytes=main.stat().st_size,SHA256=sha(main)),derived_traces=dict(path=str(trace),bytes=trace.stat().st_size,SHA256=sha(trace)),no_original_data_or_full_weights_included=True,training_performed=False)
 dump(out/'COLLECTION_RECEIPT.json',receipt);print(json.dumps(dict(event='archives_ready',**receipt)),flush=True)

def main(a):
 out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
 if a.command=='collect':collect(out);return
 if a.command=='preflight':preflight(a.final_root,a.result_root,out/'PRECHECK.json',a.inventory_only);print('Evidence preflight complete; no model inference performed');return
 r=register();lock=out/'ACTIVE.lock';fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 try:
  preflight(a.final_root,a.result_root,out/'PRECHECK.json');dump(out/'STATUS.json',dict(status='fixed_evidence_running',training_performed=False,evidence_registration_SHA256=sha(REG)))
  def lane(gpu,jobs):
   for j in jobs:
    done=out/'jobs'/j['job_id']/'COMPLETE.json'
    if done.is_file():
     c=read(done);require(c['evidence_registration_SHA256']==sha(REG)and c['checkpoint_SHA256']==j['checkpoint_SHA256']and c['N']==j['N'],'Old evidence marker differs');print(json.dumps(dict(event='completed_job_reused',job=j['job_id'])),flush=True);continue
    log=out/'logs'/(j['job_id']+'.log');log.parent.mkdir(parents=True,exist_ok=True);env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1')
    cmd=[sys.executable,str(ROOT/'code/explain_job.py'),'--job',j['job_id'],'--final-root',a.final_root,'--result-root',a.result_root,'--preflight',str(out/'PRECHECK.json'),'--output',str(out),'--device','cuda:0']
    print(json.dumps(dict(event='evidence_started',job=j['job_id'],gpu=gpu,log=str(log))),flush=True)
    with log.open('w',encoding='utf8')as f:p=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,cwd=str(ROOT))
    require(p.returncode==0,'Evidence worker failed: '+str(log));print(json.dumps(dict(event='evidence_completed',job=j['job_id'],N=j['N'])),flush=True)
  with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpus))as pool:
   futures=[pool.submit(lane,g,r['jobs'][i::len(a.gpus)])for i,g in enumerate(a.gpus)]
   for f in futures:f.result()
  dump(out/'STATUS.json',dict(status='completed_fixed9_TEST_evidence',evidence_registration_SHA256=sha(REG),training_performed=False))
 except Exception as e:dump(out/'STATUS.json',dict(status='partial_or_failed',error=repr(e),training_performed=False));raise
 finally:lock.unlink();collect(out)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['preflight','run','collect']);p.add_argument('--final-root',default=os.environ.get('FINAL_TEST_ROOT','/root/DA_GSCE_FiveSlotFinalTest_20261211'));p.add_argument('--result-root',default=os.environ.get('FINAL_TEST_RESULTS','/root/autodl-tmp/DA_GSCE_FiveSlotFinalTest_20261211_results'));p.add_argument('--output',default=os.environ.get('EVIDENCE_OUTPUT','/root/autodl-tmp/DA_GSCE_TestEvidenceClosure_20261211_results'));p.add_argument('--gpus',nargs='+',default=['0','1']);p.add_argument('--inventory-only',action='store_true');main(p.parse_args())