"""Run the single predeclared conditional encoder12 candidate, one GPU job at a time."""
import hashlib,json,os,subprocess,time
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
PYTHON=Path(r'F:\chrome\CMU-MOSEI-part\v21_design_review_20261011\v58_experiment_restructure_20261029\gpu_env\Scripts\python.exe')

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def event(stage,**kw):
 v=dict(stage=stage,time=time.strftime('%Y-%m-%d %H:%M:%S'),TEST_used=False,**kw);p=BASE/'STAGE4_RUNNER_STATUS.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(t,p);print(json.dumps(v,ensure_ascii=True),flush=True)
def checked_source():
 for rel,h in read(BASE/'IMPLEMENTATION_SHA256.json')['files'].items():
  if sha(BASE/rel.replace('\\','/'))!=h:raise ValueError('Frozen stage4 source changed '+rel)
 for name in ['CPU_LAST12_QA_TORCH19.json','CPU_LAST12_QA_TORCH28.json']:
  q=read(BASE/name)
  if q['status']!='passed' or q['tests_run']!=7:raise ValueError('Stage3 CPU QA incomplete')
 plan=read(BASE/'package/configs/LOCAL_LAST12_PLAN.json');a=plan['activation']
 for pathkey,hkey in [('six_case_decision_path','six_case_decision_SHA256'),('five_case_decision_path','five_case_decision_SHA256'),('root_registration_path','root_registration_SHA256'),('predeclaration_path','predeclaration_SHA256')]:
  if sha(Path(a[pathkey]))!=a[hkey]:raise ValueError('Conditional provenance drift '+pathkey)
 decision=read(a['six_case_decision_path'])
 if decision['status']!='complete_single_seed_conditional_screen' or decision['outcome']!='not_qualified' or decision['qualifies_registered_gate_versus_slow_head']:raise ValueError('Conditional encoder12 activation not allowed')
 if read(ROOT/'stage3/STAGE3_RUNNER_STATUS.json')['stage']!='all_stage3_completed':raise ValueError('Earlier GPU jobs not completed')
 return plan
plan=checked_source();results=[]
try:
 for smoke in [True,False]:
  checked_source();folder=BASE/('smoke'if smoke else'runs')/'last12_blocks_seed2026';folder.parent.mkdir(parents=True,exist_ok=True)
  if folder.exists():raise RuntimeError('Preserve existing output '+str(folder))
  log=BASE/(('smoke_'if smoke else'')+'last12_blocks_seed2026.log')
  argv=[str(PYTHON),'-u','-B',str(BASE/'package/code/train_targeted.py'),'--plan',str(BASE/'package/configs/LOCAL_LAST12_PLAN.json'),'--preset','last12_blocks','--resources',str(ROOT/'stage1/LOCAL_RESOURCES.json'),'--dataset','MOSI','--arm','all_sources','--seed','2026','--job-id','local_torch28_conditional_last12_blocks_seed2026','--output',str(folder),'--device','cuda:0']
  if smoke:argv+=['--smoke']
  event('running_real_smoke'if smoke else'running_full_fit',command=argv,log=str(log),base_raw=plan['base_raw']);t=time.perf_counter();env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
  with log.open('w',encoding='utf-8')as f:p=subprocess.run(argv,stdout=f,stderr=subprocess.STDOUT,env=env,cwd=str(BASE))
  if p.returncode:raise RuntimeError('Conditional fit failed '+str(log))
  marker=folder/('SMOKE_COMPLETE.json'if smoke else'COMPLETE.json');c=read(marker)
  if c['status']!=('smoke_passed'if smoke else'completed')or c['VALID']['N']!=(8 if smoke else 229)or c['selected_reload_prediction_max_gap']>1e-6:raise RuntimeError('Conditional completion invalid')
  record=dict(smoke=smoke,wall_seconds=time.perf_counter()-t,selected_epoch=c['selected_epoch'],epochs_trained=c['epochs_trained'],VALID=c['VALID'],complete_SHA256=sha(marker),checkpoint_SHA256=sha(folder/'best.pt'));results.append(record);(BASE/'STAGE4_EXECUTION.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');event('arm_completed',**record)
 event('all_stage4_completed',records=results)
except BaseException as e:event('failed',error=repr(e),records=results);raise
