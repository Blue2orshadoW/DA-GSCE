from pathlib import Path
import os,sys,json,time,subprocess,hashlib
BASE=Path(__file__).resolve().parent
PYTHON=Path(r'F:\chrome\CMU-MOSEI-part\v21_design_review_20261011\v58_experiment_restructure_20261029\gpu_env\Scripts\python.exe')
def write(name,value):
 (BASE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def event(stage,**kw):
 obj=dict(stage=stage,time=time.strftime('%Y-%m-%d %H:%M:%S'),TEST_used=False,local_exploration=True,**kw)
 write('STAGE1_RUNNER_STATUS.json',obj)
 print(json.dumps(obj,ensure_ascii=True),flush=True)
start=time.perf_counter();records=[]
plan=BASE/'package'/'configs'/'LOCAL_TRAINING_PLAN.json'
assert plan.is_file()
assert all(r['epochs']==32 and r['patience']==6 for r in json.loads(plan.read_text(encoding='utf-8-sig'))['presets'])
write('EXECUTION_PREREGISTRATION.json',dict(stage='stage1',registered_local=time.strftime('%Y-%m-%d %H:%M:%S'),presets=['slow_head','lower_head','ema'],seed=2026,maximum_epochs=32,patience=6,selection='minimum complete VALID native MAE, all five metrics from same model',initialize='fresh same original initialization each arm, not pilot continuation',TRAIN_N=1284,VALID_N=229,TEST_used=False,loss='L1 unchanged',plan_SHA256=hashlib.sha256(plan.read_bytes()).hexdigest(),GPU_jobs_sequential=True,prior_pilot_maxepochs=8,limitations='one paired exploratory seed; repeatedly used VALID; local Torch2.8 rather than formal cloud Torch1.9'))
for preset in ('slow_head','lower_head','ema'):
 folder=BASE/'runs'/(preset+'_seed2026');log=BASE/(preset+'_seed2026.log')
 if folder.exists():raise RuntimeError('Refuse to overwrite existing output '+str(folder))
 cmd=[str(PYTHON),'-u','-B',str(BASE/'package'/'code'/'train_targeted.py'),'--plan',str(plan),'--preset',preset,'--resources',str(BASE/'LOCAL_RESOURCES.json'),'--dataset','MOSI','--arm','all_sources','--seed','2026','--job-id','local_torch28_stage1_'+preset+'_seed2026_32epoch','--output',str(folder),'--device','cuda:0']
 env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 event('running',preset=preset,command=cmd,prior_completed=records)
 started=time.perf_counter()
 with log.open('w',encoding='utf-8') as f:p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
 rec=dict(preset=preset,returncode=p.returncode,wall_seconds=time.perf_counter()-started,log=str(log));records.append(rec)
 write('STAGE1_EXECUTION.json',records)
 if p.returncode or not(folder/'COMPLETE.json').exists():event('failed',**rec);sys.exit(p.returncode or 1)
 complete=json.loads((folder/'COMPLETE.json').read_text(encoding='utf-8-sig'))
 event('arm_completed',**rec,selected_epoch=complete['selected_epoch'],epochs_trained=complete['epochs_trained'],VALID=complete['VALID'])
event('all_three_completed',runner_wall_seconds=time.perf_counter()-start,records=records)
