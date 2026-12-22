"""One command: verified resources, real-batch smoke, 36 paired fits and collection."""
import argparse,concurrent.futures,contextlib,datetime,hashlib,json,os,signal,subprocess,sys,threading,time,uuid,shutil
from pathlib import Path
from common import ROOT,read,write,sha,event,require
DATASETS=['CH_SIMS','CH_SIMSV2','MOSI'];ARMS=['all_sources','without_T','without_A_and_GA','without_V_and_GV']
ACTIVE={};ACTIVE_LOCK=threading.RLock();STOP=threading.Event()
class WorkflowAlreadyRunning(RuntimeError):
 pass
def training_code():
 paths=[ROOT/'code'/x for x in ['train.py','common.py','modality_model.py','data_cache.py']]+[ROOT/'configs/original_code_SHA256.json']
 records={p.relative_to(ROOT).as_posix():sha(p)for p in paths}
 for rel,expected in read(ROOT/'configs/original_code_SHA256.json').items():
  rel=rel.replace('\\','/')
  p=ROOT/'original'/rel;require(p.is_file()and sha(p)==expected,'Pinned original code changed: '+str(p));records['original/'+rel]=expected
 return records
def make_jobs(out,datasets,seeds):
 return [dict(job_id=ds+'__'+arm+'__'+str(seed),dataset=ds,arm=arm,seed=seed,out=str(out/'runs'/ds/arm/('seed_'+str(seed))))for ds in datasets for seed in seeds for arm in ARMS]
@contextlib.contextmanager
def locked(out):
 p=out/'RUN.lock';f=p.open('a+b')
 try:
  if os.name=='nt':
   import msvcrt
   f.seek(0);f.write(b' ');f.flush();f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
  else:
   import fcntl
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except OSError:
  f.close();raise WorkflowAlreadyRunning('Another workflow holds '+str(p)+'; do not launch twice')
 try:yield
 finally:
  if os.name=='nt':
   f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
  else:fcntl.flock(f,fcntl.LOCK_UN)
  f.close()
def child(argv,log,gpu=None,key='command'):
 log=Path(log);log.parent.mkdir(parents=True,exist_ok=True);env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
 if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
 event('command_start',key=key,gpu=gpu,log=str(log),argv=list(map(str,argv)))
 with log.open('w',encoding='utf-8')as f:
  p=subprocess.Popen(list(map(str,argv)),cwd=str(ROOT),env=env,stdout=f,stderr=subprocess.STDOUT)
  with ACTIVE_LOCK:ACTIVE[key]=p
  try:rc=p.wait()
  finally:
   with ACTIVE_LOCK:ACTIVE.pop(key,None)
 event('command_end',key=key,returncode=rc,log=str(log));return rc
def on_signal(signum,frame):
 STOP.set();event('stop_requested',signal=signum)
 with ACTIVE_LOCK:
  for p in ACTIVE.values():
   if p.poll()is None:p.terminate()
def clean_existing(job):
 f=Path(job['out']);cp=f/'COMPLETE.json'
 if not cp.is_file():return False
 try:
  c=read(cp)
  return c.get('status')=='completed'and not c.get('smoke')and all(c.get(k)==job[k]for k in ['dataset','arm','seed','job_id'])and (f/'best.pt').is_file()and sha(f/'best.pt')==c['checkpoint_SHA256']and bool(c.get('artifacts_SHA256'))and all((f/rel).is_file()and sha(f/rel)==digest for rel,digest in c['artifacts_SHA256'].items())
 except Exception:return False

def complete_ok(job,core,resources):
 f=Path(job['out']);p=f/'COMPLETE.json'
 if not clean_existing(job):return False
 c=read(p);cfg=read(f/'config.json')
 require(c['status']=='completed'and not c.get('smoke')and c.get('TEST_used')is False,'Invalid completion '+str(f))
 require(all(c[k]==job[k]for k in ['dataset','arm','seed','job_id']),'Completed identity changed')
 require(sha(f/'best.pt')==c['checkpoint_SHA256'],'Selected checkpoint checksum changed '+str(f))
 require(all(cfg['code_SHA256'][k]==v for k,v in core.items() if k.startswith('code/')),'Training code changed; choose a new RESULT_ROOT')
 require(cfg['original_code_SHA256']==read(ROOT/'configs/original_code_SHA256.json'),'Original model code pins changed')
 ds=resources['datasets'][job['dataset']]
 require(cfg['cache_manifest_SHA256']==ds['cache']['manifest_SHA256']and cfg['BERT_files_SHA256']==ds['bert']['files_SHA256'],'Completed inputs differ')
 require((f/'valid_predictions.csv').is_file()and(f/'metrics.jsonl').is_file(),'Incomplete completion artifacts')
 return True
def preserve_partial(job,out):
 f=Path(job['out'])
 if not f.exists()or not any(f.iterdir()):return
 require(f.resolve().is_relative_to(out.resolve())if hasattr(Path,'is_relative_to') else str(f.resolve()).startswith(str(out.resolve())+os.sep),'Refuse out-of-root run move')
 target=out/'attempt_backups'/(job['job_id']+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);target.parent.mkdir(exist_ok=True)
 shutil.move(str(f),str(target));event('interrupted_run_preserved',job_id=job['job_id'],path=str(target),restart_scope='this whole fit only; all completed fits reused')
def train_argv(job,respath,smoke=False):
 argv=[sys.executable,str(ROOT/'code/train.py'),'--resources',str(respath),'--dataset',job['dataset'],'--arm',job['arm'],'--seed',str(job['seed']),'--job-id',job['job_id'],'--output',job['out'],'--device','cuda:0']
 if smoke:argv+=['--smoke']
 return argv
def status(out,registration=None):
 path=registration or out/'REGISTRATION.json'
 if not Path(path).is_file():
  print(json.dumps(dict(status='not_started',output=str(out),registration_exists=False)));return dict(status='not_started')
 reg=read(path);jobs=reg['jobs'];done=[];failed=[];latest=[]
 for j in jobs:
  f=Path(j['out'])
  if(f/'COMPLETE.json').is_file():
   c=read(f/'COMPLETE.json')
   if c.get('status')=='completed':done.append(j['job_id'])
  elif(f/'FAILED.json').is_file():failed.append(j['job_id'])
  if(f/'history.json').is_file():
   h=read(f/'history.json')
   if h:latest.append(dict(job_id=j['job_id'],last_epoch=h[-1]['epoch'],VALID_MAE=h[-1]['VALID']['MAE']))
 final=read(out/'FINAL_STATUS.json')if(out/'FINAL_STATUS.json').is_file()else{}
 result=dict(completed=len(done),expected=len(jobs),failed=len(failed),pending_or_active=len(jobs)-len(done)-len(failed),pipeline=read(out/'PIPELINE_STATUS.json')if(out/'PIPELINE_STATUS.json').is_file()else{},final_status=final.get('status','not_collected'),recent_epochs=latest[-4:]);print(json.dumps(result,ensure_ascii=False,indent=2));return result

def main(a):
 out=Path(a.outputs).resolve();out.mkdir(parents=True,exist_ok=True)
 if a.command=='status':status(out);return
 if a.command=='collect':
  rc=child([sys.executable,ROOT/'code/collect.py','--outputs',out,'--registration',out/'REGISTRATION.json'],out/'logs/collect.log',key='collect');require(rc==0,'Collector failed');return
 with locked(out):
  STOP.clear();signal.signal(signal.SIGTERM,on_signal);signal.signal(signal.SIGINT,on_signal)
  jobs=make_jobs(out,a.datasets,a.seeds);core=training_code();old=read(out/'REGISTRATION.json')if(out/'REGISTRATION.json').is_file()else None
  registration=dict(schema='paired_five_slot_modality_v1',jobs=jobs,datasets=a.datasets,seeds=a.seeds,arms=ARMS,expected_tasks=len(jobs),full_default_expected=36,selection='each run selected by complete VALID native MAE only',training_code_SHA256=core,TEST_used=False,settings=dict(epochs=32,patience=6,lr=5e-4,bert_lr=2e-5,batch=4,accumulation=8,actual_head_width=77,precision='FP32 TF32-off'))
  if old:require([(j['dataset'],j['arm'],j['seed'])for j in old['jobs']]==[(j['dataset'],j['arm'],j['seed'])for j in jobs]and old['training_code_SHA256']==core,'Registration changed; use a new RESULT_ROOT for a different matrix/code')
  write(out/'REGISTRATION.json',registration)
  # Count checkpoint space without accepting invalid completed jobs; final checks follow resource audit.
  pending=sum(not clean_existing(j)for j in jobs)
  pre=[sys.executable,ROOT/'code/preflight.py','--out',out/'preflight.json','--result-root',out,'--datasets']+a.datasets+['--seeds']+list(map(str,a.seeds))+['--gpus']+a.gpus+['--pending-fits',str(pending)]
  if a.resources:pre+=['--resources',a.resources]
  write(out/'PIPELINE_STATUS.json',dict(status='preflight',expected=len(jobs),TEST_used=False))
  if child(pre,out/'logs/preflight.log',key='preflight')!=0:
   write(out/'PIPELINE_STATUS.json',dict(status='blocked_preflight',log=str(out/'logs/preflight.log'),TEST_used=False));raise RuntimeError('Preflight blocked; see '+str(out/'logs/preflight.log'))
  respath=Path(read(out/'preflight.json')['resolved_resources']);resources=read(respath)
  if a.command=='preflight':return
  smoke_signature=hashlib.sha256(json.dumps(dict(core=core,resources={ds:resources['datasets'][ds]for ds in a.datasets},datasets=a.datasets),sort_keys=True).encode()).hexdigest()
  marker=out/'SMOKE_STATUS.json';reuse=marker.is_file()and read(marker).get('status')=='passed'and read(marker).get('signature')==smoke_signature
  if not reuse:
   stamp=time.strftime('%Y%m%d_%H%M%S');smokes=[dict(j,seed=2026,job_id=j['dataset']+'__'+j['arm']+'__smoke',out=str(out/'smoke'/stamp/j['dataset']/j['arm']))for j in jobs if j['seed']==a.seeds[0]]
   for i,j in enumerate(smokes):
    require(not STOP.is_set(),'Stop requested');gpu=a.gpus[i%len(a.gpus)]
    require(child(train_argv(j,respath,True),out/'logs'/('smoke_'+j['dataset']+'__'+j['arm']+'.log'),gpu,j['job_id'])==0,'Real-batch smoke failed; no formal fit started')
   write(marker,dict(status='passed',signature=smoke_signature,real_pretrained_runs=len(smokes),TEST_used=False));event('real_batch_smoke_passed',runs=len(smokes))
  else:event('matching_real_smoke_reused')
  if a.command=='smoke':write(out/'PIPELINE_STATUS.json',dict(status='smoke_passed',TEST_used=False));return
  pending=[]
  for j in jobs:
   if complete_ok(j,core,resources):event('completed_fit_reused',job_id=j['job_id'])
   else:preserve_partial(j,out);pending.append(j)
  write(out/'PIPELINE_STATUS.json',dict(status='running',expected=len(jobs),pending=len(pending),completed=len(jobs)-len(pending),TEST_used=False))
  failures=[];finish=set(j['job_id']for j in jobs if j not in pending);state_lock=threading.RLock()
  def lane(gpu,lane_jobs):
   for j in lane_jobs:
    if STOP.is_set():break
    rc=child(train_argv(j,respath),out/'logs'/(j['job_id']+'.log'),gpu,j['job_id'])
    with state_lock:
     if rc==0 and complete_ok(j,core,resources):finish.add(j['job_id']);event('fit_completed',job_id=j['job_id'],completed=len(finish),expected=len(jobs))
     else:failures.append(dict(job_id=j['job_id'],returncode=rc,log=str(out/'logs'/(j['job_id']+'.log'))));event('fit_failed',**failures[-1])
     write(out/'PIPELINE_STATUS.json',dict(status='running',expected=len(jobs),completed=len(finish),failed=len(failures),TEST_used=False))
  with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpus))as pool:
   futures=[pool.submit(lane,g,pending[i::len(a.gpus)])for i,g in enumerate(a.gpus)]
   for f in futures:f.result()
  write(out/'SCHEDULING_FAILURES.json',failures)
  rc=child([sys.executable,ROOT/'code/collect.py','--outputs',out,'--registration',out/'REGISTRATION.json'],out/'logs/collect.log',key='collect')
  final=read(out/'FINAL_STATUS.json')if(out/'FINAL_STATUS.json').is_file()else{}
  ok=rc==0 and final.get('registered_stage_complete')and not failures and not STOP.is_set()
  write(out/'PIPELINE_STATUS.json',dict(status='completed'if ok else'partial_or_failed',expected=len(jobs),completed=len(finish),failed=len(failures),archive=str(out/'DA_GSCE_FiveSlotModalityRetrain_review.tar.gz'),TEST_used=False))
  require(ok,'Some fits or collection remain incomplete; completed work retained, rerun same command to resume')
  event('project_finished',status=final.get('status'),completed=len(finish),expected=len(jobs),archive=str(out/'DA_GSCE_FiveSlotModalityRetrain_review.tar.gz'))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['preflight','smoke','run','collect','status']);p.add_argument('--outputs','--output',default=os.environ.get('RESULT_ROOT','/root/autodl-tmp/DA_GSCE_FiveSlotModalityRetrain_20261217_results'));p.add_argument('--datasets',nargs='+',choices=DATASETS,default=DATASETS);p.add_argument('--seeds',nargs='+',type=int,choices=[2026,2027,2028],default=[2026,2027,2028]);p.add_argument('--gpus',nargs='+',default=['0','1']);p.add_argument('--resources');a=p.parse_args()
 try:main(a)
 except WorkflowAlreadyRunning as e:
  event('already_running',error=str(e),action='second launcher exited; active workflow/status/logs unchanged');sys.exit(2)
 except Exception as e:
  import traceback
  out=Path(a.outputs).resolve();out.mkdir(parents=True,exist_ok=True);write(out/'PIPELINE_STATUS.json',dict(status='failed',error=repr(e),TEST_used=False));write(out/'WORKFLOW_FAILURE.json',dict(status='failed',error=repr(e),traceback=traceback.format_exc(),TEST_used=False))
  if (out/'REGISTRATION.json').is_file() and a.command not in ['status','collect']:
   child([sys.executable,ROOT/'code/collect.py','--outputs',out,'--registration',out/'REGISTRATION.json'],out/'logs/collect_after_failure.log',key='collect_failure')
  event('workflow_failed',error=repr(e),details=str(out/'WORKFLOW_FAILURE.json'));raise
