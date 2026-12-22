"""Complete native replay, registered development fits and functional explanations.
No TEST, automatic search, forced positive result, raw-media processing or download.
"""
import argparse,concurrent.futures,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb')as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def event(**r):print(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),**r),ensure_ascii=False),flush=True)
def command(args,log,gpu=None):
 log=Path(log);log.parent.mkdir(parents=True,exist_ok=True);env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
 if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
 cmd=[str(x)for x in args];event(event='command_start',argv=cmd,log=str(log),gpu=gpu)
 with log.open('w',encoding='utf8')as f:rc=subprocess.call(cmd,cwd=str(ROOT),env=env,stdout=f,stderr=subprocess.STDOUT)
 event(event='command_end',returncode=rc,log=str(log));return rc

def accepted_replay(a,output,logs):
 marker=output/'receiver_audit/AUDIT_COMPLETE.json'
 if marker.is_file():
  import audit_receivers as assets
  ctx=assets.load_locked_context(a.base_root,check_cache=True);v=read(marker)
  if v.get('status')!='completed'or not v.get('native_replay_all647_passed')or v.get('N_each_policy')!=647 or v.get('root_FINAL_STATUS_SHA256')!=ctx['final_SHA256']or v.get('checkpoint_pins')!=assets.LOCKED_CHECKPOINTS or v.get('script_SHA256')!=sha(ROOT/'code/audit_receivers.py'):raise RuntimeError('Existing receiver replay is not tied to current source/assets: '+str(marker))
  for name,h in v['files_SHA256'].items():
   if sha(marker.parent/name)!=h:raise RuntimeError('Receiver replay output changed: '+name)
  event(event='accepted_replay_reused',marker=str(marker));return 0
 return command([sys.executable,ROOT/'code/audit_receivers.py','--base-root',a.base_root,'--out',output/'receiver_audit','--device','cuda:0','--batch-size','4'],logs/'receiver_audit.log',a.gpus[0])

def verify_explanation(folder,pin):
 folder=Path(folder);v=read(folder/'summary.json')
 if not v.get('full_VALID')or v.get('N')!=v.get('expected_VALID_N')or v.get('pins',{}).get('checkpoint_SHA256')!=pin:raise RuntimeError('Existing explanation is not a full matching receiver: '+str(folder))
 for name in ('explain_complete.py','hierarchy.py'):
  if v['pins'].get(name)!=sha(ROOT/'code'/name):raise RuntimeError('Explanation source changed: '+name)
 for name,h in v['pins'].get('diagnostic_core',{}).items():
  if sha(ROOT/'vendor/gscd_core'/name)!=h:raise RuntimeError('Diagnostic source changed: '+name)
 for name in ('per_example.jsonl','functional_metrics.csv','functional_per_example.csv','cases.jsonl','VALID_REPLAY_GATE.json'):
  if not(folder/name).is_file():raise RuntimeError('Explanation output missing: '+name)
 with(folder/'per_example.jsonl').open(encoding='utf8')as f:
  if sum(bool(line.strip())for line in f)!=v['N']:raise RuntimeError('Explanation rows incomplete')
 return v

def accepted_hierarchy(a,output,logs):
 folder=output/'hierarchical_explanations'
 if(folder/'summary.json').is_file():
  from audit_receivers import LOCKED_CHECKPOINTS
  verify_explanation(folder,LOCKED_CHECKPOINTS['tuned_global']);event(event='accepted_hierarchy_reused',summary=str(folder/'summary.json'));return 0
 return command([sys.executable,ROOT/'code/explain_complete.py','--base-root',a.base_root,'--out',folder,'--device','cuda:0','--batch-size','4','--split-factor','2'],logs/'B_hierarchy.log',a.gpus[0])
def explain_full(a,matrix_file):
 r=read(matrix_file);tasks=[x for x in r['results']if x['task']['arm']=='full'and x['task']['setting']=='default'];done=[];failures=[]
 def one(index,record):
  t=record['task'];folder=ROOT/'outputs/explanations'/t['dataset']/('seed_'+str(t['seed']));summary=folder/'summary.json';pin=record['complete']['checkpoint_SHA256']
  if summary.is_file():
   verify_explanation(folder,pin)
   return dict(task=t,status='existing_verified',summary=str(summary))
  log=ROOT/'outputs/logs'/('explain_'+t['dataset']+'_'+str(t['seed'])+'.log')
  if record['status']=='reused_same_protocol':cmd=[sys.executable,ROOT/'code/explain_complete.py','--base-root',a.base_root]
  else:cmd=[sys.executable,ROOT/'code/explain_complete.py','--run-dir',record['source_folder']]
  rc=command(cmd+['--out',folder,'--device','cuda:0','--batch-size','4','--split-factor','2'],log,a.gpus[index%len(a.gpus)])
  if rc:raise RuntimeError('Explanation failed: '+str(log))
  v=read(summary)
  if not v.get('full_VALID')or v.get('N')!=v.get('expected_VALID_N'):raise RuntimeError('Incomplete explanation '+str(summary))
  return dict(task=t,status='completed',summary=str(summary))
 # Queue a fixed list per GPU; two jobs never share one GPU concurrently.
 def worker(gpu_index):
  d=[];b=[]
  for index in range(gpu_index,len(tasks),len(a.gpus)):
   try:d.append(one(index,tasks[index]))
   except Exception as e:b.append(dict(task=tasks[index]['task'],error=repr(e)))
  return d,b
 with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpus))as pool:
  for future in [pool.submit(worker,i)for i in range(len(a.gpus))]:
   d,b=future.result();done+=d;failures+=b
 result=dict(status='completed'if len(done)==len(tasks)and not failures else'partial_or_failed',tasks_expected=len(tasks),results=done,failures=failures,TEST_used=False)
 write(ROOT/'outputs/EXPLANATION_BATCH_STATUS.json',result)
 return bool(failures)

def main(a):
 output=ROOT/'outputs';output.mkdir(exist_ok=True);logs=output/'logs';errors=[];stages=[]
 # Acquire before touching a running job's status or collection files.
 lock=output/'ACTIVE_PIPELINE.lock'
 try:fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 except FileExistsError:
  event(event='duplicate_launch_blocked',lock=str(lock),message='Check the recorded PID before removing this one stale lock file');raise SystemExit(2)
 state=dict(status='running',stage=a.stage,started=time.strftime('%Y-%m-%d %H:%M:%S'),TEST_used=False,TEST_locked=True,errors=errors,completed_steps=stages)
 write(output/'PIPELINE_STATUS.json',state)
 try:
  try:
   if a.stage in ('diagnose','core','all'):
    rc=accepted_replay(a,output,logs)
    if rc:errors.append('Accepted B/C native replay blocked; see outputs/logs/receiver_audit.log')
    else:
     stages.append('accepted_B_C_full647_native_replay')
     rc=accepted_hierarchy(a,output,logs)
     if rc:errors.append('Accepted B hierarchy blocked; see outputs/logs/B_hierarchy.log')
     else:stages.append('accepted_B_full647_hierarchy')
   if a.stage!='diagnose':
    preflight=[sys.executable,ROOT/'code/preflight_complete.py','--datasets']+a.datasets+['--cache',os.environ.get('COMPLETE_CACHE',str(Path(a.base_root)/'.cache/trainvalid')),'--out',output/'resources.json','--prepare','--require-cuda']
    rc=command(preflight,logs/'resources.log')
    if rc:errors.append('No full pretrained dataset ready; outputs/logs/resources.log and outputs/resources.json')
    else:
     stages.append('resource_identity_audit')
     smoke=command([sys.executable,ROOT/'code/smoke_complete.py','--resources',output/'resources.json','--datasets']+a.datasets+['--gpu',a.gpus[0]],logs/'pretrained_smoke.log')
     if smoke:errors.append('Normal-entry actual pretrained smoke failed; outputs/logs/pretrained_smoke.log')
     else:
      stages.append('actual_pretrained_8plus8_smoke')
      rc=command([sys.executable,ROOT/'code/run_complete_matrix.py','--resources',output/'resources.json','--stage',a.stage,'--datasets']+a.datasets+['--seeds']+[str(s)for s in a.seeds]+['--gpus']+a.gpus+['--base-root',a.base_root,'--output',output/'matrix','--reuse','--continue-on-error'],logs/('matrix_'+a.stage+'.log'))
      if rc:errors.append('Matrix has blocked/failed tasks; see outputs/matrix/'+a.stage+'_RESULTS.json')
      else:stages.append(a.stage+'_matrix')
      mf=output/'matrix'/(a.stage+'_RESULTS.json')
      if mf.is_file()and a.stage in ('core','all'):
       if explain_full(a,mf):errors.append('Some new full-model explanation jobs failed; outputs/EXPLANATION_BATCH_STATUS.json')
       else:stages.append('full_model_hierarchical_explanations')
   state.update(status='completed_development_stage'if not errors else'partial_or_blocked',finished=time.strftime('%Y-%m-%d %H:%M:%S'))
  finally:
   pass # The exclusive lock remains held through status writes and collection.
 except Exception as e:errors.append(repr(e));state.update(status='failed',finished=time.strftime('%Y-%m-%d %H:%M:%S'))
 finally:
  try:
   write(output/'PIPELINE_STATUS.json',state)
   if(ROOT/'code/collect_complete.py').is_file():
    rc=command([sys.executable,ROOT/'code/collect_complete.py','--outputs',output],logs/'collect.log')
    if rc:errors.append('Collector failed; outputs/logs/collect.log');state['status']='partial_or_failed';write(output/'PIPELINE_STATUS.json',state)
  finally:
   if lock.is_file()and lock.read_text()==str(os.getpid()):lock.unlink()
 event(event='project_finished',status=state['status'],errors=errors,stage=a.stage,archive=str(output/'DA_GSCE_CompleteModel_review.tar.gz'))
 if errors:raise SystemExit(1)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['diagnose','core','inputs','sensitivity','all'],default='core');p.add_argument('--base-root',default=os.environ.get('BASE_ROOT','/root/DA_GSCE_ChineseFrontend_20261209'));p.add_argument('--datasets',nargs='+',default=['CH_SIMS','CH_SIMSV2','MOSI']);p.add_argument('--seeds',nargs='+',type=int,default=[2026,2027,2028]);p.add_argument('--gpus',nargs='+',default=['0','1']);main(p.parse_args())
