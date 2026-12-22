"""MOSI-only bounded TRAIN/VALID comparison; stdlib orchestration, no TEST reader."""
import argparse,concurrent.futures,contextlib,csv,datetime,hashlib,json,math,os,statistics,subprocess,sys,threading,time,traceback
from pathlib import Path
from resources import ROOT,read,sha
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
DEFAULT='/root/autodl-tmp/DA_GSCE_MOSI_TrainAudit_20261218_results'
_LOCK=threading.RLock();ACTIVE={}
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+str(threading.get_ident())+'.tmp');q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(str(q),str(p))
def event(name,**kw):print(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),event=name,**kw),ensure_ascii=False),flush=True)
def require(v,m):
 if not v:raise RuntimeError(m)
def plan():
 p=ROOT/'configs/TRAINING_PLAN.json';v=read(p);require(v.get('seeds')==[2026,2027,2028],'Expected three paired seeds');names=[x['name'] for x in v['presets']];require(len(names)==6 and len(set(names))==6 and 'baseline'in names and 'warmup_decay'in names,'Expected six unique preregistered presets');return v
def signature():
 v=plan();code={p.relative_to(ROOT).as_posix():sha(p)for p in sorted((ROOT/'code').glob('*.py'))};original={p.relative_to(ROOT).as_posix():sha(p)for p in sorted((ROOT/'original').rglob('*.py'))};identity=dict(plan_SHA256=sha(ROOT/'configs/TRAINING_PLAN.json'),code_SHA256=code,original_python_SHA256=original,resource_pins_SHA256=sha(ROOT/'configs/resource_pins.json'));identity['workflow_protocol_SHA256']=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest();return identity
def jobs(out):return [dict(job_id='MOSI__'+p['name']+'__seed'+str(s),preset=p['name'],seed=s,dataset='MOSI',arm='all_sources',root=str(out/'runs'/'MOSI'/p['name']/('seed_'+str(s))))for p in plan()['presets']for s in plan()['seeds']]
def candidates(job):return sorted(Path(job['root']).glob('attempt_*')) if Path(job['root']).is_dir()else[]
def record_check(folder,job,sig,smoke=False,receipt=True):
 marker=folder/('SMOKE_COMPLETE.json'if smoke else'COMPLETE.json')
 if not marker.is_file():return None
 c=read(marker);cfg=read(folder/'config.json')if(folder/'config.json').is_file()else{}
 require(c.get('status')==('smoke_passed'if smoke else'completed'),'Invalid completion status '+str(marker))
 require(c.get('preset',cfg.get('preset'))==job['preset'] and int(c.get('seed',cfg.get('seed',-1)))==job['seed'],'Preset/seed drift '+str(marker))
 require(c.get('plan_SHA256',cfg.get('plan_SHA256'))==sig['plan_SHA256'],'Plan SHA drift '+str(marker))
 require(c.get('code_SHA256',cfg.get('code_SHA256'))==sig['code_SHA256'],'Training code SHA drift '+str(marker))
 require(c.get('TEST_used') is False,'Unexpected TEST scope '+str(marker));require(c['VALID']['N']==(8 if smoke else 229),'VALID count differs '+str(marker))
 require(math.isfinite(float(c['VALID']['MAE'])),'Invalid VALID MAE '+str(marker))
 if receipt:
  f=folder/'WORKFLOW_RECEIPT.json';require(f.is_file(),'Workflow receipt missing '+str(folder));w=read(f);require(w['workflow_protocol_SHA256']==sig['workflow_protocol_SHA256']and w['completion_SHA256']==sha(marker),'Workflow provenance drift '+str(folder))
 require((folder/'best.pt').is_file(),'Selected checkpoint missing '+str(folder))
 require(sha(folder/'best.pt')==c['checkpoint_SHA256'],'Checkpoint SHA drift '+str(folder))
 c['_run_dir']=str(folder);return c

def completed(job,sig,smoke=False):
 found=[]
 for f in candidates(job):
  marker=f/('SMOKE_COMPLETE.json'if smoke else'COMPLETE.json')
  if marker.is_file():found.append(record_check(f,job,sig,smoke))
 require(len(found)<=1,'Multiple accepted attempts; inspect manually '+job['job_id'])
 return found[0]if found else None

def next_attempt(job):
 root=Path(job['root']);root.mkdir(parents=True,exist_ok=True);idx=1
 while(root/('attempt_%03d'%idx)).exists():idx+=1
 return root/('attempt_%03d'%idx)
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
 except OSError:f.close();raise RuntimeError('Another workflow is running for '+str(out))
 try:yield
 finally:
  if os.name=='nt':
   import msvcrt
   f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
  else:
   import fcntl
   fcntl.flock(f,fcntl.LOCK_UN)
  f.close()
def register(out):
 sig=signature();p=out/'REGISTRATION.json';v=dict(sig,plan=plan(),jobs=jobs(out),TEST_used=False,scope='exploratory full TRAIN/VALID, no model or seed selected from TEST')
 if p.is_file():require(read(p)['workflow_protocol_SHA256']==sig['workflow_protocol_SHA256'],'Output belongs to different code/plan; choose a new RESULT_ROOT, existing work preserved')
 else:write(p,v)
 return sig

def command(argv,log,gpu=None,worker=None):
 log=Path(log);log.parent.mkdir(parents=True,exist_ok=True);env=os.environ.copy();env['PYTHONUNBUFFERED']='1';env['PYTHONUTF8']='1'
 if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
 event('command_start',argv=list(map(str,argv)),gpu=gpu,log=str(log))
 with log.open('a',encoding='utf-8',buffering=1)as f:
  f.write('\n# started '+time.strftime('%Y-%m-%d %H:%M:%S')+'\n')
  p=subprocess.Popen(list(map(str,argv)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=env,cwd=str(ROOT),bufsize=1,start_new_session=(os.name=='posix'))
  with _LOCK:ACTIVE[p.pid]=p
  try:
   for line in p.stdout:
    f.write(line)
    if worker is not None:
     with Path(worker).open('a',encoding='utf-8')as w:w.write(line)
   rc=p.wait()
  finally:
   with _LOCK:ACTIVE.pop(p.pid,None)
 event('command_end',returncode=rc,gpu=gpu,log=str(log));return rc

def preflight(out,gpus,code_only=False,pending=None):
 p=out/'preflight.json';argv=[sys.executable,ROOT/'code/preflight.py','--out',p,'--result-root',out,'--datasets','MOSI','--seeds','2026','2027','2028','--gpus']+list(gpus)+['--pending-fits',str(18 if pending is None else pending)]
 if code_only:argv+=['--code-only']
 require(command(argv,out/'logs/preflight.log')==0,'Preflight blocked; inspect '+str(out/'logs/preflight.log'))
 return p

def execute_job(out,j,sig,gpu,smoke=False):
 old=completed(j,sig,smoke)
 if old:event('matching_completed_reused',job=j['job_id'],run_dir=old['_run_dir']);return old
 attempt=next_attempt(j);log=out/'logs'/(j['job_id']+'__'+attempt.name+'.log');worker=out/'logs'/('worker_gpu'+str(gpu)+'.log')
 argv=[sys.executable,ROOT/'code/train_mosi.py','--resources',out/'resolved_resources.json','--dataset','MOSI','--arm','all_sources','--seed',str(j['seed']),'--job-id',j['job_id'],'--output',attempt,'--device','cuda:0','--preset',j['preset'],'--plan',ROOT/'configs/TRAINING_PLAN.json']
 if smoke:argv+=['--smoke']
 event('fit_started',job=j['job_id'],preset=j['preset'],seed=j['seed'],gpu=str(gpu),attempt=str(attempt),log=str(log),smoke=smoke)
 started=time.time();rc=command(argv,log,gpu,worker)
 if rc:raise RuntimeError('Training failed (%s): %s'%(rc,str(log)))
 c=record_check(attempt,j,sig,smoke,False);require(c is not None,'Training exited without completion '+str(attempt))
 marker=attempt/('SMOKE_COMPLETE.json'if smoke else'COMPLETE.json')
 write(attempt/'WORKFLOW_RECEIPT.json',dict(workflow_protocol_SHA256=sig['workflow_protocol_SHA256'],completion_SHA256=sha(marker),job_id=j['job_id'],seconds=time.time()-started,gpu=str(gpu),TEST_used=False))
 event('fit_completed',job=j['job_id'],VALID=c['VALID'],run_dir=str(attempt),smoke=smoke);return c

def smoke(out,gpus,sig):
 for preset in ['baseline','warmup_decay']:
  j=dict(job_id='SMOKE__'+preset,preset=preset,seed=2026,root=str(out/'smoke'/preset))
  execute_job(out,j,sig,gpus[0],True)
 write(out/'SMOKE_STATUS.json',dict(status='completed',presets=['baseline','warmup_decay'],real_pretrained_TRAIN_VALID_batch=True,TEST_used=False,workflow_protocol_SHA256=sig['workflow_protocol_SHA256']))

def csv_rows(path):
 with Path(path).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def csv_write(path,rows):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if not rows:return
 with path.open('w',encoding='utf-8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summarize(out,strict=True):
 regpath=out/'REGISTRATION.json'
 if not regpath.is_file():return dict(status='not_started',expected_runs=18,complete_runs=0,TEST_used=False)
 reg=read(regpath);sig={k:reg[k]for k in ['workflow_protocol_SHA256','plan_SHA256','code_SHA256']};results=[];pending=[];errors=[];by={}
 for j in reg['jobs']:
  try:
   c=completed(j,sig)
   if c is None:pending.append(j['job_id']);continue
   row=dict(job_id=j['job_id'],preset=j['preset'],seed=j['seed'],run_dir=c['_run_dir'],selected_epoch=c['selected_epoch'],epochs_trained=c.get('epochs_trained'),seconds=c['seconds'],**c['VALID']);results.append(row);by[(j['preset'],j['seed'])]=c
  except Exception as e:errors.append(dict(job=j['job_id'],error=str(e)))
 groups=[]
 for p in reg['plan']['presets']:
  rr=[x for x in results if x['preset']==p['name']]
  if len(rr)!=len(reg['plan']['seeds']):continue
  means={k:statistics.mean(float(x[k])for x in rr)for k in ['MAE','Corr']if all(x.get(k)is not None for x in rr)}
  row=dict(preset=p['name'],seeds=len(rr),MAE_mean=means['MAE'],MAE_SD=statistics.stdev(float(x['MAE'])for x in rr),Corr_mean=means.get('Corr'),selected_epochs=';'.join(str(x['selected_epoch'])for x in sorted(rr,key=lambda t:t['seed'])))
  if all(('baseline',s)in by for s in reg['plan']['seeds']):
   deltas=[by[('baseline',s)]['VALID']['MAE']-by[(p['name'],s)]['VALID']['MAE']for s in reg['plan']['seeds']]
   row.update(paired_MAE_gain_over_baseline=statistics.mean(deltas),paired_MAE_gain_SD=statistics.stdev(deltas),seeds_MAE_better=sum(x>0 for x in deltas))
  groups.append(row)
 status='completed'if len(results)==len(reg['jobs'])and not errors else'partial_or_failed'
 minimum=min((x['MAE_mean'] for x in groups),default=None)
 eligible=[x for x in groups if x['MAE_mean']<=minimum+1e-8]if groups else[]
 best=min(eligible,key=lambda x:(-(x['Corr_mean']if x['Corr_mean']is not None else -2),[p['name']for p in reg['plan']['presets']].index(x['preset'])))if eligible else None
 summary=dict(status=status,expected_runs=len(reg['jobs']),complete_runs=len(results),pending=pending,errors=errors,per_run=results,per_preset=groups,selected_by_complete_VALID=best if status=='completed'else None,provisional_best_from_completed_presets=best if status!='completed'else None,selection_rule='lowest three-seed mean native VALID MAE; ties within1e-8 higher mean Corr then preset registration order',interpretation='exploratory development on previously used VALID; no independent TEST claim',TEST_used=False,workflow_protocol_SHA256=reg['workflow_protocol_SHA256'])
 baseline=next((g for g in groups if g['preset']=='baseline'),None)
 summary['practical_gain_MAE_threshold']=reg['plan'].get('practical_gain_MAE',.005)
 summary['Corr_drop_tolerance']=reg['plan'].get('Corr_tolerance',.005)
 summary['practical_VALID_gain_supported']=bool(status=='completed'and best and baseline and baseline['MAE_mean']-best['MAE_mean']>=summary['practical_gain_MAE_threshold']and best.get('Corr_mean')is not None and baseline.get('Corr_mean')is not None and best['Corr_mean']>=baseline['Corr_mean']-summary['Corr_drop_tolerance'])
 if strict:
  csv_write(out/'summary/per_run.csv',results);csv_write(out/'summary/preset_summary.csv',groups)
  paired=[]
  for (preset,s),c in by.items():
   if preset=='baseline'or('baseline',s)not in by:continue
   aa=csv_rows(Path(by[('baseline',s)]['_run_dir'])/'valid_predictions.csv');bb=csv_rows(Path(c['_run_dir'])/'valid_predictions.csv');require(len(aa)==len(bb)==229,'Selected prediction count')
   require([x['id']for x in aa]==[x['id']for x in bb],'Paired prediction order differs')
   for a,b in zip(aa,bb):
    require(abs(float(a['y'])-float(b['y']))<=1e-7,'Paired label version differs')
    ea=abs(float(a['prediction'])-float(a['y']));eb=abs(float(b['prediction'])-float(b['y']));paired.append(dict(preset=preset,seed=s,id=a['id'],source_id=a.get('source_id',a['id'].split('$_$')[0]),y=a['y'],baseline_prediction=a['prediction'],candidate_prediction=b['prediction'],baseline_absolute_error=ea,candidate_absolute_error=eb,MAE_gain=ea-eb))
  csv_write(out/'summary/paired_VALID_predictions.csv',paired)
  gains=[];videos=[]
  for name in [p['name']for p in reg['plan']['presets'] if p['name']!='baseline']:
   pp=[v for v in paired if v['preset']==name]
   if not pp:continue
   gg=[v['MAE_gain']for v in pp];gains.append(dict(preset=name,N_model_segments=len(gg),improved=sum(v>1e-8 for v in gg),worsened=sum(v< -1e-8 for v in gg),near_zero=sum(abs(v)<=1e-8 for v in gg),sum_error_reduction=sum(max(v,0)for v in gg),sum_error_increase=sum(max(-v,0)for v in gg),mean_MAE_gain=statistics.mean(gg)))
   for vid in sorted(set(v['source_id']for v in pp)):
    vv=[v for v in pp if v['source_id']==vid];videos.append(dict(preset=name,source_id=vid,model_segments=len(vv),segments=len(set(v['id']for v in vv)),seeds=len(set(v['seed']for v in vv)),mean_MAE_gain=statistics.mean(v['MAE_gain']for v in vv),sum_error_reduction=sum(max(v['MAE_gain'],0)for v in vv),sum_error_increase=sum(max(-v['MAE_gain'],0)for v in vv)))
  csv_write(out/'summary/paired_gain_harm.csv',gains);csv_write(out/'summary/paired_by_source_video.csv',videos);summary['paired_gain_harm']=gains
  write(out/'summary/SUMMARY.json',summary);write(out/'FINAL_STATUS.json',{k:v for k,v in summary.items()if k not in ['per_run','per_preset']})
 return summary

def main(a):
 out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir(exist_ok=True)
 if a.command=='plan':
  v=dict(plan=plan(),jobs=jobs(out),TEST_used=False);print(json.dumps(v,ensure_ascii=False,indent=2));return 0
 if a.command=='status':
  s=summarize(out,False);print(json.dumps({k:v for k,v in s.items()if k not in ['per_run']},ensure_ascii=False,indent=2));return 0
 if a.command=='collect':
  from collect_mosi import collect
  c=collect(out);print(json.dumps(c,ensure_ascii=False));return 0
 if a.command=='preflight':preflight(out,a.gpus,a.code_only);return 0
 require(not a.code_only,'--code-only belongs to preflight')
 with locked(out):
  sig=register(out)
  for gpu in a.gpus:(out/'logs'/('worker_gpu'+str(gpu)+'.log')).touch(exist_ok=True)
  write(out/'PIPELINE_STATUS.json',dict(status='running',command=a.command,workflow_protocol_SHA256=sig['workflow_protocol_SHA256'],TEST_used=False))
  errors=[]
  try:
   pending=[j for j in jobs(out)if completed(j,sig)is None];preflight(out,a.gpus,False,len(pending))
   require((ROOT/'code/replay_mosi.py').is_file(),'Missing historical replay entry')
   require(command([sys.executable,ROOT/'code/replay_mosi.py','--resources',out/'resolved_resources.json','--out',out/'historical_replay','--device','cuda:0'],out/'logs/historical_replay.log',a.gpus[0])==0,'Historical checkpoint numerical replay failed; see logs/historical_replay.log')
   smoke(out,a.gpus,sig)
   if a.command=='run':
    event('matrix_started',pending=len(pending),expected=len(jobs(out)),gpus=a.gpus)
    lanes=[pending[i::len(a.gpus)]for i in range(len(a.gpus))]
    def lane(index):
     for j in lanes[index]:
      try:execute_job(out,j,sig,a.gpus[index])
      except Exception as e:
       with _LOCK:errors.append(dict(job=j['job_id'],error=str(e)));write(out/'FIT_FAILURES.json',errors)
       event('fit_failed',job=j['job_id'],error=str(e))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpus))as pool:
     for f in [pool.submit(lane,i)for i in range(len(a.gpus))]:f.result()
    summary=summarize(out);require(summary['status']=='completed','Incomplete matrix; see FINAL_STATUS.json')
   write(out/'PIPELINE_STATUS.json',dict(status='completed'if a.command=='run'else'smoke_completed',command=a.command,errors=errors,TEST_used=False))
  except BaseException as e:
   write(out/'PIPELINE_STATUS.json',dict(status='partial_or_failed',command=a.command,error=repr(e),errors=errors,TEST_used=False))
   with _LOCK:
    for p in ACTIVE.values():
     try:p.terminate()
     except Exception:pass
   raise
  finally:
   from collect_mosi import collect
   try:event('archive_ready',**collect(out))
   except Exception as e:event('collection_failed',error=repr(e));write(out/'COLLECTION_FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()))
 return 0
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['plan','preflight','smoke','run','collect','status']);p.add_argument('--output',default=os.environ.get('RESULT_ROOT',DEFAULT));p.add_argument('--gpus',nargs='+',default=os.environ.get('GPUS','0 1').split());p.add_argument('--code-only',action='store_true');a=p.parse_args();require(a.gpus,'At least one GPU required');sys.exit(main(a))

