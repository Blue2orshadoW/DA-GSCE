"""MOSI-only bounded TRAIN/VALID comparison; stdlib orchestration, no TEST reader."""
import argparse,concurrent.futures,contextlib,csv,datetime,hashlib,json,math,os,statistics,subprocess,sys,threading,time,traceback
from pathlib import Path
from resources import ROOT,read,sha
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
DEFAULT='/root/autodl-tmp/DA_GSCE_MOSI_Targeted_20261218_results'
_LOCK=threading.RLock();ACTIVE={}
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+str(threading.get_ident())+'.tmp');q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(str(q),str(p))
def event(name,**kw):print(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),event=name,**kw),ensure_ascii=False),flush=True)
def require(v,m):
 if not v:raise RuntimeError(m)
def plan():
 p=ROOT/'configs/TRAINING_PLAN.json';v=read(p);require(v.get('seeds')==[2026,2027,2028],'Expected three paired seeds');names=[x['name'] for x in v['presets']];require(names==['slow_head','lower_head','ema'] and v.get('TEST_used')is False,'Expected targeted control/lower_head/ema TRAIN/VALID plan');return v
def signature():
 v=plan();code={p.relative_to(ROOT).as_posix():sha(p)for p in sorted((ROOT/'code').glob('*.py'))};original={p.relative_to(ROOT).as_posix():sha(p)for p in sorted((ROOT/'original').rglob('*.py'))};identity=dict(plan_SHA256=sha(ROOT/'configs/TRAINING_PLAN.json'),code_SHA256=code,original_python_SHA256=original,resource_pins_SHA256=sha(ROOT/'configs/resource_pins.json'),control_reference_SHA256=sha(ROOT/'configs/CONTROL_REFERENCE.json'));identity['workflow_protocol_SHA256']=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest();return identity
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
 for rel,expected in c.get('artifacts_SHA256',{}).items():
  artifact=Path(str(rel).replace('\\','/'))
  require(not artifact.is_absolute()and '..'not in artifact.parts,'Unsafe artifact path '+str(rel))
  target=(folder/artifact).resolve()
  require(folder.resolve()in target.parents and target.is_file(),'Recorded artifact absent/outside run '+str(target))
  require(sha(target)==expected,'Recorded artifact SHA drift '+str(target))
 if receipt:
  f=folder/'WORKFLOW_RECEIPT.json';require(f.is_file(),'Workflow receipt missing '+str(folder));w=read(f);require(w['workflow_protocol_SHA256']==sig['workflow_protocol_SHA256']and w['completion_SHA256']==sha(marker),'Workflow provenance drift '+str(folder))
 checkpoint=Path(c['checkpoint_reference'])if c.get('imported_control')else folder/'best.pt'
 require(checkpoint.is_file(),'Selected checkpoint missing '+str(checkpoint))
 require(sha(checkpoint)==c['checkpoint_SHA256'],'Checkpoint SHA drift '+str(checkpoint))
 if c.get('imported_control'):
  require(c.get('training_performed')is False and c.get('control_reference_SHA256')==sha(ROOT/'configs/CONTROL_REFERENCE.json'),'Imported control provenance differs')
  for name,key in [('ORIGIN_config.json','origin_config_SHA256'),('ORIGIN_COMPLETE.json','origin_complete_SHA256')]:
   origin=folder/name
   require(origin.is_file()and sha(origin)==c.get(key),'Imported original metadata SHA drift '+str(origin))
 if job['preset']=='ema':require(str(c.get('selected_weight_state','')).lower()=='ema','EMA must be selected using EMA weights only')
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
 p=out/'preflight.json';argv=[sys.executable,ROOT/'code/preflight.py','--out',p,'--result-root',out,'--datasets','MOSI','--seeds','2026','2027','2028','--gpus']+list(gpus)+['--pending-fits',str(new_pending_count(out)if pending is None else pending)]
 if code_only:argv+=['--code-only']
 rc=command(argv,out/'logs/preflight.log')
 if rc:
  details=read(p)if p.is_file()else {}
  event('preflight_blocked_details',errors=details.get('errors',[]),disk=details.get('disk'),log=str(out/'logs/preflight.log'))
  print((out/'logs/preflight.log').read_text(encoding='utf-8',errors='replace')[-12000:],flush=True)
  raise RuntimeError('Preflight blocked; see printed details and '+str(out/'logs/preflight.log'))
 return p

def new_pending_count(out):
 from import_control import locate_control
 sig=signature();count=0;probes=[]
 for j in jobs(out):
  if completed(j,sig)is not None:continue
  if j['preset']=='slow_head':
   probe=locate_control(j['seed']);probes.append(dict(seed=j['seed'],**probe))
   if probe['available']:continue
  count+=1
 write(out/'CONTROL_AVAILABILITY.json',dict(records=probes,new_fits_required=count,TEST_used=False))
 return count

def execute_job(out,j,sig,gpu,smoke=False):
 old=completed(j,sig,smoke)
 if old:event('matching_completed_reused',job=j['job_id'],run_dir=old['_run_dir']);return old
 attempt=next_attempt(j);log=out/'logs'/(j['job_id']+'__'+attempt.name+'.log');worker=out/'logs'/('worker_gpu'+str(gpu)+'.log')
 from import_control import locate_control
 do_import=not smoke and j['preset']=='slow_head'and locate_control(j['seed'])['available']
 if do_import:
  argv=[sys.executable,ROOT/'code/import_control.py','--resources',out/'resolved_resources.json','--seed',str(j['seed']),'--job-id',j['job_id'],'--output',attempt,'--device','cuda:0','--plan',ROOT/'configs/TRAINING_PLAN.json']
 else:
  argv=[sys.executable,ROOT/'code/train_targeted.py','--resources',out/'resolved_resources.json','--dataset','MOSI','--arm','all_sources','--seed',str(j['seed']),'--job-id',j['job_id'],'--output',attempt,'--device','cuda:0','--preset',j['preset'],'--plan',ROOT/'configs/TRAINING_PLAN.json']
  if smoke:argv+=['--smoke']
 event('control_import_started'if do_import else'fit_started',job=j['job_id'],preset=j['preset'],seed=j['seed'],gpu=str(gpu),attempt=str(attempt),log=str(log),smoke=smoke)
 started=time.time();rc=command(argv,log,gpu,worker)
 if rc:raise RuntimeError('Control import/training failed (%s): %s'%(rc,str(log)))
 c=record_check(attempt,j,sig,smoke,False);require(c is not None,'Entry exited without completion '+str(attempt))
 marker=attempt/('SMOKE_COMPLETE.json'if smoke else'COMPLETE.json')
 write(attempt/'WORKFLOW_RECEIPT.json',dict(workflow_protocol_SHA256=sig['workflow_protocol_SHA256'],completion_SHA256=sha(marker),job_id=j['job_id'],seconds=time.time()-started,gpu=str(gpu),imported_control=do_import,TEST_used=False))
 event('control_import_completed'if do_import else'fit_completed',job=j['job_id'],VALID=c['VALID'],run_dir=str(attempt),smoke=smoke);return c

def smoke(out,gpus,sig):
 for preset in ['slow_head','ema']:
  j=dict(job_id='SMOKE__'+preset,preset=preset,seed=2026,root=str(out/'smoke'/preset))
  execute_job(out,j,sig,gpus[0],True)
 write(out/'SMOKE_STATUS.json',dict(status='completed',presets=['slow_head','ema'],real_pretrained_TRAIN_VALID_batch=True,TEST_used=False,workflow_protocol_SHA256=sig['workflow_protocol_SHA256']))

def csv_rows(path):
 with Path(path).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def csv_write(path,rows):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if not rows:return
 with path.open('w',encoding='utf-8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summarize(out,strict=True):
 regpath=out/'REGISTRATION.json'
 if not regpath.is_file():return dict(status='not_started',expected_runs=9,expected_new_fits=6,complete_runs=0,TEST_used=False)
 reg=read(regpath);sig={k:reg[k]for k in ['workflow_protocol_SHA256','plan_SHA256','code_SHA256']};results=[];pending=[];errors=[];by={}
 for j in reg['jobs']:
  try:
   c=completed(j,sig)
   if c is None:pending.append(j['job_id']);continue
   row=dict(job_id=j['job_id'],preset=j['preset'],seed=j['seed'],run_dir=c['_run_dir'],selected_epoch=c['selected_epoch'],epochs_trained=c.get('epochs_trained'),seconds=c['seconds'],seconds_scope='control_replay_import'if c.get('imported_control')else'training_and_selected_export',original_training_seconds=c.get('original_training_seconds'),training_performed=bool(c.get('training_performed')),imported_control=bool(c.get('imported_control')),selected_weight_state=c.get('selected_weight_state','raw'),**c['VALID']);results.append(row);by[(j['preset'],j['seed'])]=c
  except Exception as e:errors.append(dict(job=j['job_id'],error=str(e)))
 status='completed'if len(results)==len(reg['jobs'])and not errors else'partial_or_failed'
 groups=[];paired=[];gain_harm=[];video_rows=[];clip_rows=[]
 have_control=all(('slow_head',seed)in by for seed in reg['plan']['seeds'])
 if have_control:
  for (preset,seed_value),candidate in by.items():
   try:
    anchor=by[('slow_head',seed_value)]
    require(candidate['initial_state_SHA256']==anchor['initial_state_SHA256'],'Paired initialization differs: '+preset+'/'+str(seed_value))
    require(candidate['parameters']==anchor['parameters'],'Paired parameter counts differ: '+preset+'/'+str(seed_value))
    ca=read(Path(candidate['_run_dir'])/'config.json');co=read(Path(anchor['_run_dir'])/'config.json')
    for key in ['cache_manifest_SHA256','TRAIN_N','VALID_N','bert_lr','epochs','patience','batch_size','accumulation','eval_batch_size','dropout','weight_decay','decay_policy','scheduler','actual_head']:
     require(ca[key]==co[key],'Paired protocol differs for '+key+': '+preset+'/'+str(seed_value))
   except Exception as e:errors.append(dict(job=preset+'/'+str(seed_value),error=str(e)))
  if errors:status='partial_or_failed'
 for p in reg['plan']['presets']:
  rr=[x for x in results if x['preset']==p['name']]
  if len(rr)!=3:continue
  group=dict(preset=p['name'],seeds=3,MAE_mean=statistics.mean(float(x['MAE'])for x in rr),MAE_SD=statistics.stdev(float(x['MAE'])for x in rr),Corr_mean=statistics.mean(float(x['Corr'])for x in rr),Corr_SD=statistics.stdev(float(x['Corr'])for x in rr),selected_epochs=';'.join(str(x['selected_epoch'])for x in sorted(rr,key=lambda x:x['seed'])),training_fits=sum(x['training_performed']for x in rr),imported_controls=sum(x['imported_control']for x in rr),paired_MAE_gain_over_control=None,paired_MAE_gain_SD=None,seeds_MAE_better=None,positive_videos=0,video_count=0,LOO_min_gain=None,metric_gate=False,robustness_gate=False,joint_gate=False)
  if have_control:
   delta=[by[('slow_head',seed)]['VALID']['MAE']-by[(p['name'],seed)]['VALID']['MAE']for seed in reg['plan']['seeds']]
   group.update(paired_MAE_gain_over_control=statistics.mean(delta),paired_MAE_gain_SD=statistics.stdev(delta),seeds_MAE_better=sum(x>0 for x in delta))
  if have_control and p['name']!='slow_head':
   model_rows=[];clips={}
   for seed in reg['plan']['seeds']:
    aa=csv_rows(Path(by[('slow_head',seed)]['_run_dir'])/'valid_predictions.csv');bb=csv_rows(Path(by[(p['name'],seed)]['_run_dir'])/'valid_predictions.csv')
    require(len(aa)==len(bb)==229 and[x['id']for x in aa]==[x['id']for x in bb],'Paired VALID IDs differ')
    for a,b in zip(aa,bb):
     require(abs(float(a['y'])-float(b['y']))<=1e-7,'Paired label version differs')
     e0=abs(float(a['prediction'])-float(a['y']));e1=abs(float(b['prediction'])-float(b['y']));gain=e0-e1;vid=a.get('source_id',a['id'].split('$_$')[0])
     row=dict(preset=p['name'],seed=seed,id=a['id'],source_id=vid,y=a['y'],control_prediction=a['prediction'],candidate_prediction=b['prediction'],control_absolute_error=e0,candidate_absolute_error=e1,MAE_gain=gain);model_rows.append(row);clips.setdefault((a['id'],vid),[]).append(gain)
   paired.extend(model_rows);require(len(clips)==229 and all(len(g)==3 for g in clips.values()),'Missing paired seed/clip')
   cc=[dict(preset=p['name'],id=key[0],source_id=key[1],mean_MAE_gain=statistics.mean(value))for key,value in clips.items()];clip_rows.extend(cc);total=sum(x['mean_MAE_gain']for x in cc);vv=[]
   for vid in sorted(set(x['source_id']for x in cc)):
    current=[x for x in cc if x['source_id']==vid];remaining=len(cc)-len(current);require(remaining>0,'Leave-video-out analysis requires multiple original videos');one=dict(preset=p['name'],source_id=vid,unique_segments=len(current),model_segment_records=3*len(current),mean_MAE_gain=statistics.mean(x['mean_MAE_gain']for x in current),overall_MAE_gain_contribution=sum(x['mean_MAE_gain']for x in current)/len(cc),leave_video_out_MAE_gain=(total-sum(x['mean_MAE_gain']for x in current))/remaining);vv.append(one)
   video_rows.extend(vv);group.update(positive_videos=sum(x['mean_MAE_gain']>0 for x in vv),video_count=len(vv),LOO_min_gain=min(x['leave_video_out_MAE_gain']for x in vv))
   gains=[x['MAE_gain']for x in model_rows];gain_harm.append(dict(preset=p['name'],model_segment_records=len(gains),unique_segments=len(cc),improved=sum(x>1e-8 for x in gains),worsened=sum(x< -1e-8 for x in gains),near_zero=sum(abs(x)<=1e-8 for x in gains),sum_error_reduction=sum(max(x,0)for x in gains),sum_error_increase=sum(max(-x,0)for x in gains),mean_MAE_gain=statistics.mean(gains)))
   control_corr=statistics.mean(by[('slow_head',seed)]['VALID']['Corr']for seed in reg['plan']['seeds'])
   group['metric_gate']=group['paired_MAE_gain_over_control']>=reg['plan'].get('practical_gain_MAE',.005)and group['Corr_mean']>=control_corr-reg['plan'].get('Corr_tolerance',.005)
   group['robustness_gate']=group['positive_videos']>=reg['plan'].get('video_positive_required',7)and group['LOO_min_gain']>=reg['plan'].get('LOO_min_gain_required',0.)
   group['joint_gate']=group['metric_gate']and group['robustness_gate']
  groups.append(group)
 def choose(values):
  if not values:return None
  minimum=min(x['MAE_mean']for x in values);eligible=[x for x in values if x['MAE_mean']<=minimum+1e-8];return min(eligible,key=lambda x:(-x['Corr_mean'],[p['name']for p in reg['plan']['presets']].index(x['preset'])))
 best=choose(groups);promotion=choose([x for x in groups if x['preset']!='slow_head'and x['joint_gate']])if status=='completed'else None
 summary=dict(status=status,expected_runs=len(reg['jobs']),complete_runs=len(results),expected_new_fits=reg['plan'].get('expected_new_fits',6),new_fits_completed=sum(x['training_performed']for x in results),controls_reused=sum(x['imported_control']for x in results),pending=pending,errors=errors,per_run=results,per_preset=groups,selected_by_complete_VALID=best if status=='completed'else None,provisional_best_from_completed_presets=best if status!='completed'else None,promotion_candidate=promotion,development_candidate_can_advance=promotion is not None,recommended_preset=promotion['preset']if promotion else'slow_head'if status=='completed'else None,selection_rule=reg['plan']['selection'],practical_VALID_gain_supported=bool(status=='completed'and best and best['metric_gate']),video_robustness_gate_supported=bool(status=='completed'and best and best['robustness_gate']),interpretation='Exploratory repeated VALID; video diagnostics are prespecified descriptive checks, not a fresh holdout or formal significance test',TEST_used=False,workflow_protocol_SHA256=reg['workflow_protocol_SHA256'],paired_gain_harm=gain_harm)
 if strict:
  csv_write(out/'summary/per_run.csv',results);csv_write(out/'summary/preset_summary.csv',groups);csv_write(out/'summary/paired_VALID_predictions.csv',paired);csv_write(out/'summary/paired_gain_harm.csv',gain_harm);csv_write(out/'summary/paired_by_source_video.csv',video_rows);csv_write(out/'summary/seed_averaged_clip_gain.csv',clip_rows)
  write(out/'summary/SUMMARY.json',summary);write(out/'FINAL_STATUS.json',{k:v for k,v in summary.items()if k not in ['per_run','per_preset']})
 return summary

def main(a):
 out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir(exist_ok=True)
 if a.command=='plan':
  v=dict(plan=plan(),jobs=jobs(out),TEST_used=False);print(json.dumps(v,ensure_ascii=False,indent=2));return 0
 if a.command=='status':
  s=summarize(out,False);print(json.dumps({k:v for k,v in s.items()if k not in ['per_run']},ensure_ascii=False,indent=2));return 0
 if a.command=='collect':
  from collect_targeted import collect
  c=collect(out);print(json.dumps(c,ensure_ascii=False));return 0
 if a.command=='preflight':preflight(out,a.gpus,a.code_only);return 0
 require(not a.code_only,'--code-only belongs to preflight')
 with locked(out):
  sig=register(out)
  for gpu in a.gpus:(out/'logs'/('worker_gpu'+str(gpu)+'.log')).touch(exist_ok=True)
  write(out/'PIPELINE_STATUS.json',dict(status='running',command=a.command,workflow_protocol_SHA256=sig['workflow_protocol_SHA256'],TEST_used=False))
  errors=[]
  try:
   preflight(out,a.gpus,False,new_pending_count(out))
   # Import and numerically replay every available pinned control before fitting.
   from import_control import locate_control
   for j in jobs(out):
    if j['preset']=='slow_head'and completed(j,sig)is None and locate_control(j['seed'])['available']:execute_job(out,j,sig,a.gpus[0])
   pending=[j for j in jobs(out)if completed(j,sig)is None]
   preflight(out,a.gpus,False,len(pending))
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
   from collect_targeted import collect
   try:event('archive_ready',**collect(out))
   except Exception as e:event('collection_failed',error=repr(e));write(out/'COLLECTION_FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()))
 return 0
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['plan','preflight','smoke','run','collect','status']);p.add_argument('--output',default=os.environ.get('RESULT_ROOT',DEFAULT));p.add_argument('--gpus',nargs='+',default=os.environ.get('GPUS','0 1').split());p.add_argument('--code-only',action='store_true');a=p.parse_args();require(a.gpus,'At least one GPU required');sys.exit(main(a))


