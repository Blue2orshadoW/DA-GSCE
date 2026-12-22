"""Bounded development matrix. No TEST reader, no automatic hyperparameter search."""
import argparse,concurrent.futures,csv,hashlib,json,os,subprocess,sys,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CORE=('full','frozen_text','no_description','no_av_context','plain_concat')
INPUTS=('no_T','no_A_GA','no_V_GV','no_GA','no_GV')
SENS={'lr_low':{'lr':.00025,'head_width':128},'lr_high':{'lr':.001,'head_width':128},
      'head64':{'lr':.0005,'head_width':64},'head256':{'lr':.0005,'head_width':256}}

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb')as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csvrows(p):
 with open(p,encoding='utf8',newline='')as f:return list(csv.DictReader(f))
def check_run(folder,dataset,arm,seed,settings):
 import numpy as np
 complete=read(folder/'complete.json');protocol=read(folder/'protocol.json')
 if complete['status']!='completed' or complete['seed']!=seed or protocol['amp']:raise ValueError('Incomplete or mismatched run')
 if protocol.get('dataset')!=dataset or protocol.get('arm')!=arm or protocol.get('setting')!=settings:raise ValueError('Wrong registered run identity')
 if sha(folder/'best.pt')!=complete['checkpoint_SHA256']:raise ValueError('Checkpoint SHA changed')
 for name,h in protocol['code_SHA256'].items():
  if sha(ROOT/'code'/name)!=h:raise ValueError('Existing registered run source changed: '+name)
 rows=csvrows(folder/'valid_predictions.csv');p=np.asarray([float(r['prediction'])for r in rows]);y=np.asarray([float(r['y'])for r in rows]);mae=float(abs(p-y).mean())
 if len(set(r['id']for r in rows))!=len(rows)or len(rows)!=complete['VALID']['N']or abs(mae-complete['VALID']['MAE'])>1e-10:raise ValueError('CSV metrics/count differ')
 return complete

def matrix(datasets,seeds,stage):
 result=[]
 for ds in datasets:
  arms=CORE if stage=='core'else INPUTS if stage=='inputs'else CORE+INPUTS if stage=='all'else ()
  for arm in arms:
   for seed in seeds:result.append(dict(dataset=ds,arm=arm,seed=seed,setting='default',lr=.0005,head_width=128))
  if stage in ('sensitivity','all'):
   for name,values in SENS.items():
    for seed in seeds:result.append(dict(dataset=ds,arm='full',seed=seed,setting=name,**values))
 return result

def reused_reference(task,base,resource):
 """Reuse only independently registered SIMSv2 A/B with matching source assets."""
 if task['dataset']!='CH_SIMSV2'or task['seed']!=2026 or task['setting']!='default'or task['arm']not in ('full','frozen_text'):return None
 status_file=base/'outputs/FINAL_STATUS.json'
 if not status_file.is_file():return None
 state=read(status_file)
 if state.get('status')!='completed':return None
 arm={'full':'tuned_global','frozen_text':'frozen_global'}[task['arm']]
 folder=Path(state['runs_directory'])/arm/'seed_2026'
 if not (folder/'complete.json').is_file()or not(folder/'best.pt').is_file():return None
 c=read(folder/'complete.json');p=read(folder/'protocol.json')
 checks=[p.get('numeric_precision')=='FP32',not p.get('amp'),p.get('epochs')==32,p.get('patience')==6,
  p.get('batch_size')==4,p.get('eval_batch_size')==4,p.get('accumulation')==8,p.get('lr')==.0005,
  p.get('bert_lr')==.00002,p.get('weight_decay')==.0001,p.get('seed')==2026,
  p.get('train_N')==2722,p.get('valid_N')==647,c['VALID']['N']==647,c['selected_reload_MAE_gap']==0,
  p.get('initial_state_SHA256')=='07a7078dd46525fcf3286ae605f4804a854e63ccf28fd4f527d1be5e26395968']
 if not all(checks):raise ValueError('Existing reference protocol is not the registered A/B')
 pins={'tuned_global':'f18221949f6fd53b3fd49b3236a9f9c7b534a3be8635af7f1978129bc85d5992',
       'frozen_global':'27c12182fd4ea93dc3af273e926dbb2f5f144dc81eefbab7dae67d401d172104'}
 if sha(folder/'best.pt')!=pins[arm]or c['checkpoint_SHA256']!=pins[arm]:raise ValueError('Existing base checkpoint SHA changed')
 for name,h in p['code_SHA256'].items():
  if sha(base/'code'/name)!=h:raise ValueError('Accepted original source snapshot differs: '+name)
 from profiles import get_profile
 profile=get_profile('CH_SIMSV2');identity=resource.get('identity',{})
 if identity.get('data_SHA256')!=profile['raw_SHA256']:raise ValueError('New resource raw identity differs')
 for split,h in profile['description_SHA256'].items():
  if identity.get('banks',{}).get(split,{}).get('SHA256')!=h:raise ValueError('New resource description identity differs')
 for rel,h in p['pretrained_bert_files_SHA256'].items():
  if sha(Path(resource['resolved']['bert'])/rel)!=h:raise ValueError('New BERT resource identity differs')
 cache=Path(resource['resolved']['cache'])/'simsv2_c5327d86ff15_fullseq_v2'
 if sha(cache/'manifest.json')!=p['data_manifest_SHA256']:raise ValueError('Resource does not reuse the accepted numerical cache')
 rows=csvrows(folder/'valid_predictions.csv');import numpy as np
 if len(rows)!=647 or len({r['id']for r in rows})!=647 or abs(float(np.mean([abs(float(r['prediction'])-float(r['y']))for r in rows]))-c['VALID']['MAE'])>1e-10:raise ValueError('Existing prediction CSV differs')
 if task['arm']=='full':
  audit_file=ROOT/'outputs/receiver_audit/AUDIT_COMPLETE.json'
  if not audit_file.is_file():return None
  audit=read(audit_file)
  if audit.get('status')!='completed'or not audit.get('native_replay_all647_passed')or audit.get('root_FINAL_STATUS_SHA256')!=sha(status_file)or audit.get('checkpoint_pins',{}).get('tuned_global')!=pins[arm]or audit.get('script_SHA256')!=sha(ROOT/'code/audit_receivers.py'):raise ValueError('Replay marker is stale or not tied to the accepted B')
  for name,h in audit['files_SHA256'].items():
   if sha(audit_file.parent/name)!=h:raise ValueError('Receiver replay output changed: '+name)
 return dict(task=task,status='reused_same_protocol',source_folder=str(folder),complete=c,
  source_protocol=str(folder/'protocol.json'),no_weights_copied=True,
  resource_identity_checked=True,source_snapshot_checked=True,
  replay_scope='new B full647 replay marker'if arm=='tuned_global'else'accepted A full647 completed run and same numerical implementation QA',
  reason='same data, numerical cache, BERT files, initialization and complete training budget; no TEST use')

def main(a):
 resources=read(a.resources);available={k:v for k,v in resources['datasets'].items()if v.get('full_training_ready')}
 ds=[x for x in a.datasets if x in available];blocked=[x for x in a.datasets if x not in available]
 for x in blocked:print(json.dumps({'event':'dataset_blocked','dataset':x,'details':resources['datasets'].get(x)},ensure_ascii=False),flush=True)
 tasks=matrix(ds,a.seeds,a.stage);output=Path(a.output);results=[];pending=[];failures=[]
 for i,task in enumerate(tasks):
  task['index']=i;folder=output/task['dataset']/task['setting']/task['arm']/('seed_'+str(task['seed']))
  if (folder/'complete.json').is_file():
   try:c=check_run(folder,task['dataset'],task['arm'],task['seed'],task['setting']);results.append(dict(task=task,status='existing_verified',source_folder=str(folder),complete=c));continue
   except Exception as e:failures.append(dict(task=task,error=repr(e)));continue
  reuse=reused_reference(task,Path(a.base_root),available[task['dataset']]) if a.reuse else None
  if reuse:results.append(reuse);continue
  if folder.exists()and any(folder.iterdir()):failures.append(dict(task=task,error='Partial run preserved; select a new --output root'));continue
  pending.append(task)
 dump(output/'MATRIX_REGISTRATION.json',{'stage':a.stage,'tasks':tasks,'pending_new_fits':len(pending),'reused_or_existing':len(results),'blocked_datasets':blocked,'TEST_used':False,'predefined_budget':True})
 # Lossless frozen-BERT delta checkpoints: conservative storage reservation,
 # after source caches have been built; no checkpoints are deleted automatically.
 output.mkdir(parents=True,exist_ok=True)
 estimated_gib=sum(.012 if t['arm'] in ('frozen_text','no_T') else .14 for t in pending)+2.75
 free_gib=shutil.disk_usage(str(output)).free/2**30
 disk=dict(free_GiB=free_gib,estimated_pending_checkpoints_and_margin_GiB=estimated_gib,
  pending_fits=len(pending),checkpoint_format='lossless frozen-BERT delta, local pretrained SHA required',
  estimate_scope='conservative reservation, not actual GPU/runtime measurement',deletions_performed=False)
 dump(output/'DISK_RESERVATION.json',disk)
 if pending and free_gib<estimated_gib:
  dump(output/(a.stage+'_RESULTS.json'),{'status':'blocked_disk','stage':a.stage,'results':results,'expected_tasks':len(tasks),'result_count':len(results),'blocked_datasets':blocked,'failures':failures+[{'error':'Insufficient checkpoint storage','disk':disk}],'TEST_used':False})
  raise RuntimeError('Need approximately %.2f GiB free for pending lossless checkpoint files and margin; available %.2f GiB. No new fit started.'%(estimated_gib,free_gib))
 def worker(gpu,work):
  done=[];bad=[]
  for task in work:
   resource=available[task['dataset']]['resolved'];folder=output/task['dataset']/task['setting']/task['arm']/('seed_'+str(task['seed']));log=output/'logs'/('{}__{}__{}__{}.log'.format(task['dataset'],task['setting'],task['arm'],task['seed']));log.parent.mkdir(parents=True,exist_ok=True)
   cmd=[sys.executable,str(ROOT/'code/train_complete.py'),'--dataset',task['dataset'],'--data',resource['data'],'--bert',resource['bert'],'--descriptions',resource['descriptions'],'--cache',resource['cache'],'--output',str(output),'--arm',task['arm'],'--seed',str(task['seed']),'--setting',task['setting'],'--lr',str(task['lr']),'--head-width',str(task['head_width']),'--device','cuda','--epochs','32','--patience','6','--batch-size','4','--eval-batch-size','4','--accumulation','8']
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
   print(json.dumps({'event':'fit_started','gpu':gpu,'task':task,'log':str(log)},ensure_ascii=False),flush=True)
   with open(log,'w',encoding='utf8')as stream:rc=subprocess.call(cmd,cwd=str(ROOT),env=env,stdout=stream,stderr=subprocess.STDOUT)
   if rc:
    bad.append(dict(task=task,returncode=rc,log=str(log)));print(json.dumps({'event':'fit_failed','task':task,'log':str(log)},ensure_ascii=False),flush=True)
    if not a.continue_on_error:break
   else:
    try:c=check_run(folder,task['dataset'],task['arm'],task['seed'],task['setting']);done.append(dict(task=task,status='completed',source_folder=str(folder),complete=c))
    except Exception as e:bad.append(dict(task=task,error=repr(e),log=str(log)))
  return done,bad
 queues=[pending[i::len(a.gpus)]for i in range(len(a.gpus))]
 with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpus))as pool:
  futures=[pool.submit(worker,gpu,q)for gpu,q in zip(a.gpus,queues)]
  for future in futures:
   d,b=future.result();results+=d;failures+=b
 status='completed'if not blocked and not failures and len(results)==len(tasks)else'partial_or_blocked'
 result={'status':status,'stage':a.stage,'expected_tasks':len(tasks),'result_count':len(results),'blocked_datasets':blocked,'failures':failures,'results':results,'TEST_used':False,'scope':'fixed TRAIN/VALID matrix, developmental; no claim of SOTA or all positive ablations'}
 dump(output/(a.stage+'_RESULTS.json'),result)
 rows=[]
 for r in results:
  c=r['complete'];t=r['task'];rows.append(dict(dataset=t['dataset'],setting=t['setting'],arm=t['arm'],seed=t['seed'],provenance=r['status'],source_folder=r['source_folder'],**c['VALID'],selected_epoch=c['selected_epoch'],registered=c['parameters']['registered'],trainable=c['parameters']['trainable']))
 if rows:
  keys=list(dict.fromkeys(k for row in rows for k in row))
  with open(output/(a.stage+'_PER_RUN.csv'),'w',encoding='utf8',newline='')as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 print(json.dumps({'event':'matrix_finished','status':status,'results':len(results),'blocked':blocked},ensure_ascii=False),flush=True)
 if status!='completed':raise RuntimeError('See '+str(output/(a.stage+'_RESULTS.json')))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--resources',required=True);p.add_argument('--datasets',nargs='+',default=['CH_SIMS','CH_SIMSV2','MOSI']);p.add_argument('--seeds',nargs='+',type=int,default=[2026,2027,2028]);p.add_argument('--stage',choices=['core','inputs','sensitivity','all'],default='core');p.add_argument('--gpus',nargs='+',default=['0','1']);p.add_argument('--base-root',default='/root/DA_GSCE_ChineseFrontend_20261209');p.add_argument('--output',default=str(ROOT/'outputs/matrix'));p.add_argument('--reuse',action='store_true');p.add_argument('--continue-on-error',action='store_true');main(p.parse_args())