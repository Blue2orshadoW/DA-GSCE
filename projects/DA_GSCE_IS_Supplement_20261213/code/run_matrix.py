import argparse,os,sys,json,shutil,time,subprocess,concurrent.futures
from pathlib import Path
from common import ROOT,read,write,sha,event

def tasks(datasets,seeds,stage):
 out=[]
 for ds in datasets:
  if stage in ('core','all'):
   for seed in seeds:
    for arm,loss in [('baseline','l1'),('no_local_AV_identity','l1'),('linear_readout','l1'),('baseline','smooth_l1')]:
     setting='core_'+('smooth_l1' if loss!='l1' else arm)
     out.append(dict(dataset=ds,seed=seed,arm=arm,loss=loss,lr=.0005,actual_head_width=77,setting=setting))
  if stage in ('sensitivity','all'):
   for lr in [.00025,.001]:out.append(dict(dataset=ds,seed=2026,arm='baseline',loss='l1',lr=lr,actual_head_width=77,setting='lr_'+str(lr)))
   for width in [48,112]:out.append(dict(dataset=ds,seed=2026,arm='baseline',loss='l1',lr=.0005,actual_head_width=width,setting='width_'+str(width)))
 for t in out:t['job_id']=t['dataset']+'__'+t['setting']+'__seed'+str(t['seed'])
 return out

def done(out,t,resources=None):
 p=out/'runs'/t['job_id']/'complete.json'
 if not p.is_file():return False
 c=read(p)
 if c.get('status')!='completed' or c.get('TEST_used') or c.get('dataset')!=t['dataset'] or c.get('seed')!=t['seed']:return False
 pro=read(p.parent/'protocol.json');ct=pro['contract']
 if any(ct[k]!=t[k] for k in ['dataset','seed','arm','loss','actual_head_width','lr']):raise ValueError('Completed task configuration mismatch')
 if any(sha(ROOT/n)!=v for n,v in ct['code_SHA256'].items()):raise ValueError('Code changed after completed result; do not mix versions')
 if c.get('contract_SHA256')!=pro['contract_SHA256']:raise ValueError('Contract mismatch')
 if resources is not None:
  v=resources['datasets'][t['dataset']]
  if ct['cache_manifest_SHA256']!=v['cache']['manifest_SHA256'] or ct['BERT_files']!=v['bert']['files_SHA256']:raise ValueError('Current resources differ from completed task; do not mix cached results')
 return (p.parent/'valid_predictions.csv').is_file() and (p.parent/'valid_representations.npz').is_file()

def main(a):
 out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir(exist_ok=True)
 r=read(out/'resources.json')
 if r['status']!='ready_for_real_smoke':raise RuntimeError('Resources blocked')
 selected=tasks(a.datasets,a.seeds,a.stage)
 # Sensitivity central points are the same baseline core tasks, never a different retraining.
 if a.stage=='sensitivity':
  centers=tasks(a.datasets,[2026],'core');selected=[x for x in centers if x['setting']=='core_baseline']+selected
 pending=[t for t in selected if not done(out,t,r)];reuse=sum(1 for t in pending if t['setting']=='core_baseline' and r['datasets'][t['dataset']]['baseline_checkpoints'][str(t['seed'])]['eligible_for_replay'])
 pending_new=len(pending)-reuse;free=shutil.disk_usage(out).free/2**30;need=pending_new*.12+len(a.gpus)*.40+1.
 registration={'stage':a.stage,'tasks':selected,'expected_tasks':len(selected),'pending_new_fits':pending_new,'baseline_replay_candidates':reuse,'output_realpath':str(out),'disk_free_GiB':free,'estimated_needed_GiB':need,'TEST_locked':True,'budgets':{'max_epochs':32,'patience':6,'effective_batch':32,'default_lr':.0005,'BERT_lr':.00002,'weight_decay':.0001}}
 write(out/('REGISTRATION_'+a.stage+'.json'),registration);event('matrix_registered',expected=len(selected),already_complete=len(selected)-len(pending),pending_new_fits=pending_new,baseline_replays=reuse,free_GiB=free,required_GiB=need)
 if a.plan_only:return
 if free<need:raise RuntimeError('Actual output mount free %.2fGiB < estimate %.2fGiB; no new fit started'%(free,need))
 smoke=out/'REAL_BATCH_SMOKE.json'
 if not smoke.is_file() or read(smoke).get('status')!='passed_real_pretrained_batch':raise RuntimeError('Run scripts/smoke.sh first; local tiny-encoder QA is not sufficient')
 # Local mutex prevents accidentally launching two queues into the same output tree.
 from recover_lock import recover
 lock=out/'RUNNING.lock'
 if lock.exists():event('lock_inspection',**recover(out))
 try:fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
 except FileExistsError:raise RuntimeError('RUNNING.lock exists. Check its PID; remove only after confirming that process ended.')
 os.write(fd,str(os.getpid()).encode());os.close(fd);write(out/'FINAL_STATUS.json',{'status':'running','stage':a.stage,'expected_tasks':len(selected),'completed':len(selected)-len(pending),'TEST_used':False})
 failures=[]
 def lane(gpu,assigned):
  for t in assigned:
   log=out/'logs'/(t['job_id']+'.log');cmd=[sys.executable,str(ROOT/'code/train_supplement.py'),'--resources',str(out/'resources.json'),'--dataset',t['dataset'],'--seed',str(t['seed']),'--arm',t['arm'],'--loss',t['loss'],'--actual-head-width',str(t['actual_head_width']),'--lr',str(t['lr']),'--job-id',t['job_id'],'--output',str(out/'runs'),'--device','cuda:0']
   env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4');event('fit_started',gpu=gpu,task=t,log=str(log))
   with log.open('ab') as f:result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
   if result.returncode!=0:failures.append({'job_id':t['job_id'],'gpu':gpu,'returncode':result.returncode,'log':str(log)});event('fit_failed',**failures[-1])
   else:event('fit_completed',job_id=t['job_id'],gpu=gpu)
   complete=sum(done(out,x,r) for x in selected);write(out/'FINAL_STATUS.json',{'status':'running','stage':a.stage,'expected_tasks':len(selected),'completed':complete,'failures':failures,'TEST_used':False})
 try:
  with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
   fs=[pool.submit(lane,gpu,pending[i::len(a.gpus)]) for i,gpu in enumerate(a.gpus)]
   for f in fs:f.result()
  complete=sum(done(out,t,r) for t in selected);status='completed' if complete==len(selected) and not failures else 'partial_or_failed'
  write(out/'FINAL_STATUS.json',{'status':status,'stage':a.stage,'expected_tasks':len(selected),'completed':complete,'failures':failures,'TEST_used':False});event('matrix_finished',status=status,completed=complete,expected=len(selected))
 finally:
  if lock.exists() and lock.read_text().strip()==str(os.getpid()):lock.unlink()
 if failures:raise RuntimeError('Some fits failed; completed tasks are preserved for resume')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',default=os.environ.get('RESULT_ROOT','/root/autodl-tmp/DA_GSCE_IS_Supplement_20261213_results'));p.add_argument('--datasets',nargs='+',default=['CH_SIMS','CH_SIMSV2','MOSI']);p.add_argument('--seeds',type=int,choices=[2026,2027,2028],nargs='+',default=[2026,2027,2028]);p.add_argument('--gpus',nargs='+',default=['0','1']);p.add_argument('--stage',choices=['core','sensitivity','all'],default='all');p.add_argument('--plan-only',action='store_true');main(p.parse_args())
