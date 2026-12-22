"""Run actual local pretrained 8+8 checks, never count these as research fits."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def main(a):
 resources=json.loads(Path(a.resources).read_text(encoding='utf-8-sig'));stamp=time.strftime('%Y%m%d_%H%M%S');out=Path(a.output)/stamp;results=[];blocked=[]
 for ds in a.datasets:
  r=resources['datasets'].get(ds,{})
  if not r.get('full_training_ready'):blocked.append(ds);continue
  for arm in a.arms:
   v=r['resolved'];log=out/(ds+'__'+arm+'.log');log.parent.mkdir(parents=True,exist_ok=True)
   cmd=[sys.executable,str(ROOT/'code/train_complete.py'),'--dataset',ds,'--data',v['data'],'--bert',v['bert'],'--descriptions',v['descriptions'],'--cache',v['cache'],'--output',str(out/'runs'),'--setting','pretrained_smoke','--arm',arm,'--device','cuda','--smoke','--batch-size','4','--eval-batch-size','4']
   print(json.dumps({'event':'pretrained_smoke_started','dataset':ds,'arm':arm,'log':str(log)}),flush=True)
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
   with log.open('w',encoding='utf8')as f:rc=subprocess.call(cmd,cwd=str(ROOT),env=env,stdout=f,stderr=subprocess.STDOUT)
   complete=out/'runs'/ds/'pretrained_smoke'/arm/'seed_2026'/'complete.json'
   record=dict(dataset=ds,arm=arm,returncode=rc,log=str(log),scope='actual local pretrained encoder; eight TRAIN/eight VALID; pipeline QA only')
   if rc==0 and complete.is_file():
    c=json.loads(complete.read_text(encoding='utf8'));record['passed']=c.get('status')=='smoke_passed'and c['VALID']['N']==8 and c['selected_reload_MAE_gap']<=1e-6
   else:record['passed']=False
   results.append(record);write(out/'SMOKE_STATUS.json',dict(results=results,blocked_datasets=blocked,TEST_used=False))
   if not record['passed']:raise RuntimeError('Actual pretrained smoke failed: '+str(log))
 status='passed_for_available_datasets'if results else'blocked'
 final=dict(status=status,results=results,blocked_datasets=blocked,TEST_used=False,research_performance=False)
 write(out/'SMOKE_STATUS.json',final);write(Path(a.output)/'LATEST_SMOKE_STATUS.json',dict(final,path=str(out)))
 if not results:raise RuntimeError('No pretrained dataset is ready')
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--resources',required=True);p.add_argument('--datasets',nargs='+',default=['CH_SIMS','CH_SIMSV2','MOSI']);p.add_argument('--arms',nargs='+',default=['full','plain_concat','no_T']);p.add_argument('--gpu',default='0');p.add_argument('--output',default=str(ROOT/'outputs/smoke'));main(p.parse_args())
