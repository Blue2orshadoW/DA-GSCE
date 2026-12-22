"""New fixed six-checkpoint final TEST confirmation; no optimizer or reselection."""
from pathlib import Path
import csv,json,hashlib,subprocess,sys,datetime,statistics,os,traceback
ROOT=Path(__file__).resolve().parents[1]
LOCAL=Path(r'F:\MSA新方向\DA_GSCE_MOSI_LocalRefine_20261219')
TRAINPY=Path(r'F:\chrome\CMU-MOSEI-part\v21_design_review_20261011\v58_experiment_restructure_20261029\gpu_env\Scripts\python.exe')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def csvwrite(p,rs):
 with Path(p).open('w',encoding='utf-8',newline='')as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def event(n,**kw):print(json.dumps(dict(event=n,**kw),ensure_ascii=False),flush=True)
def register():
 regfile=ROOT/'FINAL_TEST_REGISTRATION.json'
 if regfile.exists():return read(regfile)
 lockfile=LOCAL/'FINAL_RECIPE_LOCK.json';lock=read(lockfile);assets=read(LOCAL/'FINAL_TEST_ASSET_INVENTORY.json')['local_assets']
 resource=read(LOCAL/'stage1/LOCAL_RESOURCES.json')['datasets']['MOSI']
 a=dict(raw=assets['raw']['path'],bank=assets['label_free_bank']['path'],normalization=assets['TRAIN_normalization']['path'],cache=assets['current_TRAIN_VALID_cache']['path'],bert=resource['bert']['directory'])
 hashes={a['raw']:assets['raw']['SHA256'],a['bank']:assets['label_free_bank']['SHA256'],a['normalization']:assets['TRAIN_normalization']['SHA256'],str(Path(a['cache'])/'manifest.json'):assets['current_TRAIN_VALID_cache']['manifest_SHA256']}
 for rel,h in resource['bert']['files_SHA256'].items():hashes[str(Path(a['bert'])/rel)]=h
 for f,h in hashes.items():assert sha(f)==h,'Asset identity drift '+f
 jobs=[];source={str(p):sha(p)for p in sorted((ROOT/'code').glob('*.py'))}
 for j0 in lock['selected_records']:
  j=dict(j0);folder=Path(j['local_checkpoint']).parent;package=LOCAL/('stage1'if j['preset']=='lower_head'else'stage4')/'package'
  j.update(package=str(package),config=str(folder/'config.json'),complete=str(folder/'COMPLETE.json'),valid_predictions=str(folder/'valid_predictions.csv'))
  for f,k in [('local_checkpoint','checkpoint_SHA256'),('config','config_SHA256'),('complete','complete_SHA256'),('valid_predictions','prediction_SHA256')]:assert sha(j[f])==j[k],'Frozen run drift '+j[f]
  for sub in ('code','original/code','original/vendor'):
   for p in sorted((package/sub).rglob('*.py')):source[str(p)]=sha(p)
  jobs.append(j)
 assert {(j['preset'],j['seed'])for j in jobs}=={(p,s)for p in ('lower_head','last12_blocks')for s in (2026,2027,2028)}
 chinese=Path(r'F:\MSA新方向\DA_GSCE_五指标与基线目标_20261218\tables\五指标_中文合表_MOSI单表.html')
 baseline=Path(r'F:\MSA新方向\DA_GSCE_五指标稿件替换表_20261219\02_MOSI_TEST_full_precision.csv')
 reg=dict(schema='MOSI_FIXED_SCOPE_FINAL_TEST_V1',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),authorization='User explicitly requested: 固定方案进入最终 TEST 复核; use previous HTML Chinese results',recipe_lock_SHA256=sha(lockfile),jobs=jobs,assets=a,asset_files_SHA256=hashes,source_files_SHA256=source,TEST_N=686,Non0_N_expected=656,no_training=True,no_TEST_model_selection=True,no_calibration=True,no_threshold_adjustment=True,primary_report='all3 last12 checkpoints equally; mean of per-seed metrics, sample SD; paired lower_head controls',metrics=dict(MAE='raw native float64 absolute error mean',Corr='native Pearson',Acc2_F1='filter true y!=0; positive>0; weightedF1 true supports',Acc7='clip[-3,3] then round ties-even'),precision='FP32 TF32disabled; same localTorch2.8 runtime as TRAIN',batch_size=4,score_after='all6 label-free prediction files sealed',Chinese_HTML=str(chinese),Chinese_HTML_SHA256=sha(chinese),MOSI_baseline_file=str(baseline),MOSI_baseline_SHA256=sha(baseline),scope_boundary='Prior repeated VALID development and earlier MOSI TEST disclosures exist; this is a fixed final confirmation for the new recipe, not an untouched benchmark or new architecture')
 write(regfile,reg);event('registered_before_TEST',registration_SHA256=sha(regfile),checkpoints=6);return reg
def score(reg):
 import numpy as np
 rh=sha(ROOT/'FINAL_TEST_REGISTRATION.json');sealed={}
 for j in reg['jobs']:
  d=ROOT/'runs'/(j['preset']+'_seed'+str(j['seed']));z=read(d/'INFERENCE_COMPLETE.json')
  assert z['TEST_labels_materialized']is False and z['registration_SHA256']==rh and sha(d/'predictions.csv')==z['predictions_SHA256']
  sealed[d.name]=z['predictions_SHA256']
 seal=dict(all_six_predictions_sealed=True,registration_SHA256=rh,predictions_SHA256=sealed,TEST_labels_materialized=False)
 write(ROOT/'PREDICTIONS_SEALED_BEFORE_LABELS.json',seal)
 package=Path(reg['jobs'][0]['package']);sys.path.insert(0,str(package/'code'))
 import common
 from final_input import score_targets_after_seal
 from expanded_metrics import compute_metrics
 ids,y=score_targets_after_seal(reg['assets'],rh,seal)
 per=[]
 for j in reg['jobs']:
  d=ROOT/'runs'/(j['preset']+'_seed'+str(j['seed']));r=rows(d/'predictions.csv');z=read(d/'INFERENCE_COMPLETE.json')
  assert list(ids)==[x['id']for x in r]
  p=np.asarray([float(x['prediction'])for x in r],np.float64);m=compute_metrics(y,p,'MOSI')
  assert m['N']==686 and m['Non0_N']==656
  sr=[dict(x,y=float(y[i]),absolute_error=abs(float(y[i])-float(p[i])))for i,x in enumerate(r)]
  csvwrite(d/'scored_predictions.csv',sr)
  z.update(status='completed',TEST_used=True,training_performed=False,metrics=m,Non0_N=m['Non0_N'],scored_predictions_SHA256=sha(d/'scored_predictions.csv'),all_predictions_sealed_before_labels=True,registered_parameters=109666528,trainable_parameters_at_training=28511196 if j['preset']=='lower_head'else 85214172)
  write(d/'COMPLETE.json',z)
  per.append(dict(preset=j['preset'],seed=j['seed'],selected_epoch=j['selected_epoch'],N=686,Non0_N=656,**{k:m[k]for k in ('MAE','Corr','Acc2','F1','Acc7')},seconds=z['seconds'],checkpoint_SHA256=j['checkpoint_SHA256']))
 csvwrite(ROOT/'FINAL_TEST_METRICS_PER_SEED.csv',per)
 groups=[]
 for arm in ('lower_head','last12_blocks'):
  rr=[x for x in per if x['preset']==arm];g=dict(preset=arm,seeds=3,N_unique=686,Non0_N_unique=656)
  for k in ('MAE','Corr','Acc2','F1','Acc7'):g[k+'_mean']=statistics.mean(x[k]for x in rr);g[k+'_SD']=statistics.stdev(x[k]for x in rr)
  groups.append(g)
 csvwrite(ROOT/'FINAL_TEST_METRICS_MEAN_SD.csv',groups)
 gains={k:groups[0][k+'_mean']-groups[1][k+'_mean']if k=='MAE'else groups[1][k+'_mean']-groups[0][k+'_mean']for k in ('MAE','Corr','Acc2','F1','Acc7')}
 write(ROOT/'FINAL_STATUS.json',dict(status='completed_fixed_six_checkpoint_TEST',registration_SHA256=rh,completed_jobs=6,training_performed=False,no_TEST_selection=True,new_recipe_primary='last12_blocks all3seedmean',groups=groups,gains_positive_is_better=gains,unique_TEST_N=686,Non0_TEST_N=656,TEST_LABELS_READ_AFTER_PREDICTIONS_SEALED=True,prior_VALID_and_TEST_development_disclosed=True))
 event('final_TEST_scored',groups=groups,gains_positive_is_better=gains)
def main():
 reg=register();(ROOT/'logs').mkdir(exist_ok=True)
 write(ROOT/'STATUS.json',dict(status='fixed_final_inference_running',training_performed=False,TEST_labels_materialized=False))
 for j in reg['jobs']:
  key=j['preset']+'_seed'+str(j['seed']);log=ROOT/'logs'/(key+'.log')
  event('inference_start',key=key,log=str(log))
  env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
  with log.open('w',encoding='utf-8')as f:
   p=subprocess.run([str(TRAINPY),'-u','-B',str(ROOT/'code/infer_frozen.py'),'--preset',j['preset'],'--seed',str(j['seed'])],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=str(ROOT))
  if p.returncode:raise RuntimeError('Inference failed; inspect '+str(log))
  event('inference_done',key=key)
 score(reg);write(ROOT/'STATUS.json',dict(status='completed',training_performed=False,TEST_for_model_selection=False))
if __name__=='__main__':
 try:main()
 except Exception as e:
  write(ROOT/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),training_performed=False));write(ROOT/'STATUS.json',dict(status='failed_partial',error=repr(e),training_performed=False));raise
