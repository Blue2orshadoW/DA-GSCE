"""Summarize full VALID predictions; no source selection or TEST scoring."""
from pathlib import Path
import argparse,csv,json,itertools,statistics,tarfile,hashlib
from common import ROOT,read,write,event

def dump(path,rows):
 if not rows:return
 with Path(path).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main(a):
 out=Path(a.output).resolve();report=out/'reports';report.mkdir(exist_ok=True);runs=[];pred={}
 for p in sorted((out/'runs').glob('*/complete.json')):
  c=read(p);pr=read(p.parent/'protocol.json');ct=pr['contract']
  if c['status']!='completed':continue
  runs.append({'job_id':c['job_id'],'dataset':c['dataset'],'seed':c['seed'],'arm':ct['arm'],'loss':ct['loss'],'lr':ct['lr'],'actual_head_width':ct['actual_head_width'],'MAE':c['VALID']['MAE'],'Corr':c['VALID']['Corr'],'Acc3':c['VALID']['Acc3'],'selected_epoch':c['selected_epoch'],'registered_parameters':c['parameters']['registered'],'trainable_parameters':c['parameters']['trainable'],'training_performed':c['training_performed']})
  with (p.parent/'valid_predictions.csv').open(encoding='utf-8-sig',newline='') as f:pred[c['job_id']]=list(csv.DictReader(f))
 dump(report/'VALID_per_run.csv',runs)
 agg=[]
 keys=sorted({(r['dataset'],r['arm'],r['loss'],r['lr'],r['actual_head_width']) for r in runs})
 for k in keys:
  z=[r for r in runs if (r['dataset'],r['arm'],r['loss'],r['lr'],r['actual_head_width'])==k];row=dict(zip(['dataset','arm','loss','lr','actual_head_width'],k));row['seeds_N']=len(z)
  for metric in ['MAE','Corr','Acc3']:
   val=[r[metric] for r in z if r[metric] is not None];row[metric+'_mean']=statistics.mean(val) if val else None;row[metric+'_sample_SD']=statistics.stdev(val) if len(val)>1 else None
  agg.append(row)
 dump(report/'VALID_mean_SD.csv',agg)
 sensitivity=[r for r in runs if r['seed']==2026 and r['arm']=='baseline' and r['loss']=='l1' and ((r['actual_head_width']==77 and r['lr'] in [.00025,.0005,.001]) or (r['lr']==.0005 and r['actual_head_width'] in [48,77,112]))]
 dump(report/'VALID_sensitivity_seed2026.csv',sensitivity)
 write(report/'SENSITIVITY_SEED_POLICY.json',{'all_points_seed':2026,'center':'same baseline seed2026 only; never insert the three-seed baseline mean','unique_tasks_when_complete':15,'core_ablation_policy':'paired three-seed mean plus sampleSD'})
 paired=[]
 for r in runs:
  baseline=r['dataset']+'__core_baseline__seed'+str(r['seed'])
  if baseline not in pred or r['job_id']==baseline:continue
  rr=pred[r['job_id']];bb=pred[baseline]
  if [x['id'] for x in rr]!=[x['id'] for x in bb] or [x['y'] for x in rr]!=[x['y'] for x in bb]:raise ValueError('Paired prediction IDs/labels differ')
  for x,y in zip(rr,bb):paired.append({'dataset':r['dataset'],'seed':r['seed'],'job_id':r['job_id'],'id':x['id'],'y':float(x['y']),'baseline_prediction':float(y['prediction']),'variant_prediction':float(x['prediction']),'error_difference_variant_minus_baseline':float(x['absolute_error'])-float(y['absolute_error'])})
 dump(report/'VALID_paired_error_differences.csv',paired)
 archive=out/'DA_GSCE_IS_Supplement_review.tar.gz';files=[]
 for p in out.rglob('*'):
  if not p.is_file() or p==archive or p.name=='COLLECTION_RECEIPT.json':continue
  rel=p.relative_to(out)
  if p.suffix in ('.pt','.pth','.bin','.safetensors','.npy') or 'cache' in rel.parts:continue
  if p.suffix.lower() in ('.json','.csv','.log','.npz','.md'):files.append(p)
 with tarfile.open(archive,'w:gz') as tf:
  for p in files:tf.add(p,arcname=p.relative_to(out).as_posix(),recursive=False)
 receipt={'archive':str(archive),'bytes':archive.stat().st_size,'SHA256':hashlib.sha256(archive.read_bytes()).hexdigest(),'files':len(files),'complete_runs':len(runs),'includes_weights':False,'includes_original_data_or_BERT':False,'includes_derived_VALID_representations':True,'TEST_used':False,'status':read(out/'FINAL_STATUS.json').get('status') if (out/'FINAL_STATUS.json').exists() else 'not_started'}
 write(out/'COLLECTION_RECEIPT.json',receipt);event('archive_ready',**receipt)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);main(p.parse_args())
