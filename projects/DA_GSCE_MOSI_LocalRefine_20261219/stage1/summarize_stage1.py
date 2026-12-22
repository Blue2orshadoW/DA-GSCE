from pathlib import Path
from importlib import metadata
import json,csv,sys,hashlib,gzip,time
import numpy as np
from sklearn.metrics import f1_score,accuracy_score
BASE=Path(__file__).resolve().parent
PRIOR=Path(r'F:\MSA新方向\DA_GSCE_五指标与基线目标_20261218\local_probe')
sys.path.insert(0,str(BASE/'package'/'code'))
from expanded_metrics import compute_metrics
METRICS=('MAE','Corr','Non0_Acc2','Non0_F1','Acc7')
PRESETS=('slow_head','lower_head','ema')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def preds(p):
 with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def write(name,v):(BASE/name).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def independent(y,p):
 mask=y!=0.;t=y[mask]>0.;q=p[mask]>0.
 return dict(MAE=float(np.abs(y-p).mean()),Corr=float(np.corrcoef(y,p)[0,1]),Non0_Acc2=float(accuracy_score(t,q)),Non0_F1=float(f1_score(t,q,average='weighted',zero_division=0)),Acc7=float((np.rint(np.clip(y,-3,3))==np.rint(np.clip(p,-3,3))).mean()))
records=[];configs=[];orders=[];rows_by_arm={};checks_pilot={}
for name in PRESETS:
 folder=BASE/'runs'/(name+'_seed2026')
 comp=read(folder/'COMPLETE.json');config=read(folder/'config.json');hist=read(folder/'history.json');rows=preds(folder/'valid_predictions.csv')
 y=np.asarray([float(r['y'])for r in rows]);p=np.asarray([float(r['prediction'])for r in rows]);met=independent(y,p);second=compute_metrics(y,p,'MOSI')
 for key in METRICS:
  assert abs(comp['VALID'][key]-met[key])<1e-12,(name,key)
  assert abs(second[key]-met[key])<1e-12,(name,key,'expanded')
 selected=min(hist,key=lambda h:h['VALID']['MAE'])
 assert abs(comp['VALID']['MAE']-selected['VALID']['MAE'])<1e-6
 assert comp['VALID']['N']==229 and second['Non0_N']==216 and len(rows)==229
 assert config['epochs']==32 and config['patience']==6
 assert comp['epochs_trained']<=32 and comp['optimizer_steps']==41*comp['epochs_trained'] and comp['TEST_used'] is False
 assert comp['selected_reload_MAE_gap']==0. and comp['selected_reload_prediction_max_gap']==0.
 assert len(list((folder/'epochs').glob('valid_epoch_*.csv.gz')))==comp['epochs_trained']
 if comp['epochs_trained']<32:assert comp['epochs_trained']-comp['selected_epoch']==6
 pilot_hist=read(PRIOR/'runs'/(name+'_seed2026')/'history.json')
 common=min(len(hist),len(pilot_hist));prefix=[max(abs(hist[i]['VALID'][k]-pilot_hist[i]['VALID'][k])for k in METRICS)for i in range(common)]
 checks_pilot[name]=dict(common_epochs=common,max_five_metric_gap=max(prefix),same_initial_state=comp['initial_state_SHA256']==read(PRIOR/'runs'/(name+'_seed2026')/'COMPLETE.json')['initial_state_SHA256'])
 records.append(dict(preset=name,seed=2026,selected_epoch=comp['selected_epoch'],epochs_trained=comp['epochs_trained'],max_epochs=32,patience=6,optimizer_steps=comp['optimizer_steps'],TRAIN_N=config['TRAIN_N'],VALID_N=229,Non0_N=216,**met,seconds=comp['seconds'],mean_epoch_seconds=float(np.mean([h['epoch_seconds']for h in hist])),max_GPU_allocated_GiB=max(h['peak_GPU_allocated_GiB']for h in hist),selected_reload_MAE_gap=comp['selected_reload_MAE_gap'],selected_reload_prediction_max_gap=comp['selected_reload_prediction_max_gap'],independent_rescore_passed=True,sklearn_correct_weighted_F1_passed=True,predictions=str(folder/'valid_predictions.csv'),checkpoint_SHA256=comp['checkpoint_SHA256'],selected_weight_state=comp['selected_weight_state']))
 configs.append(config);orders.append(read(folder/'train_order_SHA_by_epoch.json'));rows_by_arm[name]=rows
control=records[0]
for r in records:
 gains={k:(control[k]-r[k]if k=='MAE'else r[k]-control[k])for k in METRICS}
 r.update(gains_vs_slow_head=gains,all_five_strictly_improved=all(v>1e-12 for v in gains.values()),all_five_nonworse=all(v>=-1e-12 for v in gains.values()),both_regression_improved=gains['MAE']>1e-12 and gains['Corr']>1e-12,classifications_nonworse=all(gains[k]>=-1e-12 for k in ('Non0_Acc2','Non0_F1','Acc7')))
common=min(map(len,orders));common_keys=[str(i)for i in range(1,common+1)]
paired={'identical_initial_state':len({c['initial_state_SHA256']for c in configs})==1,'identical_parameters':all(c['parameters']==configs[0]['parameters']for c in configs),'identical_sample_order':len({sha(BASE/'runs'/(n+'_seed2026')/'sample_order.csv')for n in PRESETS})==1,'identical_common_epoch_TRAIN_order':all(all(o[k]==orders[0][k]for k in common_keys)for o in orders),'common_order_epochs':common,'same_max_budget_and_patience':all(c['epochs']==32 and c['patience']==6 and c['batch_size']==4 and c['accumulation']==8 for c in configs),'same_BERT_SHA':all(c['BERT_files_SHA256']==configs[0]['BERT_files_SHA256']for c in configs),'same_cache_manifest_SHA':len({c['cache_manifest_SHA256']for c in configs})==1,'same_executed_code_SHA':all(c['code_SHA256']==configs[0]['code_SHA256']for c in configs),'code_unchanged_from_pilot':configs[0]['code_SHA256']==read(PRIOR/'runs'/'slow_head_seed2026'/'config.json')['code_SHA256']}
assert all(v for k,v in paired.items()if isinstance(v,bool)),paired
base_rows=rows_by_arm['slow_head'];ids=[r['id']for r in base_rows];sources=np.asarray([r['source_id']for r in base_rows]);videos=sorted(set(sources));video_rows=[];video_summary={}
for name in PRESETS[1:]:
 rows=rows_by_arm[name];assert [r['id']for r in rows]==ids
 assert [r['y']for r in rows]==[r['y']for r in base_rows]
 delta=np.asarray([float(b['absolute_error'])-float(r['absolute_error'])for b,r in zip(base_rows,rows)])
 per=[];loo=[]
 for video in videos:
  mask=sources==video;gain=float(delta[mask].mean());per.append(gain);loo.append(float(delta[~mask].mean()))
  video_rows.append(dict(preset=name,source_id=video,N=int(mask.sum()),MAE_gain_vs_slow_head=gain,control_MAE=float(np.mean([float(r['absolute_error'])for i,r in enumerate(base_rows)if mask[i]])),candidate_MAE=float(np.mean([float(r['absolute_error'])for i,r in enumerate(rows)if mask[i]])),leave_this_video_out_MAE_gain=float(delta[~mask].mean())))
 video_summary[name]=dict(video_N=len(videos),positive_MAE_gain_videos=sum(x>1e-12 for x in per),negative_MAE_gain_videos=sum(x< -1e-12 for x in per),tied_videos=sum(abs(x)<=1e-12 for x in per),sample_weighted_MAE_gain=float(delta.mean()),video_balanced_mean_MAE_gain=float(np.mean(per)),minimum_leave_one_video_out_MAE_gain=min(loo),maximum_leave_one_video_out_MAE_gain=max(loo),all_leave_one_video_out_gains_positive=min(loo)>0.,diagnostic_only=True)
with (BASE/'STAGE1_PAIRED_VIDEO_GAINS.csv').open('w',encoding='utf-8-sig',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(video_rows[0]));w.writeheader();w.writerows(video_rows)
write('STAGE1_PAIRED_VIDEO_SUMMARY.json',video_summary)
limitations=['Single paired seed2026, original initialization each arm, maximum32epochs patience6; not three-seed formal evidence.','VALID has been reused for development; video grouping is diagnostic and does not create a fresh holdout.','No TEST used. These are local Torch2.8/CUDA12.8/Transformers4.57.6 results, not cloud Torch1.9 or published TEST superiority.','Non0 Acc2/F1 exclude13 zero-label records and use216 records; MAE/Corr/Acc7 use all229.','All five metrics are from each arm\'s single complete-VALID minimum-MAE checkpoint; no threshold tuning.']
runtime_record=dict(interpreter=sys.executable,python=sys.version.split()[0],torch_distribution=metadata.version('torch'),transformers=metadata.version('transformers'),numpy=np.__version__,scope='local exploratory runtime, actual trainer asserts torch2.8; no cloud numerical equivalence')
result=dict(runtime=runtime_record,schema='MOSI_local_torch28_fullbudget_stage1_v1',status='completed',TEST_used=False,local_exploration=True,formal_cloud_numerical_protocol=False,seed_count=1,selection='Each arm full VALID minimum native MAE only, improvement>1e-6, patience6, max32; same selected model for all5metrics',paired_checks=paired,pilot_prefix_checks=checks_pilot,records=records,paired_video_gains=video_summary,limitations=limitations,artifacts=dict(pre_registration=str(BASE/'EXECUTION_PREREGISTRATION.json'),plan=str(BASE/'package'/'configs'/'LOCAL_TRAINING_PLAN.json'),snapshot=str(BASE/'STAGE1_SNAPSHOT_SHA256.json'),video_rows=str(BASE/'STAGE1_PAIRED_VIDEO_GAINS.csv')))
write('STAGE1_SUMMARY.json',result)
with(BASE/'STAGE1_METRICS.csv').open('w',encoding='utf-8-sig',newline='')as f:
 keys=['preset','seed','selected_epoch','epochs_trained',*METRICS,'seconds','max_GPU_allocated_GiB','all_five_strictly_improved','all_five_nonworse']
 w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r[k]for k in keys}for r in records)
lines=['MOSI 本地全预算配对探索 stage1','','TRAIN1284 / VALID229，Non0分类216；seed2026；每组最大32轮，patience6；从同一原始初始化重训。每组只按完整VALID原生MAE选模型，以下五指标均来自该同一模型。','','| preset | selected / trained epoch | MAE↓ | Corr↑ | Non0 Acc2↑ | weighted F1↑ | Acc7↑ | seconds |','|---|---:|---:|---:|---:|---:|---:|---:|']
for r in records:lines.append('| '+r['preset']+' | '+str(r['selected_epoch'])+' / '+str(r['epochs_trained'])+' | '+' | '.join(f'{r[k]:.6f}'for k in METRICS)+' | '+f'{r["seconds"]:.2f}'+' |')
lines+=['','初始化、参数、逐轮共同TRAIN顺序、输入、执行代码、最大预算和patience均已验证配对。独立NumPy/sklearn重算五指标、正确加权F1和选中checkpoint逐例重载均通过。','']
for r in records[1:]:
 g=r['gains_vs_slow_head'];v=video_summary[r['preset']];lines.append(r['preset']+' 相对slow_head：MAE改善 '+f'{g["MAE"]:.6f}'+', Corr变化 '+f'{g["Corr"]:+.6f}'+', Non0 Acc2变化 '+f'{100*g["Non0_Acc2"]:+.3f}pp'+', weighted F1变化 '+f'{100*g["Non0_F1"]:+.3f}pp'+', Acc7变化 '+f'{100*g["Acc7"]:+.3f}pp'+'. 视频MAE改善 '+str(v['positive_MAE_gain_videos'])+'/'+str(v['video_N'])+'；留一视频最小MAE改善 '+f'{v["minimum_leave_one_video_out_MAE_gain"]:.6f}'+'。')
lines+=['',*limitations,'']
(BASE/'STAGE1_READOUT.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps(dict(status='completed',paired_checks=paired,pilot_prefix_checks=checks_pilot,records=records,video_gains=video_summary),ensure_ascii=True))

