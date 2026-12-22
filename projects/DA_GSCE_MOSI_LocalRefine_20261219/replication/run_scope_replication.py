"""Prepare/execute only the explicitly authorized exploratory last4-vs12 follow-up.

Standard library only. No training imports. Default is plan-only, even if an
AUTH file exists. --run without authorization also prints a plan and exits.
Never writes AUTHORIZED_REPLICATION.json or changes any stage1-5 source.
"""
import argparse,csv,datetime,hashlib,json,math,os,statistics,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
AUTH=BASE/'AUTHORIZED_REPLICATION.json'
PROTOCOL=BASE/'REPLICATION_PROTOCOL.json'
SNAPSHOT=BASE/'SOURCE_SNAPSHOT_SHA256.json'
PYTHON=Path(r'F:\chrome\CMU-MOSEI-part\v21_design_review_20261011\v58_experiment_restructure_20261029\gpu_env\Scripts\python.exe')
SIX=('slow_head','lower_head','ema','ordinal7','hybrid_mse','text_view_aux')
ORIGINAL_RUNS={
 'slow_head':ROOT/'stage1/runs/slow_head_seed2026',
 'lower_head':ROOT/'stage1/runs/lower_head_seed2026',
 'ema':ROOT/'stage1/runs/ema_seed2026',
 'ordinal7':ROOT/'stage2/runs/ordinal7_seed2026',
 'hybrid_mse':ROOT/'stage2/runs/hybrid_mse_seed2026',
 'text_view_aux':ROOT/'stage3/runs/text_view_aux_seed2026',
 'last12_blocks':ROOT/'stage4/runs/last12_blocks_seed2026'}
FIXED_KEYS=('epochs','patience','batch_size','eval_batch_size','accumulation','cpu_threads','lr','bert_lr','weight_decay','dropout','decay_policy','scheduler','warmup_ratio','end_lr_factor','use_ema','ema_decay')
METRICS=('MAE','Corr','Acc2','F1','Acc7')

def need(condition,message):
 if not condition:raise RuntimeError(message)

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
 return h.hexdigest()

def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
 tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');os.replace(str(tmp),str(path))

def under(path,parent):
 path=Path(path).resolve();parent=Path(parent).resolve()
 need(path==parent or parent in path.parents,'Path outside declared parent: '+str(path));return path

def event(stage,**fields):
 value=dict(stage=stage,time_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),TEST_used=False,rationale='exploratory_secondary_two_regression_followup',original_primary_gate_passed=False,**fields)
 write(BASE/'RUNNER_STATUS.json',value);print(json.dumps(value,ensure_ascii=True),flush=True)

def plan_report(reason='explicit_run_flag_required'):
 return dict(status='plan_only_no_GPU',reason=reason,new_seeds=[2027,2028],sequence=['2027 lower_head','2027 last12_blocks','2028 lower_head','2028 last12_blocks'],maximum_new_fits=4,AUTH_exists=AUTH.is_file(),authorization_path=str(AUTH),protocol=str(PROTOCOL),source_snapshot=str(SNAPSHOT),command_to_run='recorded_python -u -B run_scope_replication.py --run',TEST_used=False,root_authorization_required=True,rationale='exploratory_secondary_two_regression_followup',original_primary_gate_passed=False,seed2026='reference existing runs; no checkpoint copying or retraining',partial_is_final=False)

def validate_auth_fields(a):
 need(a.get('schema')=='MOSI_LAST12_MATCHED_REPLICATION_AUTH_V1' and a.get('root_authorized') is True,'Explicit root replication authorization required')
 need(a.get('rationale')=='exploratory_secondary_two_regression_followup' and a.get('original_primary_gate_passed') is False,'Postscreen exploratory rationale and failed original primary gate must be explicit')
 need(a.get('all_seven_cases_complete') is True,'All seven cases must be complete before replication')
 need(a.get('new_seeds')==[2027,2028] and a.get('control')=='lower_head' and a.get('candidate')=='last12_blocks','Fixed seeds/control/candidate identity differs')


def verify_locked_sources():
 snapshot=read(SNAPSHOT)
 for item in snapshot['files']:
  need(sha(item['path'])==item['SHA256'],'Frozen source/resource drift: '+item['path'])
 resources=read(ROOT/'stage1/LOCAL_RESOURCES.json');need(resources.get('TEST_used') is False,'Resource TEST flag differs')
 data=resources['datasets']['MOSI'];cache=Path(data['cache']['path']);manifest=read(cache/'manifest.json')
 need(sha(cache/'manifest.json')==data['cache']['manifest_SHA256'],'Cache manifest differs')
 need(manifest.get('TEST_arrays_materialized') is False and manifest.get('TEST_labels_read') is False and manifest.get('GR_used') is False,'Cache scope differs')
 for rel,digest in manifest['cache_files_SHA256'].items():
  normalized=rel.replace('\\','/')
  need(normalized=='normalization.json' or normalized.split('/')[0] in ('train','valid'),'Only TRAIN/VALID cache payload may be read')
  p=under(cache/normalized,cache);need(sha(p)==digest,'TRAIN/VALID payload drift: '+str(p))
 for rel,digest in data['bert']['files_SHA256'].items():
  p=under(Path(data['bert']['directory'])/rel,data['bert']['directory']);need(sha(p)==digest,'Local BERT reference drift: '+str(p))
 return dict(source_snapshot_SHA256=sha(SNAPSHOT),cache_manifest_SHA256=sha(cache/'manifest.json'),all_TRAIN_VALID_payload_SHA_checked=True,all_declared_BERT_files_SHA_checked=True)


def authorization():
 a=read(AUTH);validate_auth_fields(a)
 for key,path in (('runner_SHA256',Path(__file__)),('protocol_SHA256',PROTOCOL),('source_snapshot_SHA256',SNAPSHOT)):
  need(a.get(key)==sha(path),'Authorization binding differs: '+key)
 c=a.get('stage4_complete',{});expected=ORIGINAL_RUNS['last12_blocks']/'COMPLETE.json'
 need(isinstance(c.get('path'),str) and Path(c['path']).resolve()==expected.resolve(),'Authorization must bind actual full stage4 COMPLETE')
 need(c.get('SHA256')==sha(expected),'Final stage4 COMPLETE SHA differs')
 d=a.get('seven_case_decision',{});p=under(d.get('path',''),ROOT/'analysis')
 need(p.name in ('SEVEN_CASE_DECISION.json','SEVEN_CASE_DECISION_FROZEN.json') and p.is_file(),'Final seven-case decision path required')
 need(d.get('SHA256')==sha(p),'Seven-case decision SHA differs')
 decision=read(p);need(str(decision.get('status','')).startswith('complete'),'Seven-case decision is partial')
 base=read(ROOT/'stage4/package/configs/LOCAL_LAST12_PLAN.json');activation=base['activation']
 need(activation.get('root_authorized') is True and activation.get('all_six_registered_cases_complete') is True and activation.get('completed_cases')==list(SIX) and activation.get('qualifier_count')==0,'Original six-case stage4 activation differs')
 for pkey,hkey in (('six_case_decision_path','six_case_decision_SHA256'),('five_case_decision_path','five_case_decision_SHA256'),('predeclaration_path','predeclaration_SHA256')):
  need(sha(activation[pkey])==activation[hkey],'Original stage4 frozen activation evidence drift: '+pkey)
 need(base['base_raw']=='lower_head','This matched follow-up is fixed to lower_head')
 return a


def independently_score(rows):
 need(rows,'Empty prediction rows');y=[float(r['y']) for r in rows];p=[float(r['prediction']) for r in rows];n=len(y)
 need(all(math.isfinite(v) for v in y+p),'Nonfinite prediction or label')
 ym=statistics.mean(y);pm=statistics.mean(p);yy=[v-ym for v in y];pp=[v-pm for v in p];den=math.sqrt(sum(v*v for v in yy)*sum(v*v for v in pp));corr=sum(a*b for a,b in zip(yy,pp))/den if den else None
 nonzero=[i for i,v in enumerate(y) if v!=0.];t=[y[i]>0 for i in nonzero];q=[p[i]>0 for i in nonzero]
 weighted=0.
 for label in (False,True):
  true_count=sum(v==label for v in t);pred_count=sum(v==label for v in q);tp=sum(a==label and b==label for a,b in zip(t,q));div=true_count+pred_count
  weighted+=true_count*(2.*tp/div if div else 0.)
 return dict(N=n,Non0_N=len(nonzero),MAE=statistics.mean(abs(a-b) for a,b in zip(y,p)),Corr=corr,Acc2=sum(a==b for a,b in zip(t,q))/len(t) if t else None,F1=weighted/len(t) if t else None,Acc7=sum(round(min(3.,max(-3.,a)))==round(min(3.,max(-3.,b))) for a,b in zip(y,p))/n)


def audit_run(folder,preset,seed,original=False):
 folder=Path(folder);marker=folder/'COMPLETE.json';c=read(marker);cfg=read(folder/'config.json')
 need(c.get('status')=='completed' and c.get('smoke') is False and c.get('TEST_used') is False and cfg.get('TEST_used') is False,'Incomplete/smoke/TEST run: '+str(folder))
 need(c.get('dataset')=='MOSI' and c.get('arm')=='all_sources' and c.get('preset')==preset and c.get('seed')==seed and cfg.get('seed')==seed,'Run identity differs: '+str(folder))
 need(c['VALID']['N']==229 and c['TRAIN_selected_in_sample']['N']==1284 and cfg['TRAIN_N']==1284 and cfg['VALID_N']==229,'Full split counts differ')
 need(cfg['epochs']==32 and cfg['patience']==6 and 1<=c['selected_epoch']<=c['epochs_trained']<=32,'Training budget/selection differs')
 need(c['parameters']==cfg['parameters'] and c['initial_state_SHA256']==cfg['initial_state_SHA256'],'Parameter/init receipt differs')
 need(sha(under(cfg['plan'],ROOT))==cfg['plan_SHA256']==c['plan_SHA256'],'Run plan SHA differs')
 need(cfg['code_SHA256']==c['code_SHA256'],'Config/complete code SHA differs')
 if preset in ('lower_head','last12_blocks'):
  matched=read(ORIGINAL_RUNS[preset]/'config.json')
  need(cfg['parameters']==matched['parameters'],'Registered/trainable parameter counts differ from fixed seed2026 scope')
  for key in FIXED_KEYS:need(cfg[key]==matched[key],'Recipe differs from fixed seed2026 scope: '+key)
 need(c.get('selected_reload_prediction_max_gap',math.inf)<=1e-6 and c.get('selected_weight_state')==('EMA' if preset=='ema' else 'raw'),'Selected checkpoint replay/weight-state differs')
 for rel,digest in c['artifacts_SHA256'].items():
  need(sha(under(folder/rel.replace('\\','/'),folder))==digest,'Run artifact SHA differs: '+str(folder/rel))
 need(sha(folder/'best.pt')==c['checkpoint_SHA256'],'Selected checkpoint file SHA differs')
 package=ROOT/('stage1' if preset in ('slow_head','lower_head','ema') else 'stage2' if preset in ('ordinal7','hybrid_mse') else 'stage3' if preset=='text_view_aux' else 'stage4')/'package'
 for rel,digest in c['code_SHA256'].items():need(sha(under(package/rel,package))==digest,'Run code SHA differs: '+rel)
 with (folder/'valid_predictions.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 need(len(rows)==229 and len({r['id'] for r in rows})==229,'Prediction IDs/count differ');score=independently_score(rows);need(score['Non0_N']==216,'Non0 count differs')
 for key in METRICS:need(score[key] is not None and abs(score[key]-c['VALID'][key])<=1e-10,'Independent VALID metric differs: '+key)
 need(sha(folder/'sample_order.csv')==sha(ORIGINAL_RUNS['lower_head']/'sample_order.csv'),'Canonical sample order differs')
 return dict(preset=preset,seed=seed,folder=str(folder),complete_SHA256=sha(marker),checkpoint_SHA256=c['checkpoint_SHA256'],config_SHA256=sha(folder/'config.json'),sample_order_SHA256=sha(folder/'sample_order.csv'),initial_state_SHA256=c['initial_state_SHA256'],parameters=c['parameters'],VALID=score,selected_epoch=c['selected_epoch'],epochs_trained=c['epochs_trained'],source='existing_reference_only' if original else 'fresh_followup_fit',artifacts_verified=len(c['artifacts_SHA256']),train_order=read(folder/'train_order_SHA_by_epoch.json'))


def pair_check(control,candidate):
 need(control['seed']==candidate['seed'] and control['initial_state_SHA256']==candidate['initial_state_SHA256'],'Paired fresh initialization differs')
 need(control['sample_order_SHA256']==candidate['sample_order_SHA256'],'Paired sample order differs')
 need(control['parameters']['registered']==candidate['parameters']['registered'],'Registered model size differs')
 need(candidate['parameters']['trainable']>control['parameters']['trainable'],'Expected genuine trainable count increase absent')
 for epoch in set(control['train_order'])&set(candidate['train_order']):need(control['train_order'][epoch]==candidate['train_order'][epoch],'Paired epoch sample order differs: '+epoch)
 with (Path(control['folder'])/'valid_predictions.csv').open(encoding='utf-8-sig',newline='') as f:aa=list(csv.DictReader(f))
 with (Path(candidate['folder'])/'valid_predictions.csv').open(encoding='utf-8-sig',newline='') as f:bb=list(csv.DictReader(f))
 need([(r['id'],float(r['y'])) for r in aa]==[(r['id'],float(r['y'])) for r in bb],'Paired prediction IDs or targets differ')
 a=read(Path(control['folder'])/'config.json');b=read(Path(candidate['folder'])/'config.json')
 for key in FIXED_KEYS:need(a[key]==b[key],'Matched recipe differs: '+key)
 for key in ('cache_manifest_SHA256','BERT_files_SHA256','input_mask_T_A_V_GA_GV','actual_head'):need(a[key]==b[key],'Matched input/head differs: '+key)
 return dict(seed=control['seed'],same_initialization=True,same_sample_order=True,same_registered_parameters=True,trainable_parameters_control=control['parameters']['trainable'],trainable_parameters_candidate=candidate['parameters']['trainable'],paired_MAE_gain=control['VALID']['MAE']-candidate['VALID']['MAE'],paired_Corr_gain=candidate['VALID']['Corr']-control['VALID']['Corr'],paired_Acc2_gain=candidate['VALID']['Acc2']-control['VALID']['Acc2'],paired_F1_gain=candidate['VALID']['F1']-control['VALID']['F1'],paired_Acc7_gain=candidate['VALID']['Acc7']-control['VALID']['Acc7'])


def recipe():
 raw=read(ROOT/'stage1/package/configs/LOCAL_TRAINING_PLAN.json');control=next(p for p in raw['presets'] if p['name']=='lower_head');candidate=read(ROOT/'stage4/package/configs/LOCAL_LAST12_PLAN.json')['presets'][0]
 for key in FIXED_KEYS:need(control[key]==candidate[key],'Original matched recipe differs: '+key)
 need(control['lr']==.000125 and control['bert_lr']==.00002 and not control['use_ema'],'Fixed rawbase recipe changed')
 return control,candidate


def immutable_plan(path,value):
 if path.exists():need(read(path)==value,'Existing generated plan differs: '+str(path))
 else:write(path,value)
 return path


def control_plan(seed):
 control,_=recipe();return immutable_plan(BASE/'plans'/('lower_head_seed%d.json'%seed),dict(schema='MOSI_MATCHED_SCOPE_REPLICATION_RAW_L1_V1',dataset='MOSI',TEST_used=False,seeds=[seed],presets=[control],followup_rationale='exploratory_secondary_two_regression_followup',authorization_SHA256=sha(AUTH)))


def candidate_plan(seed,control):
 _,candidate=recipe();p=read(ROOT/'stage4/package/configs/LOCAL_LAST12_PLAN.json');p.update(seeds=[seed],presets=[candidate],expected_initial_state_SHA256={str(seed):control['initial_state_SHA256']},replication_followup=dict(rationale='exploratory_secondary_two_regression_followup',original_primary_gate_passed=False,authorization_path=str(AUTH),authorization_SHA256=sha(AUTH),matched_control_complete_SHA256=control['complete_SHA256'],matched_control_folder=control['folder']))
 return immutable_plan(BASE/'plans'/('last12_blocks_seed%d.json'%seed),p)


def command(preset,seed,plan,folder):
 stage='stage1' if preset=='lower_head' else 'stage4'
 return [str(PYTHON),'-u','-B',str(ROOT/stage/'package/code/train_targeted.py'),'--plan',str(plan),'--preset',preset,'--resources',str(ROOT/'stage1/LOCAL_RESOURCES.json'),'--dataset','MOSI','--arm','all_sources','--seed',str(seed),'--job-id','exploratory_scope_replication_%s_seed%d'%(preset,seed),'--output',str(folder),'--device','cuda:0']


def pre_job_checks(auth_sha):
 need(sha(AUTH)==auth_sha,'Authorization changed during execution');authorization();source=verify_locked_sources()
 # Every preceding screen case is verified in full before each new job.
 references=[audit_run(folder,name,2026,True) for name,folder in ORIGINAL_RUNS.items()]
 pair_check(next(r for r in references if r['preset']=='lower_head'),next(r for r in references if r['preset']=='last12_blocks'))
 for seed in (2027,2028):
  for preset in ('lower_head','last12_blocks'):
   prior=BASE/'runs'/('%s_seed%d'%(preset,seed))
   if prior.exists():audit_run(prior,preset,seed)
 return source


def run_job(preset,seed,plan,auth_sha):
 source=pre_job_checks(auth_sha);folder=BASE/'runs'/('%s_seed%d'%(preset,seed));log=BASE/'logs'/('%s_seed%d.log'%(preset,seed))
 if (folder/'COMPLETE.json').is_file():
  result=audit_run(folder,preset,seed);event('verified_existing_followup_complete',preset=preset,seed=seed,complete_SHA256=result['complete_SHA256']);return result
 need(not folder.exists() and not log.exists(),'Existing incomplete output/log preserved; no automatic retry: '+str(folder))
 argv=command(preset,seed,plan,folder);log.parent.mkdir(parents=True,exist_ok=True);event('running',preset=preset,seed=seed,command=argv,log=str(log),source_checks=source)
 env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 with log.open('x',encoding='utf-8') as stream:process=subprocess.run(argv,stdout=stream,stderr=subprocess.STDOUT,env=env,cwd=str(BASE))
 need(process.returncode==0,'Fit failed, artifacts retained: '+str(log));need(sha(AUTH)==auth_sha,'Authorization changed during fit');verify_locked_sources();result=audit_run(folder,preset,seed)
 cfg=read(folder/'config.json');need(cfg['plan_SHA256']==sha(plan) and cfg['plan']==str(plan),'Executed plan binding differs')
 result['log_SHA256']=sha(log);write(BASE/'audits'/('%s_seed%d.json'%(preset,seed)),result);event('arm_completed',preset=preset,seed=seed,complete_SHA256=result['complete_SHA256'],VALID=result['VALID']);return result


def summary_if_complete():
 records=[];pending=[]
 for seed in (2026,2027,2028):
  for preset in ('lower_head','last12_blocks'):
   folder=ORIGINAL_RUNS[preset] if seed==2026 else BASE/'runs'/('%s_seed%d'%(preset,seed))
   if not(folder/'COMPLETE.json').is_file():pending.append(dict(seed=seed,preset=preset,path=str(folder)));continue
   records.append(audit_run(folder,preset,seed,seed==2026))
 pairs=[]
 for seed in (2026,2027,2028):
  subset={r['preset']:r for r in records if r['seed']==seed}
  if len(subset)==2:pairs.append(pair_check(subset['lower_head'],subset['last12_blocks']))
 complete=not pending and len(records)==6 and len(pairs)==3
 groups=[]
 for preset in ('lower_head','last12_blocks'):
  group=[r for r in records if r['preset']==preset];item=dict(preset=preset,seed_count=len(group),expected_seed_count=3)
  if complete:
   for metric in METRICS:item[metric+'_mean']=statistics.mean(r['VALID'][metric] for r in group);item[metric+'_sample_SD']=statistics.stdev(r['VALID'][metric] for r in group)
  groups.append(item)
 report=dict(status='complete_three_seed_descriptive_followup' if complete else 'partial_no_final_claim',rationale='exploratory_secondary_two_regression_followup',original_primary_gate_passed=False,fresh_holdout=False,TEST_used=False,records=records,paired_seed_differences=pairs,groups=groups,pending=pending,primary_gate_changed=False,performance_promotion_claimed=False)
 write(BASE/'FOLLOWUP_SUMMARY.json',report);return report


def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--status',action='store_true');a=p.parse_args(argv)
 if a.status:
  report=summary_if_complete();print(json.dumps(dict(status=report['status'],pending=report['pending']),ensure_ascii=True));return 0
 if not a.run or not AUTH.is_file():print(json.dumps(plan_report('authorization_missing' if a.run else 'explicit_run_flag_required'),ensure_ascii=True,indent=2));return 0
 authorization();auth_sha=sha(AUTH);recipe();lock=BASE/'RUNNING.lock'
 fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,('pid='+str(os.getpid())+' authorization_SHA256='+auth_sha).encode());os.close(fd)
 try:
  event('authorized_followup_started',authorization_SHA256=auth_sha,new_seeds=[2027,2028])
  for seed in (2027,2028):
   control=run_job('lower_head',seed,control_plan(seed),auth_sha)
   candidate=run_job('last12_blocks',seed,candidate_plan(seed,control),auth_sha);pair=pair_check(control,candidate);write(BASE/'audits'/('paired_seed%d.json'%seed),pair)
  report=summary_if_complete();need(report['status']=='complete_three_seed_descriptive_followup','Follow-up is partial; no completion claim');event('all_four_new_fits_verified',summary=str(BASE/'FOLLOWUP_SUMMARY.json'))
 except BaseException as error:
  event('stopped_failure_preserved',error=repr(error));raise
 finally:lock.unlink()
 return 0

if __name__=='__main__':raise SystemExit(main())
