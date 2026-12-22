"""Recompute and collect the locked TRAIN/VALID experiment matrix.

Partial/no-data runs are archived honestly. TEST is always locked and pending.
QA/synthetic/smoke runs never enter research summary tables.
"""
import argparse,collections,csv,hashlib,json,math,os,shutil,sys,tarfile,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SEEDS=(2026,2027,2028)
CORE=('full','frozen_text','no_description','no_av_context','plain_concat')
INPUTS=('no_T','no_A_GA','no_V_GV','no_GA','no_GV')
SENS=('lr_low','lr_high','head64','head256')
COUNTS={'CH_SIMS':456,'CH_SIMSV2':647,'MOSI':229}
SMALL=('protocol.json','complete.json','history.json','first_gradient.json','selected_diagnostic_replay.json','numerical_failure.json','valid_predictions.csv')

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def csv_write(path,rows):
 if not rows:
  p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text('dataset,setting,arm,seed,status\n',encoding='utf8');return False
 keys=list(dict.fromkeys(k for row in rows for k in row));p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
 return True
def identity(task):return(str(task['dataset']),str(task.get('setting','default')),str(task['arm']),int(task['seed']))
def signature(task):
 return json.dumps({k:v for k,v in task.items()if k not in('index',)},sort_keys=True,separators=(',',':'))
def keyname(key):return '__'.join(map(str,key))
def isqa(protocol,complete):
 phase=str(protocol.get('phase','')).lower()
 return(bool(protocol.get('smoke'))or bool(protocol.get('model_config',{}).get('bert_injected'))or complete.get('status')=='smoke_passed'or any(s in phase for s in ['tiny','synthetic','mechanism_qa','pipeline_qa']))
def correlation(y,p):return float(np.corrcoef(y,p)[0,1])if len(y)>1 and np.std(y)>0 and np.std(p)>0 else None
def mean_sd(values):
 v=[float(x)for x in values if x is not None]
 return(float(np.mean(v))if v else None,float(np.std(v,ddof=1))if len(v)>1 else None,len(v))
def metric(ds,y,p):
 m={'N':len(y),'MAE':float(abs(y-p).mean()),'Corr':correlation(y,p)}
 if ds=='MOSI':m['Acc3']=float((np.round(np.clip(y,-1,1))==np.round(np.clip(p,-1,1))).mean());m['Acc7']=float((np.round(np.clip(y,-3,3))==np.round(np.clip(p,-3,3))).mean())
 else:m['Acc3']=float((np.searchsorted([-.1,.1],y,side='left')==np.searchsorted([-.1,.1],p,side='left')).mean())
 return m

def verify_record(item,source_file):
 task=item['task'];key=identity(task);folder=Path(item['source_folder']);cp=folder/'complete.json';pp=Path(item.get('source_protocol',folder/'protocol.json'));csvp=folder/'valid_predictions.csv'
 for p in(cp,pp,csvp):
  if not p.is_file():raise FileNotFoundError('Required small source artifact missing: '+str(p))
 complete=read(cp);protocol=read(pp);qa=isqa(protocol,complete)
 if complete.get('TEST_used')or protocol.get('TEST_used'):raise ValueError('TEST use violates collector protocol')
 if complete.get('status')not in('completed','smoke_passed'):raise ValueError('Run not completed')
 if int(complete['seed'])!=key[3]or int(protocol.get('seed',key[3]))!=key[3]:raise ValueError('Seed differs')
 old_reuse=item.get('status')=='reused_same_protocol'
 expected_old={'full':'tuned_global','frozen_text':'frozen_global'}.get(key[2])
 if protocol.get('arm')!=key[2]and not(old_reuse and key[0]=='CH_SIMSV2'and protocol.get('arm')==expected_old):raise ValueError('Protocol arm differs')
 # The only historical dataset alias allowed is the two already-pinned
 # SIMSv2 seed2026 reuse records. No new run or arbitrary alias is normalized.
 dataset_value=protocol.get('dataset',key[0])
 if old_reuse and dataset_value=='CH_SIMSV2_original_supervised':
  pins={'full':'f18221949f6fd53b3fd49b3236a9f9c7b534a3be8635af7f1978129bc85d5992',
        'frozen_text':'27c12182fd4ea93dc3af273e926dbb2f5f144dc81eefbab7dae67d401d172104'}
  allowed=(key[0]=='CH_SIMSV2' and key[1]=='default' and key[2] in pins and key[3]==2026
           and protocol.get('arm')==expected_old
           and complete.get('checkpoint_SHA256')==pins.get(key[2])
           and item.get('complete',{}).get('checkpoint_SHA256')==pins.get(key[2])
           and protocol.get('train_N')==2722 and protocol.get('valid_N')==647
           and complete.get('VALID',{}).get('N')==647
           and protocol.get('initial_state_SHA256')=='07a7078dd46525fcf3286ae605f4804a854e63ccf28fd4f527d1be5e26395968'
           and complete.get('initial_state_SHA256')==protocol.get('initial_state_SHA256')
           and protocol.get('numeric_precision')=='FP32' and protocol.get('amp') is False
           and protocol.get('TEST_used') is False and complete.get('TEST_used') is False
           and not protocol.get('model_config',{}).get('bert_injected')
           and not qa and 'setting' not in protocol
           and protocol.get('epochs')==32 and protocol.get('patience')==6
           and protocol.get('batch_size')==4 and protocol.get('eval_batch_size')==4
           and protocol.get('accumulation')==8 and protocol.get('lr')==.0005
           and protocol.get('bert_lr')==.00002 and protocol.get('weight_decay')==.0001)
  if not allowed:raise ValueError('Historical SIMSv2 alias failed its exact pinned reuse contract')
  dataset_value='CH_SIMSV2'
 if dataset_value!=key[0]or protocol.get('setting',key[1])!=key[1]:raise ValueError('Dataset/setting differs')
 if not qa and(protocol.get('amp')or protocol.get('numeric_precision')!='FP32'):raise ValueError('Formal run is not registered FP32')
 for name in('lr','head_width'):
  if name in protocol and name in task and protocol[name]!=task[name]:raise ValueError('Task/protocol setting differs: '+name)
 declared=complete.get('checkpoint_SHA256');matrix_declared=item.get('complete',{}).get('checkpoint_SHA256')
 if not isinstance(declared,str)or len(declared)!=64 or matrix_declared!=declared:raise ValueError('Matrix/complete checkpoint identity missing or differs')
 checkpoint=folder/'best.pt';actual_sha=sha(checkpoint)if checkpoint.is_file()else None
 if actual_sha is not None and actual_sha!=declared:raise ValueError('Actual checkpoint SHA differs')
 with csvp.open('r',encoding='utf-8-sig',newline='')as f:rows=list(csv.DictReader(f))
 if not rows:raise ValueError('Empty VALID predictions')
 ids=[str(r['id'])for r in rows]
 if len(ids)!=len(set(ids)):raise ValueError('Duplicate prediction IDs')
 y=np.asarray([float(r['y'])for r in rows],np.float64);pred=np.asarray([float(r['prediction'])for r in rows],np.float64)
 if not np.isfinite(y).all()or not np.isfinite(pred).all():raise ValueError('Nonfinite CSV y/p')
 met=metric(key[0],y,pred);expected=int(complete['VALID']['N'])
 if len(ids)!=expected or not qa and expected!=COUNTS[key[0]]:raise ValueError('Incomplete/wrong VALID population')
 for name in('MAE','Corr'):
  a=met[name];b=complete['VALID'].get(name)
  if(a is None)!=(b is None)or a is not None and abs(a-float(b))>1e-10:raise ValueError('CSV independently recomputed '+name+' differs')
  mb=item.get('complete',{}).get('VALID',{}).get(name)
  if(a is None)!=(mb is None)or a is not None and abs(a-float(mb))>1e-10:raise ValueError('Matrix copied metric differs: '+name)
 if'absolute_error'in rows[0]and np.max(abs(np.asarray([float(r['absolute_error'])for r in rows])-abs(y-pred)))>1e-10:raise ValueError('CSV per-example error differs')
 order=np.argsort(np.asarray(ids));dh=hashlib.sha256()
 for i in order:dh.update(ids[i].encode('utf8')+b'\0');dh.update(np.asarray([y[i],pred[i]],np.float64).tobytes())
 row=dict(dataset=key[0],setting=key[1],arm=key[2],seed=key[3],scope='QA_ONLY_NOT_RESEARCH'if qa else'FORMAL_TRAIN_VALID_DEVELOPMENT',**met,prediction_std=float(np.std(pred)),constant_prediction=bool(np.std(pred)<=1e-12),selected_epoch=complete.get('selected_epoch'),registered_parameters=complete.get('parameters',{}).get('registered'),trainable_parameters=complete.get('parameters',{}).get('trainable'),checkpoint_SHA256=declared,checkpoint_format=complete.get('checkpoint_format','legacy_full_state_checkpoint'),full_state_SHA256=complete.get('full_state_SHA256'),pretrained_source_required=complete.get('checkpoint_storage',{}).get('pretrained_source_required'),checkpoint_file_rehashed=actual_sha is not None,source_folder=str(folder),source_matrix=str(source_file),prediction_csv_SHA256=sha(csvp),prediction_semantic_SHA256=dh.hexdigest(),protocol_SHA256=sha(pp),complete_SHA256=sha(cp),provenance=item.get('status'),initial_state_SHA256=complete.get('initial_state_SHA256'),TEST_used=False)
 row['protocol_dataset_original']=protocol.get('dataset')
 row['historical_dataset_alias_applied']=protocol.get('dataset')!=key[0]
 return{'key':key,'task_signature':signature(task),'row':row,'ids':ids,'y':y,'p':pred,'qa':qa,'folder':folder,'protocol_path':pp,'source_matrices':[str(source_file)]}

def load_matrix(outputs):
 records={};conflicts=set();issues=[];stages=[];declared={}
 for stage in('core','inputs','sensitivity','all'):
  file=outputs/'matrix'/(stage+'_RESULTS.json')
  if not file.is_file():continue
  try:
   payload=read(file)
   if payload.get('TEST_used'):raise ValueError('Matrix violates locked TEST protocol')
   stages.append({'stage':stage,'path':str(file),'SHA256':sha(file),'status':payload.get('status'),'expected_tasks':payload.get('expected_tasks'),'result_count':payload.get('result_count'),'blocked_datasets':payload.get('blocked_datasets',[]),'failures':payload.get('failures',[])})
   for item in payload.get('results',[]):
    k=None
    try:
     k=identity(item['task']);claim=(signature(item['task']),item.get('complete',{}).get('checkpoint_SHA256'))
     if k in declared and declared[k]!=claim:
      conflicts.add(k);issues.append({'kind':'task_identity_conflict','task':list(k),'matrix':str(file),'reason':'conflicting declared settings/weights, including records that may fail file verification; no version is chosen'})
     else:declared[k]=claim
     r=verify_record(item,file)
     if k in records:
      old=records[k]
      if old['task_signature']!=r['task_signature']or old['row']['checkpoint_SHA256']!=r['row']['checkpoint_SHA256']or old['row']['prediction_semantic_SHA256']!=r['row']['prediction_semantic_SHA256']or old['qa']!=r['qa']:
       conflicts.add(k);issues.append({'kind':'task_identity_conflict','task':list(k),'sources':[old['row']['source_folder'],r['row']['source_folder']],'reason':'different task settings, weights or per-ID predictions; neither selected for aggregation'})
      else:old['source_matrices'].append(str(file))
     else:records[k]=r
    except Exception as e:issues.append({'kind':'run_verification_failed','task':list(k)if k else None,'matrix':str(file),'error':type(e).__name__+': '+str(e)})
  except Exception as e:issues.append({'kind':'matrix_unreadable','path':str(file),'error':repr(e)})
 for k in conflicts:records.pop(k,None)
 # Bind every run to one ID/target version per dataset and evidence scope.
 groups=collections.defaultdict(list)
 for r in records.values():groups[(r['key'][0],r['qa'])].append(r)
 reject=[]
 for group,rr in groups.items():
  rr.sort(key=lambda r:(r['key'][1]!='default',r['key'][2]!='full',r['key'][3]));ref=rr[0];target=dict(zip(ref['ids'],ref['y']))
  for r in rr[1:]:
   if set(r['ids'])!=set(ref['ids'])or any(float(v)!=float(target.get(i,float('nan')))for i,v in zip(r['ids'],r['y'])):
    reject.append(r['key']);issues.append({'kind':'dataset_ID_target_version_mismatch','task':list(r['key']),'reference':list(ref['key'])})
 for k in reject:records.pop(k,None)
 return list(records.values()),issues,stages

def aggregate(records,family):
 chosen=[]
 for r in records:
  ds,setting,arm,seed=r['key']
  default_family=setting=='default'or r['qa']and setting not in SENS
  if family=='MODULE'and default_family and arm in CORE or family=='INPUT'and default_family and arm in INPUTS+('full',)or family=='SENSITIVITY'and arm=='full'and setting in SENS+('default',):chosen.append(r)
 groups=collections.defaultdict(list)
 for r in chosen:groups[r['key'][:3]].append(r)
 rows=[]
 for key,rs in sorted(groups.items()):
  seeds=sorted(r['key'][3]for r in rs);complete=len(seeds)>=3 and set(SEEDS).issubset(seeds);row={'dataset':key[0],'setting':key[1],'arm':key[2],'family':family,'scope':rs[0]['row']['scope'],'n_seeds':len(seeds),'seeds':';'.join(map(str,seeds)),'three_predeclared_seeds_complete':complete,'status':'complete_three_seeds'if complete else'INCOMPLETE_SEEDS','N_per_seed':rs[0]['row']['N'],'all_checkpoint_files_rehashed':all(r['row']['checkpoint_file_rehashed']for r in rs)}
  for name in('MAE','Corr','Acc3','Acc7'):
   mean,sd,n=mean_sd([r['row'].get(name)for r in rs]);row[name+'_mean']=mean;row[name+'_sample_SD']=sd;row[name+'_n_defined']=n;row[name+'_mean_plus_minus_SD']=None if mean is None else'{:.9f} ± {}'.format(mean,'NA(n<2)'if sd is None else'{:.9f}'.format(sd))
  rows.append(row)
 return rows

def paired(records):
 lookup={r['key']:r for r in records};seeds=[];per=[];missing=[]
 for r in records:
  ds,setting,arm,seed=r['key']
  baseline_setting=setting if r['qa']and setting not in SENS else'default'
  if setting==baseline_setting and arm=='full':continue
  ref=lookup.get((ds,baseline_setting,'full',seed))
  if ref is None:missing.append({'task':list(r['key']),'reason':'matching full/default seed absent'});continue
  baseline={i:(float(y),float(p))for i,y,p in zip(ref['ids'],ref['y'],ref['p'])};delta=[]
  for sid,y,p in zip(r['ids'],r['y'],r['p']):
   yy,p0=baseline[sid]
   if yy!=float(y):raise ValueError('Paired target differs')
   d=abs(float(p)-yy)-abs(p0-yy);delta.append(d);per.append({'dataset':ds,'setting':setting,'arm':arm,'seed':seed,'scope':r['row']['scope'],'id':sid,'y':yy,'full_prediction':p0,'comparison_prediction':float(p),'full_absolute_error':abs(p0-yy),'comparison_absolute_error':abs(float(p)-yy),'paired_error_delta_comparison_minus_full':d})
  d=np.asarray(delta);seeds.append({'dataset':ds,'setting':setting,'arm':arm,'seed':seed,'scope':r['row']['scope'],'N':len(d),'MAE_delta_comparison_minus_full':float(d.mean()),'Corr_delta_comparison_minus_full':None if r['row']['Corr']is None or ref['row']['Corr']is None else r['row']['Corr']-ref['row']['Corr'],'comparison_better_examples':int((d< -1e-10).sum()),'comparison_worse_examples':int((d>1e-10).sum()),'numerical_ties_examples':int((abs(d)<=1e-10).sum()),'error_reduction_total':float(-d[d<0].sum()),'error_increase_total':float(d[d>0].sum())})
 groups=collections.defaultdict(list)
 for row in seeds:groups[(row['dataset'],row['setting'],row['arm'])].append(row)
 contrasts=[]
 for key,rr in sorted(groups.items()):
  val=[r['MAE_delta_comparison_minus_full']for r in rr];m,s,n=mean_sd(val);ss=sorted(r['seed']for r in rr);contrasts.append({'dataset':key[0],'setting':key[1],'arm':key[2],'scope':rr[0]['scope'],'n_paired_seeds':n,'seeds':';'.join(map(str,ss)),'three_seeds_complete':set(SEEDS).issubset(ss),'MAE_delta_mean':m,'MAE_delta_sample_SD':s,'comparison_better_seed_N':sum(x< -1e-10 for x in val),'comparison_worse_seed_N':sum(x>1e-10 for x in val),'tied_seed_N':sum(abs(x)<=1e-10 for x in val),'replicate_unit':'seed; per-example rows repeat the same comments across seeds, not independent extra videos'})
 return seeds,per,contrasts,missing

def summaries(outputs,dest):
 records=[]
 families=(('receiver_audit',('receiver_audit',)),('hierarchy',('hierarchy','hierarchical_explanations')),('explanations',('explanations',)))
 for family,aliases in families:
  folders=[outputs/name for name in aliases if(outputs/name).is_dir()]
  if not folders:records.append({'family':family,'status':'not_run_or_missing','searched_directories':list(aliases),'files':[]});continue
  files=[]
  for folder in folders:
   for p in folder.rglob('*.json'):
    name=p.name.lower()
    if not any(x in name for x in('summary','complete','failure','status','qa')):continue
    try:
     j=read(p);scope=str(j.get('scope',''));qa=bool(j.get('tiny_BERT_injected')or j.get('mechanism_qa')or j.get('formal_pretrained_run')is False)or any(x in scope.lower()for x in('tiny','synthetic','mechanism qa','qa only'))
     rel=p.relative_to(outputs);target=dest/'diagnostic_summaries'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
     files.append({'file':str(rel),'SHA256':sha(p),'status':j.get('status'),'scope':scope,'classification':'QA_ONLY_NOT_RESEARCH'if qa else'FORMAL_OR_DECLARED_SCOPE_RETAINED','TEST_used':j.get('TEST_used',False)})
    except Exception as e:files.append({'file':str(p),'status':'unreadable','error':repr(e)})
  records.append({'family':family,'status':'present'if files else'no_summary_marker','source_directories':[str(f.relative_to(outputs))for f in folders],'files':files})
 return records

def small_run_copies(records,dest):
 for r in records:
  target=dest/'source_run_small_artifacts'/r['row']['scope']/r['key'][0]/r['key'][1]/r['key'][2]/('seed_'+str(r['key'][3]));target.mkdir(parents=True,exist_ok=True)
  for name in SMALL:
   source=r['protocol_path']if name=='protocol.json'else r['folder']/name
   if source.is_file():shutil.copyfile(source,target/name)
  dump(target/'COLLECTOR_IDENTITY.json',{'task':list(r['key']),'source_folder':str(r['folder']),'checkpoint_SHA256':r['row']['checkpoint_SHA256'],'weights_copied':False,'source_matrices':r['source_matrices'],'scope':r['row']['scope']})

def archive(outputs,dest,target):
 excluded=[];members={}
 def add(p,arc):
  if p.resolve()==target.resolve()or p.name=='COLLECTION_RECEIPT.json':return
  parts={x.lower()for x in Path(arc).parts};suffix=p.suffix.lower()
  if parts&{'.cache','__pycache__','.git','cache','cache_release','data_valid','data','checkpoints'}or suffix in('.pt','.pth','.pkl','.bin','.safetensors','.npy','.npz')or p.name.endswith('.tmp'):
   excluded.append(str(p));return
  if p.name!='.env.example'and suffix not in('.py','.sh','.json','.jsonl','.csv','.log','.md','.txt','.yaml','.yml','.toml','.ini','.svg','.pdf','.png'):return
  members[str(arc).replace('\\','/')]=p
 for family in('code','scripts','configs','contracts','vendor'):
  for p in(ROOT/family).rglob('*'):
   if p.is_file():add(p,p.relative_to(ROOT))
 for name in('requirements.txt','.env.example'):
  p=ROOT/name
  if p.is_file():add(p,p.name)
 for p in ROOT.glob('*.md'):
  if p.is_file():add(p,p.name)
 for p in(ROOT/'QA').glob('*'):
  if p.is_file()and p.suffix.lower()in('.json','.md'):add(p,Path('QA')/p.name)
 for p in outputs.rglob('*'):
  if p.is_file():add(p,Path('outputs')/p.relative_to(outputs))
 try:dest.relative_to(outputs);outside=False
 except ValueError:outside=True
 if outside:
  for p in dest.rglob('*'):
   if p.is_file():add(p,Path('outputs/collected')/p.relative_to(dest))
 target.parent.mkdir(parents=True,exist_ok=True)
 with tarfile.open(target,'w:gz')as t:
  for name,p in sorted(members.items()):t.add(p,arcname=name,recursive=False)
 return{'path':str(target),'bytes':target.stat().st_size,'SHA256':sha(target),'files':len(members),'weights_original_data_BERT_cache_excluded':True,'excluded_file_count':len(excluded)}

def collect(outputs,dest):
 outputs=Path(outputs).resolve();dest=Path(dest).resolve();dest.mkdir(parents=True,exist_ok=True);records,issues,stages=load_matrix(outputs);formal=[r for r in records if not r['qa']];qa=[r for r in records if r['qa']]
 dump(dest/'COLLECTED_RUN_INDEX.json',{'current_verified_records':[{'task':list(r['key']),'source_folder':str(r['folder']),'checkpoint_SHA256':r['row']['checkpoint_SHA256'],'scope':r['row']['scope']}for r in records],'current_records_only_are_aggregated':True})
 csv_write(dest/'VERIFIED_PER_RUN.csv',[r['row']for r in formal]);csv_write(dest/'QA_ONLY_PER_RUN.csv',[r['row']for r in qa]);small_run_copies(records,dest)
 for scope,rr in[('',formal),('QA_ONLY_',qa)]:
  for family in('MODULE','INPUT','SENSITIVITY'):csv_write(dest/(scope+family+'_MEAN_SD.csv'),aggregate(rr,family))
  ss,pp,cc,missing=paired(rr);csv_write(dest/(scope+'PAIRED_SEEDS.csv'),ss);csv_write(dest/(scope+'PAIRED_PER_EXAMPLE.csv'),pp);csv_write(dest/(scope+'PAIRED_SEED_SUMMARY.csv'),cc)
  dump(dest/(scope+'PAIRING_STATUS.json'),{'unpaired_comparisons':missing,'seed_repeats_are_not_independent_comments':True})
 diagnostic=summaries(outputs,dest);dump(dest/'DIAGNOSTIC_SUMMARY_INDEX.json',diagnostic);dump(dest/'VERIFICATION_ISSUES.json',issues)
 expected={(ds,'default',arm,s)for ds in COUNTS for arm in CORE+INPUTS for s in SEEDS}|{(ds,setting,'full',s)for ds in COUNTS for setting in SENS for s in SEEDS};found={r['key']for r in formal};pending=sorted(expected-found);unhashed=[list(r['key'])for r in formal if not r['row']['checkpoint_file_rehashed']]
 status='TRAIN_VALID_matrix_complete_final_TEST_pending'if not pending and not issues and not unhashed else'partial_or_pending'
 report={'status':status,'formal_verified_tasks':len(formal),'QA_tasks_excluded_from_research':len(qa),'unique_task_identity':'dataset,setting,arm,seed; task index/stage not identity','expected_formal_tasks':len(expected),'pending_task_count':len(pending),'pending_tasks':[list(k)for k in pending],'unavailable_checkpoint_file_identity_verification':unhashed,'issues':issues,'stages':stages,'diagnostic_summaries':diagnostic,'TEST_locked':True,'final_TEST_pending':True,'paper_complete_claimed':False,'TRAIN_VALID_development_only':True,'scope':'No TEST scoring; mean/SD across distinct seeds; QA separated; missing seeds and diagnostics are not fabricated','sample_SD_ddof':1,'undefined_SD_for_single_seed':None,'collected_directory':str(dest),'source_run_weights_copied':False,'checkpoint_storage_note':'File SHA is independently verified when present. Historical full-state and new lossless frozen-BERT-delta formats are reported separately; collector does not load tensors or claim to reconstruct full_state_SHA256. The normal restore/smoke must verify external frozen BERT identity.'}
 dump(dest/'FINAL_EXPERIMENT_STATUS.json',report)
 dump(outputs/'FINAL_EXPERIMENT_STATUS.json',report)
 target=outputs/'DA_GSCE_CompleteModel_review.tar.gz';result=archive(outputs,dest,target);report['archive']=result
 # Archive marker outside the archive carries its final hash (no self-hash cycle).
 dump(outputs/'COLLECTION_RECEIPT.json',{'status':status,'archive':result,'FINAL_EXPERIMENT_STATUS':str(outputs/'FINAL_EXPERIMENT_STATUS.json'),'collected_status':str(dest/'FINAL_EXPERIMENT_STATUS.json'),'TEST_locked':True,'final_TEST_pending':True})
 print(json.dumps({'status':status,'formal_tasks':len(formal),'QA_tasks':len(qa),'pending':len(pending),'issues':len(issues),'archive':result},ensure_ascii=False),flush=True);return report

def self_test():
 import tempfile
 base=ROOT/'QA/collector_complete'/time.strftime('%Y%m%d_%H%M%S');out=base/'outputs';matrix=out/'matrix';matrix.mkdir(parents=True,exist_ok=False);results=[]
 for seed,offset in[(2026,.1),(2027,.2),(2028,.3)]:
  for arm in('full','no_description'):
   folder=base/'SYNTHETIC_RUNS_NOT_RESEARCH'/arm/('seed_'+str(seed));folder.mkdir(parents=True);y=np.asarray([-.8,-.2,.1,.7]);p=y+offset+(0 if arm=='full'else.01);met=metric('CH_SIMSV2',y,p);cp=folder/'best.pt';cp.write_bytes(('SYNTHETIC_NOT_WEIGHTS_'+arm+str(seed)).encode());complete={'status':'completed','seed':seed,'checkpoint_SHA256':sha(cp),'VALID':met,'parameters':{'registered':1,'trainable':1},'selected_epoch':1,'initial_state_SHA256':'SYNTHETIC_SHARED','TEST_used':False};protocol={'dataset':'CH_SIMSV2','setting':'default','arm':arm,'seed':seed,'phase':'synthetic_collector_QA_not_research','numeric_precision':'FP32','amp':False,'TEST_used':False};dump(folder/'complete.json',complete);dump(folder/'protocol.json',protocol);csv_write(folder/'valid_predictions.csv',[{'id':'SYNTHETIC_'+str(i),'y':float(v),'prediction':float(q),'absolute_error':abs(float(v)-float(q))}for i,(v,q)in enumerate(zip(y,p))]);results.append({'task':{'dataset':'CH_SIMSV2','setting':'default','arm':arm,'seed':seed,'lr':.0005,'head_width':128},'status':'completed','source_folder':str(folder),'complete':complete})
 dump(out/'hierarchical_explanations/SUMMARY.json',{'status':'completed','scope':'synthetic collector hierarchy alias QA only','TEST_used':False})
 payload={'status':'completed','results':results,'expected_tasks':6,'result_count':6,'TEST_used':False};dump(matrix/'core_RESULTS.json',payload);dup=json.loads(json.dumps(payload))
 for i,r in enumerate(dup['results']):r['task']['index']=99-i
 dump(matrix/'all_RESULTS.json',dup);r=collect(out,out/'collected');assert r['formal_verified_tasks']==0 and r['QA_tasks_excluded_from_research']==6
 with(out/'collected/QA_ONLY_MODULE_MEAN_SD.csv').open(encoding='utf8',newline='')as f:table=list(csv.DictReader(f))
 full=next(x for x in table if x['arm']=='full');assert abs(float(full['MAE_mean'])-.2)<1e-12 and abs(float(full['MAE_sample_SD'])-.1)<1e-12
 with(out/'collected/QA_ONLY_PAIRED_SEEDS.csv').open(encoding='utf8',newline='')as f:pair=list(csv.DictReader(f))
 assert len(pair)==3 and all(abs(float(x['MAE_delta_comparison_minus_full'])-.01)<1e-12 for x in pair)
 assert read(out/'FINAL_EXPERIMENT_STATUS.json')==read(out/'collected/FINAL_EXPERIMENT_STATUS.json')and'archive'not in read(out/'FINAL_EXPERIMENT_STATUS.json')
 assert any(x['family']=='hierarchy'and x['status']=='present'and x['files'][0]['classification']=='QA_ONLY_NOT_RESEARCH'for x in r['diagnostic_summaries'])
 with tarfile.open(out/'DA_GSCE_CompleteModel_review.tar.gz','r:gz')as t:
  names=t.getnames();assert not any(n.endswith(('.pt','.pkl','.npy','.bin','.npz'))or'/.cache/'in n for n in names)
  assert'outputs/FINAL_EXPERIMENT_STATUS.json'in names and not any(n.endswith('COLLECTION_RECEIPT.json')for n in names)
  assert'archive'not in json.load(t.extractfile('outputs/FINAL_EXPERIMENT_STATUS.json'))
  for name in('requirements.txt','.env.example'):
   if(ROOT/name).is_file():assert name in names
  assert not any(Path(n).name=='.env'for n in names)
 # Same task+different checkpoint must invalidate, never select favorable metrics.
 collision=json.loads(json.dumps(payload));fake=collision['results'][0];folder=base/'SYNTHETIC_CONFLICT_NOT_RESEARCH';shutil.copytree(Path(fake['source_folder']),folder);(folder/'best.pt').write_bytes(b'SYNTHETIC_DIFFERENT_WEIGHTS');c=read(folder/'complete.json');c['checkpoint_SHA256']=sha(folder/'best.pt');dump(folder/'complete.json',c);fake['source_folder']=str(folder);fake['complete']=c;dump(matrix/'inputs_RESULTS.json',collision);r2=collect(out,base/'collected_conflict');assert any(i['kind']=='task_identity_conflict'for i in r2['issues'])and r2['QA_tasks_excluded_from_research']==5
 # A conflicting copied SHA must invalidate the task even if its source verification fails.
 collision=json.loads(json.dumps(payload));collision['results'][0]['complete']['checkpoint_SHA256']='0'*64;dump(matrix/'inputs_RESULTS.json',collision);r4=collect(out,base/'collected_declared_conflict');assert any(i['kind']=='task_identity_conflict'for i in r4['issues'])and r4['QA_tasks_excluded_from_research']==5
 empty=base/'EMPTY_RESULTS_NOT_RESEARCH';r3=collect(empty,empty/'collected');assert r3['formal_verified_tasks']==0 and r3['pending_task_count']==126 and Path(r3['archive']['path']).is_file()
 report={'status':'passed','scope':'synthetic collector arithmetic/control QA only; no predictive experiment performed','same_task_duplicate_stage_deduplicated':True,'different_weight_identity_rejected':True,'declared_weight_conflict_rejected_even_when_source_fails':True,'mean_sample_SD_arithmetic_passed':True,'paired_errors_arithmetic_passed':True,'QA_excluded_from_formal_results':True,'empty_partial_archive_passed':True,'weights_data_cache_excluded':True,'hierarchical_explanations_alias_collected':True,'root_and_collected_status_written_without_archive_self_hash':True,'requirements_env_template_included_real_env_excluded':True,'TEST_used':False,'evidence':str(base)};dump(base/'QA_RESULT.json',report);print('COLLECTOR_QA_PASSED '+str(base/'QA_RESULT.json'));return report
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--outputs',default=str(ROOT/'outputs'));p.add_argument('--out');p.add_argument('--strict',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 else:
  result=collect(a.outputs,a.out or str(Path(a.outputs)/'collected'))
  if a.strict and result['status']=='partial_or_pending':sys.exit(1)
