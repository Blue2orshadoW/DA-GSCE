"""Independent stdlib scorer of six fixed final TEST CSVs, never a model call.

Root is located from this file. No PKL, NumPy/Torch, prior study, checkpoint
contents, network, or subprocess is read/invoked. Fixed arms/seeds are all
required before any performance table is produced. No seed selection.
"""
from pathlib import Path
import csv,datetime,hashlib,io,json,math,os,statistics,sys
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
SEEDS=(2026,2027,2028)
ARMS=('lower_head','last12_blocks')
METRICS=('MAE','Corr','Acc2','F1','Acc7')
EXPECTED_N=686
EXPECTED_NON0=656
RAW_COLUMNS=('id','source_id','index','prediction','description_fallback')
SCORED_COLUMNS=RAW_COLUMNS+('y','absolute_error')


def need(value,message):
    if not value:raise ValueError(message)


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb')as stream:
        for block in iter(lambda:stream.read(4<<20),b''):digest.update(block)
    return digest.hexdigest()


def good_sha(value):return isinstance(value,str)and len(value)==64 and all(c in '0123456789abcdefABCDEF'for c in value)


def csv_rows(path,columns):
    with path.open(encoding='utf-8-sig',newline='')as stream:
        reader=csv.DictReader(stream)
        need(reader.fieldnames is not None and len(reader.fieldnames)==len(set(reader.fieldnames))and set(reader.fieldnames)==set(columns),'CSV interface differs: '+str(path))
        result=list(reader)
    need(all(None not in row and all(row.get(key)is not None for key in columns)for row in result),'Malformed CSV row: '+str(path))
    return result


def output(name,text):
    need(name.startswith('INDEPENDENT_FINAL_TEST_')and Path(name).name==name,'Unexpected output name')
    target=BASE/name;temporary=target.with_name(target.name+'.tmp');temporary.write_text(text,encoding='utf-8');os.replace(str(temporary),str(target))


def dump(name,value):output(name,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def write_csv(name,columns,data):
    buffer=io.StringIO(newline='');writer=csv.DictWriter(buffer,fieldnames=columns);writer.writeheader();writer.writerows({k:row.get(k,'')for k in columns}for row in data);output(name,'\ufeff'+buffer.getvalue())


def score(truth,prediction):
    need(len(truth)==len(prediction)and bool(truth),'Empty/mismatched scoring arrays')
    need(all(math.isfinite(x)for x in truth+prediction),'Nonfinite score input')
    n=len(truth);mae=math.fsum(abs(p-y)for y,p in zip(truth,prediction))/n
    ym=math.fsum(truth)/n;pm=math.fsum(prediction)/n;a=[y-ym for y in truth];b=[p-pm for p in prediction];aa=math.fsum(x*x for x in a);bb=math.fsum(x*x for x in b)
    correlation=math.fsum(x*z for x,z in zip(a,b))/math.sqrt(aa*bb)if aa>0 and bb>0 else None
    nonzero=[(y>0.,p>0.)for y,p in zip(truth,prediction)if y!=0.];non0_n=len(nonzero)
    accuracy=math.fsum(t==p for t,p in nonzero)/non0_n if non0_n else None
    weighted=0.
    for label in (False,True):
        support=sum(t==label for t,p in nonzero);predicted=sum(p==label for t,p in nonzero);tp=sum(t==label and p==label for t,p in nonzero);den=support+predicted
        weighted+=support*(2.*tp/den if den else 0.)
    f1=weighted/non0_n if non0_n else None
    # Python round(x) uses ties-to-even, matching the locked Acc7 convention.
    acc7=math.fsum(round(min(3.,max(-3.,y)))==round(min(3.,max(-3.,p)))for y,p in zip(truth,prediction))/n
    return dict(N=n,Non0_N=non0_n,MAE=mae,Corr=correlation,Acc2=accuracy,F1=f1,Acc7=acc7)


def mean_sd(values):
    if len(values)!=3 or any(v is None for v in values):return None,None
    return statistics.mean(values),statistics.stdev(values)


def gains(control,candidate):return {k:None if control[k]is None or candidate[k]is None else control[k]-candidate[k]if k=='MAE'else candidate[k]-control[k]for k in METRICS}


def self_check():
    result=score([-2.,-1.,0.,1.,2.],[-1.,1.,0.,1.,2.])
    need(result['N']==5 and result['Non0_N']==4 and abs(result['MAE']-.6)<1e-15 and abs(result['Acc2']-.75)<1e-15 and abs(result['F1']-11./15.)<1e-15 and abs(result['Acc7']-.6)<1e-15,'Hand-computed metric QA failed')
    need([round(x)for x in (-2.5,-1.5,-.5,.5,1.5,2.5)]==[-2,-2,0,0,2,2],'Ties-to-even QA failed')
    need(mean_sd([1.,2.,3.])==(2.,1.),'Mean/sampleSD QA failed')


def run_folder(arm,seed):return ROOT/'runs'/('%s_seed%d'%(arm,seed))


def audit_run(arm,seed,complete,registration_digest,job,seal):
    folder=run_folder(arm,seed);tag='%s seed%d: '%(arm,seed)
    need(complete.get('status')=='completed'and complete.get('TEST_used')is True and complete.get('training_performed')is False,tag+'not a completed inference-only TEST result')
    need(complete.get('preset')==arm and complete.get('seed')==seed,tag+'fixed arm/seed mismatch')
    need(complete.get('N')==EXPECTED_N and complete.get('Non0_N')==EXPECTED_NON0,tag+'TEST denominators differ')
    need('dataset'not in complete or complete['dataset']=='MOSI',tag+'dataset differs')
    for key in ('checkpoint_SHA256','full_state_SHA256','registration_SHA256','predictions_SHA256','scored_predictions_SHA256'):need(good_sha(complete.get(key)),tag+'missing/invalid '+key)
    need(isinstance(complete.get('selected_epoch'),int)and complete['selected_epoch']>=1,tag+'missing original VALID-selected epoch')
    need(complete['registration_SHA256'].lower()==registration_digest,tag+'actual registration file SHA differs')
    for key in ('checkpoint_SHA256','full_state_SHA256','selected_epoch'):
        need(complete[key]==job[key],tag+'frozen registration job identity differs '+key)
    need(seal['predictions_SHA256'].get('%s_seed%d'%(arm,seed))==complete['predictions_SHA256'],tag+'label-free seal hash differs')
    need(complete.get('all_predictions_sealed_before_labels')is True,tag+'missing all-six pre-label seal receipt')
    for key in ('labels_passed_to_model','model_selection_performed'):
        if key in complete:need(complete[key]is False,tag+'inference boundary differs '+key)
    if 'state_after_SHA256'in complete:need(complete['state_after_SHA256']==complete['full_state_SHA256'],tag+'inference changed registered tensors')
    raw=folder/'predictions.csv';scored=folder/'scored_predictions.csv'
    need(sha(raw)==complete['predictions_SHA256'].lower()and sha(scored)==complete['scored_predictions_SHA256'].lower(),tag+'sealed CSV SHA binding differs')
    unlabeled=csv_rows(raw,RAW_COLUMNS);rows=csv_rows(scored,SCORED_COLUMNS)
    need(len(unlabeled)==len(rows)==EXPECTED_N and len({r['id']for r in rows})==EXPECTED_N,tag+'expected686unique TEST IDs')
    need(all(r['id']and r['source_id']for r in rows),tag+'empty identity')
    indices=[int(r['index'])for r in rows];need(indices==list(range(EXPECTED_N)),tag+'TEST indices are not exactly0..685 in canonical order')
    need(all(r['source_id']==r['id'].split('$_$')[0]for r in rows),tag+'source_id differs from original-video ID prefix')
    for plain,row in zip(unlabeled,rows):
        need(all(plain[key]==row[key]for key in RAW_COLUMNS),tag+'score step modified sealed prediction/identity/fallback')
    y=[float(r['y'])for r in rows];p=[float(r['prediction'])for r in rows];result=score(y,p)
    need(result['N']==EXPECTED_N and result['Non0_N']==EXPECTED_NON0,tag+'independent denominators differ')
    for key in METRICS:
        expected=complete.get('metrics',{}).get(key)
        need(result[key]is not None and isinstance(expected,(int,float))and math.isfinite(expected)and abs(result[key]-expected)<=1e-10,tag+'independent '+key+' differs from COMPLETE')
    for alias,main in (('Non0_Acc2','Acc2'),('Non0_F1','F1')):
        if alias in complete['metrics']:need(abs(result[main]-complete['metrics'][alias])<=1e-10,tag+'alias metric differs '+alias)
    for key,expected in (('N',EXPECTED_N),('Non0_N',EXPECTED_NON0)):
        if key in complete['metrics']:need(complete['metrics'][key]==expected,tag+'metric count differs '+key)
    errors=[abs(v-t)for v,t in zip(p,y)]
    need(all(math.isfinite(float(r['absolute_error']))and abs(float(r['absolute_error'])-e)<=1e-10 for r,e in zip(rows,errors)),tag+'absolute-error column differs')
    record=dict(preset=arm,seed=seed,N=EXPECTED_N,Non0_N=EXPECTED_NON0,selected_epoch=complete['selected_epoch'],checkpoint_SHA256=complete['checkpoint_SHA256'],full_state_SHA256=complete['full_state_SHA256'],registration_SHA256=complete['registration_SHA256'],predictions_SHA256=sha(raw),scored_predictions_SHA256=sha(scored),COMPLETE_SHA256=sha(folder/'COMPLETE.json'),metrics={k:result[k]for k in METRICS},TEST_used=True,training_performed=False)
    return record,dict(rows=rows,y=y,p=p,error=errors,signature=[(r['id'],r['source_id'],int(r['index']),float(r['y']))for r in rows])


def main():
    self_check();missing=[];markers={}
    registration_file=ROOT/'FINAL_TEST_REGISTRATION.json';registration=read(registration_file);registration_digest=sha(registration_file)
    need(registration.get('schema')=='MOSI_FIXED_SCOPE_FINAL_TEST_V1','Unexpected final registration schema')
    need(len(registration.get('jobs',[]))==6 and {(j['preset'],j['seed'])for j in registration['jobs']}=={(a,s)for a in ARMS for s in SEEDS},'Registration is not the fixed six-job protocol')
    jobs={(j['preset'],j['seed']):j for j in registration['jobs']}
    seal_file=ROOT/'PREDICTIONS_SEALED_BEFORE_LABELS.json';seal=read(seal_file)
    need(seal.get('all_six_predictions_sealed')is True and seal.get('TEST_labels_materialized')is False and seal.get('registration_SHA256')==registration_digest,'Invalid pre-label six-prediction seal receipt')
    need(set(seal.get('predictions_SHA256',{}))=={'%s_seed%d'%(a,s)for a in ARMS for s in SEEDS},'Seal does not contain exactly six fixed prediction files')
    # No performance computation until every one of the six fixed runs is complete.
    for seed in SEEDS:
        for arm in ARMS:
            folder=run_folder(arm,seed);marker=folder/'COMPLETE.json'
            if not marker.is_file():missing.append(dict(preset=arm,seed=seed,reason='COMPLETE_missing'));continue
            complete=read(marker)
            if complete.get('status')!='completed'or not(folder/'scored_predictions.csv').is_file():missing.append(dict(preset=arm,seed=seed,reason='not_scored_completed'));continue
            markers[(arm,seed)]=complete
    if missing:
        report=dict(status='waiting_for_all_six_completed_no_performance_summary',expected_records=6,ready_records=len(markers),missing=missing,performance_computed=False,training_performed=False)
        dump('INDEPENDENT_FINAL_TEST_STATUS.json',report);print(json.dumps(report,ensure_ascii=True));return 0
    records=[];detail={};signature=None
    for seed in SEEDS:
        for arm in ARMS:
            record,data=audit_run(arm,seed,markers[(arm,seed)],registration_digest,jobs[(arm,seed)],seal);records.append(record);detail[(arm,seed)]=data
            if signature is None:signature=data['signature']
            else:need(signature==data['signature'],'Across-six TEST IDs/source IDs/indices/labels differ')
    need(len({r['registration_SHA256'].lower()for r in records})==1,'Six results do not bind one fixed registration')
    groups=[]
    for arm in ARMS:
        group=dict(preset=arm,seeds=list(SEEDS),seed_count=3,N_unique=EXPECTED_N,Non0_N_unique=EXPECTED_NON0,mean={},sample_SD={})
        for key in METRICS:group['mean'][key],group['sample_SD'][key]=mean_sd([next(r for r in records if r['preset']==arm and r['seed']==seed)['metrics'][key]for seed in SEEDS])
        groups.append(group)
    paired=[]
    for seed in SEEDS:
        control=next(r for r in records if r['preset']==ARMS[0]and r['seed']==seed);candidate=next(r for r in records if r['preset']==ARMS[1]and r['seed']==seed);paired.append(dict(seed=seed,gains_positive_favorable=gains(control['metrics'],candidate['metrics'])))
    gain_summary=dict(mean={},sample_SD={},positive_seed_count={},negative_seed_count={},tie_seed_count={})
    for key in METRICS:
        values=[r['gains_positive_favorable'][key]for r in paired];gain_summary['mean'][key],gain_summary['sample_SD'][key]=mean_sd(values);gain_summary['positive_seed_count'][key]=sum(x>0 for x in values);gain_summary['negative_seed_count'][key]=sum(x<0 for x in values);gain_summary['tie_seed_count'][key]=sum(x==0 for x in values)
    sample_count=EXPECTED_N;control_errors=[statistics.mean(detail[(ARMS[0],s)]['error'][i]for s in SEEDS)for i in range(sample_count)];candidate_errors=[statistics.mean(detail[(ARMS[1],s)]['error'][i]for s in SEEDS)for i in range(sample_count)];average_error_gain=[a-b for a,b in zip(control_errors,candidate_errors)]
    need(abs(statistics.mean(average_error_gain)-gain_summary['mean']['MAE'])<=1e-12,'Per-example mean paired errors differ from mean seed MAE gains')
    video_indices={}
    for i,row in enumerate(signature):video_indices.setdefault(row[1],[]).append(i)
    video_rows=[];video_means=[];sample_set=set(range(sample_count))
    for video,indices in sorted(video_indices.items()):
        outside=sorted(sample_set-set(indices));need(bool(outside),'Cannot leave out the only video');single=[]
        for seed in SEEDS:
            a,b=detail[(ARMS[0],seed)],detail[(ARMS[1],seed)];ma=score([a['y'][i]for i in indices],[a['p'][i]for i in indices]);mb=score([b['y'][i]for i in indices],[b['p'][i]for i in indices]);change=gains(ma,mb);loo=statistics.mean(a['error'][i]-b['error'][i]for i in outside)
            vr=dict(aggregation='single_seed',source_id=video,seed=seed,seed_count=1,N_unique=len(indices),Non0_N_unique=ma['Non0_N'],leave_one_video_out_MAE_gain=loo)
            vr.update({'control_'+k:ma[k]for k in METRICS});vr.update({'candidate_'+k:mb[k]for k in METRICS});vr.update({'gain_'+k:change[k]for k in METRICS});video_rows.append(vr);single.append(vr)
        vr=dict(aggregation='three_seed_mean_of_per_seed_metrics',source_id=video,seed='2026|2027|2028',seed_count=3,N_unique=len(indices),Non0_N_unique=single[0]['Non0_N_unique'],leave_one_video_out_MAE_gain=statistics.mean(average_error_gain[i]for i in outside))
        for prefix in ('control_','candidate_','gain_'):
            for key in METRICS:vr[prefix+key]=mean_sd([r[prefix+key]for r in single])[0]
        need(abs(vr['gain_MAE']-statistics.mean(average_error_gain[i]for i in indices))<=1e-12,'Video mean paired error discrepancy')
        video_rows.append(vr);video_means.append(vr)
    video_summary=dict(original_video_count=len(video_indices),unique_TEST_examples=EXPECTED_N,paired_seed_count=3,aggregation='per-example seed-average paired absolute error, then original-video grouping; metric means are means of per-seed metrics',positive_MAE_gain_videos=sum(r['gain_MAE']>0 for r in video_means),negative_MAE_gain_videos=sum(r['gain_MAE']<0 for r in video_means),tied_MAE_gain_videos=sum(r['gain_MAE']==0 for r in video_means),sample_weighted_MAE_gain=statistics.mean(average_error_gain),video_balanced_MAE_gain=statistics.mean(r['gain_MAE']for r in video_means),minimum_leave_one_video_out_MAE_gain=min(r['leave_one_video_out_MAE_gain']for r in video_means),maximum_leave_one_video_out_MAE_gain=max(r['leave_one_video_out_MAE_gain']for r in video_means),descriptive_only=True)
    def root_csv(path):
        with path.open(encoding='utf-8-sig',newline='')as stream:return list(csv.DictReader(stream))
    root_per_seed_file=ROOT/'FINAL_TEST_METRICS_PER_SEED.csv';root_mean_file=ROOT/'FINAL_TEST_METRICS_MEAN_SD.csv';root_status_file=ROOT/'FINAL_STATUS.json'
    root_records=root_csv(root_per_seed_file);root_groups=root_csv(root_mean_file);root_status=read(root_status_file)
    need(len(root_records)==6 and {(r['preset'],int(r['seed']))for r in root_records}==set(jobs),'Root per-seed CSV does not contain fixed six jobs')
    need(len(root_groups)==2 and {r['preset']for r in root_groups}==set(ARMS),'Root mean CSV arm set differs')
    need(root_status.get('status')=='completed_fixed_six_checkpoint_TEST'and root_status.get('completed_jobs')==6 and root_status.get('registration_SHA256')==registration_digest and root_status.get('training_performed')is False and root_status.get('no_TEST_selection')is True,'Root FINAL_STATUS protocol differs')
    cross=dict(per_seed_max_abs_gap=0.,mean_max_abs_gap=0.,sample_SD_max_abs_gap=0.,mean_gain_max_abs_gap=0.)
    for rec in records:
        other=next(r for r in root_records if r['preset']==rec['preset']and int(r['seed'])==rec['seed'])
        need(int(other['N'])==EXPECTED_N and int(other['Non0_N'])==EXPECTED_NON0 and int(other['selected_epoch'])==rec['selected_epoch']and other['checkpoint_SHA256']==rec['checkpoint_SHA256'],'Root per-seed metadata differs')
        for key in METRICS:cross['per_seed_max_abs_gap']=max(cross['per_seed_max_abs_gap'],abs(rec['metrics'][key]-float(other[key])))
    for group in groups:
        other=next(r for r in root_groups if r['preset']==group['preset']);st=next(r for r in root_status['groups']if r['preset']==group['preset'])
        need(int(other['seeds'])==3 and int(other['N_unique'])==EXPECTED_N and int(other['Non0_N_unique'])==EXPECTED_NON0,'Root mean CSV count differs')
        for key in METRICS:
            for v in (float(other[key+'_mean']),st[key+'_mean']):cross['mean_max_abs_gap']=max(cross['mean_max_abs_gap'],abs(group['mean'][key]-v))
            for v in (float(other[key+'_SD']),st[key+'_SD']):cross['sample_SD_max_abs_gap']=max(cross['sample_SD_max_abs_gap'],abs(group['sample_SD'][key]-v))
    for key in METRICS:cross['mean_gain_max_abs_gap']=max(cross['mean_gain_max_abs_gap'],abs(gain_summary['mean'][key]-root_status['gains_positive_is_better'][key]))
    need(max(cross.values())<=1e-10,'Independent score differs from root per-seed/mean/sampleSD/gain reports')
    cross.update(status='passed',registration_file_SHA256=registration_digest,pre_label_seal_SHA256=sha(seal_file),root_per_seed_CSV_SHA256=sha(root_per_seed_file),root_mean_CSV_SHA256=sha(root_mean_file),root_FINAL_STATUS_SHA256=sha(root_status_file),actual_registration_and_job_checkpoint_map_verified=True,indices_and_original_video_prefix_verified=True)
    report=dict(root_crosscheck=cross,status='complete_fixed_six_final_TEST_independent_scoring',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),script_SHA256=sha(Path(__file__)),expected_records=6,verified_records=6,seeds=list(SEEDS),arms=list(ARMS),N_unique=EXPECTED_N,Non0_N_unique=EXPECTED_NON0,clip_seed_records=EXPECTED_N*3,clip_seed_records_are_not_independent_examples=True,selection='all six frozen VALID-selected checkpoints; no TEST-based epoch/seed/configuration selection',metric_protocol=dict(MAE='raw native scores',Corr='Pearson raw native scores',Acc2='exclude y==0; positive iff score>0',F1='truth-support weighted F1 on same Non0 subset',Acc7='clip both to[-3,3], round ties-to-even'),aggregation='arithmetic mean and sampleSD(ddof1) of per-seed metrics, never metrics of averaged predictions',records=records,groups=groups,paired_seed_gains=paired,paired_gain_summary=gain_summary,paired_video_summary=video_summary,training_performed=False,model_calls=0,PKL_read=False,TEST_used=True,limitations=['686 unique clips, with30 zero-label clips excluded only from Acc2/F1; repeated over3paired training seeds.','Seed means/sampleSD are descriptive across3seeds, not2058 independent clips and not an ensemble.','Original-video grouping and leave-one-video-out are descriptive; no formal significance or broad superiority claim.','This scorer reads only final CSV/COMPLETE outputs; it does not reconstruct models or read checkpoint contents.','No seed replacement, threshold calibration, further tuning, new training, or manuscript modification.','The study registration discloses prior VALID and TEST development; a fresh blind benchmark or SOTA comparison is not established by this fixed checkpoint recheck.'])
    write_csv('INDEPENDENT_FINAL_TEST_PER_SEED.csv',['preset','seed','N','Non0_N','selected_epoch',*METRICS,'checkpoint_SHA256','full_state_SHA256','registration_SHA256','predictions_SHA256','scored_predictions_SHA256','COMPLETE_SHA256'],[dict(**{k:v for k,v in r.items()if k!='metrics'},**r['metrics'])for r in records])
    write_csv('INDEPENDENT_FINAL_TEST_MEAN_SD.csv',['preset','seed_count','N_unique','Non0_N_unique',*[key+suf for key in METRICS for suf in ('_mean','_sample_SD')]],[dict(preset=r['preset'],seed_count=3,N_unique=EXPECTED_N,Non0_N_unique=EXPECTED_NON0,**{key+'_mean':r['mean'][key]for key in METRICS},**{key+'_sample_SD':r['sample_SD'][key]for key in METRICS})for r in groups])
    write_csv('INDEPENDENT_FINAL_TEST_PAIRED_GAINS.csv',['seed',*METRICS],[dict(seed=r['seed'],**r['gains_positive_favorable'])for r in paired])
    write_csv('INDEPENDENT_FINAL_TEST_BY_VIDEO.csv',['aggregation','source_id','seed','seed_count','N_unique','Non0_N_unique',*[prefix+key for prefix in ('control_','candidate_','gain_')for key in METRICS],'leave_one_video_out_MAE_gain'],video_rows)
    write_csv('INDEPENDENT_FINAL_TEST_PAIRED_EXAMPLES.csv',['id','source_id','index','y','seed_count','control_seed_mean_absolute_error','candidate_seed_mean_absolute_error','seed_mean_MAE_gain',*['MAE_gain_seed%d'%s for s in SEEDS]],[dict(id=row[0],source_id=row[1],index=row[2],y=row[3],seed_count=3,control_seed_mean_absolute_error=control_errors[i],candidate_seed_mean_absolute_error=candidate_errors[i],seed_mean_MAE_gain=average_error_gain[i],**{'MAE_gain_seed%d'%s:detail[(ARMS[0],s)]['error'][i]-detail[(ARMS[1],s)]['error'][i]for s in SEEDS})for i,row in enumerate(signature)])
    lines=['# Fixed MOSI final TEST: independent standard-library scoring','','Six frozen checkpoints, all three paired seeds, no new model call or tuning. TEST686 unique clips; Non0 classification656. Means ± sample SD come from per-seed metrics, not an ensemble.','','| arm | seeds | MAE↓ | Corr↑ | Non0 Acc2 (%)↑ | weighted F1 (%)↑ | Acc7 (%)↑ |','|---|---:|---:|---:|---:|---:|---:|']
    for group in groups:lines.append('| '+group['preset']+' | 3 | '+' | '.join('%.6f ± %.6f'%(group['mean'][k]*(100 if k in ('Acc2','F1','Acc7')else 1),group['sample_SD'][k]*(100 if k in ('Acc2','F1','Acc7')else 1))for k in METRICS)+' |')
    lines+=['','last12 minus matched last4 favorable gains: '+', '.join(k+'=%+.6f'%gain_summary['mean'][k]for k in METRICS)+'.','Positive/negative/tied seed counts: '+str({k:(gain_summary['positive_seed_count'][k],gain_summary['negative_seed_count'][k],gain_summary['tie_seed_count'][k])for k in METRICS})+'.','Original videos with positive/negative/tied MAE gain: '+str((video_summary['positive_MAE_gain_videos'],video_summary['negative_MAE_gain_videos'],video_summary['tied_MAE_gain_videos']))+' / '+str(video_summary['original_video_count'])+'. Leave-one-video-out MAE gains range %.6f to %.6f.'%(video_summary['minimum_leave_one_video_out_MAE_gain'],video_summary['maximum_leave_one_video_out_MAE_gain']),'','Subgroup Corr is blank/undefined for a constant target or prediction; Non0 metrics are undefined if a subgroup has no nonzero labels. No undefined subgroup value is converted to zero.','',*['- '+x for x in report['limitations']],'']
    output('INDEPENDENT_FINAL_TEST_READOUT.md','\n'.join(lines));dump('INDEPENDENT_FINAL_TEST_SUMMARY.json',report);dump('INDEPENDENT_FINAL_TEST_STATUS.json',dict(status=report['status'],verified_records=6,N_unique=EXPECTED_N,Non0_N_unique=EXPECTED_NON0,performance_computed=True,training_performed=False))
    print(json.dumps(dict(status=report['status'],root_crosscheck=cross,groups=groups,paired_gain_summary=gain_summary,video_summary=video_summary),ensure_ascii=True));return 0


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as error:
        dump('INDEPENDENT_FINAL_TEST_FAILURE.json',dict(status='failed_independent_audit',error=repr(error),created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_performed=False,model_calls=0,PKL_read=False))
        raise
