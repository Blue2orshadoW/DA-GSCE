"""Collect v2 frozen-receiver diagnosis; no fitting and no TEST scoring."""
import argparse,collections,csv,hashlib,json,math,tarfile,time
from pathlib import Path
import numpy as np
from workflow_support_v2 import read,write,sha
ROOT=Path(__file__).resolve().parents[1]
COUNTS={'CH_SIMS':456,'CH_SIMSV2':647,'MOSI':229}
NAMES=('registered_loader_v2.py','evidence_adapter_v2.py','diagnosis_protocol_v2.py','explain_receiver_v2.py')

def csvwrite(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)

def csvread(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def validate_job(folder,r,registration_path):
    ds=r['task']['dataset'];n=COUNTS[ds];s=read(folder/'summary.json');gate=read(folder/'VALID_REPLAY_GATE.json')
    if (s.get('status')!='completed' or s.get('protocol_version')!='source_separated_v2' or s.get('N')!=n or not s.get('full_VALID') or
        s.get('dataset')!=ds or s.get('receiver_arm')!=r['task']['arm'] or s.get('pins',{}).get('model_is_random_tiny') is not False or s.get('TEST_used') is not False or s.get('training_performed') is not False):raise ValueError('Summary identity/scope mismatch')
    if s.get('epsilon')!=.05 or s.get('numerical_guard')!=2e-5:raise ValueError('Explanation protocol mismatch')
    if s['pins']['checkpoint_SHA256']!=r['complete']['checkpoint_SHA256'] or s['pins']['registration_SHA256']!=sha(registration_path):raise ValueError('Checkpoint/registration pin mismatch')
    if gate.get('status')!='passed' or gate.get('N')!=n or not gate.get('full_VALID'):raise ValueError('Native replay gate incomplete')
    if set(s['pins'].get('diagnosis_code_SHA256',{}))!=set(NAMES):raise ValueError('Diagnostic source provenance incomplete')
    for name,h in s['pins']['diagnosis_code_SHA256'].items():
        if sha(ROOT/'code'/name)!=h:raise ValueError('Diagnostic source changed: '+name)
    shared=s['pins'].get('shared_legacy_code_SHA256',{})
    required_shared={'explain_complete.py','hierarchy.py','model.py','receiver_complete.py','audit_receivers.py','checkpoint_io.py','dataio.py','profile_data.py','profiles.py'}
    if set(shared)!=required_shared:raise ValueError('Shared source provenance incomplete')
    for name,h in shared.items():
        if sha(ROOT/'code'/name)!=h:raise ValueError('Shared source changed: '+name)
    core=s['pins'].get('diagnostic_core_SHA256',{})
    if set(core)!=set(('scd.py','ccd_search.py','ccd_chinese.py','sensitivity.py','certificate.py')):raise ValueError('Diagnostic core provenance incomplete')
    for name,h in core.items():
        if sha(ROOT/'vendor/gscd_core'/name)!=h:raise ValueError('Shared diagnostic core changed: '+name)
    src=Path(r['source_folder'])/'valid_predictions.csv';ref=csvread(src)
    if s['pins']['saved_VALID_CSV_SHA256']!=sha(src):raise ValueError('Reference CSV changed')
    with (folder/'per_example.jsonl').open(encoding='utf8') as f:cases=[json.loads(x) for x in f if x.strip()]
    if len(cases)!=n or len(ref)!=n or [x['id'] for x in cases]!=[x['id'] for x in ref]:raise ValueError('ID/count/order mismatch')
    if len({x['id'] for x in cases})!=n:raise ValueError('Duplicate cases')
    from diagnosis_protocol_v2 import get_predicate
    predicate=get_predicate(ds)
    if s.get('predicate')!=predicate.metadata():raise ValueError('Predicate metadata mismatch')
    for i,x in enumerate(cases):
        if x['index']!=i or x['units_registered']!=14:raise ValueError('Unit/index protocol mismatch')
        raw=float(x['prediction_native']);original=float(ref[i]['prediction']);scale=3. if ds=='MOSI' else 1.
        if not math.isfinite(raw) or abs(raw-original)/scale>2e-5:raise ValueError('Prediction replay changed')
        c=x['fine_certificate'];z=x['finite_check']
        for key in ('S','K','D'):
            if len(c[key])!=len(set(c[key])) or any(not isinstance(j,int) or j<0 or j>=x['units_present'] for j in c[key]):raise ValueError('Invalid compact certificate indices')
        if c['S_status']=='point_verified':
            if not z['S_point_ok'] or not math.isfinite(z['S_native_score']) or abs(z['S_native_score']-raw/scale)>s['epsilon'] or predicate.category(z['S_native_score'])!=predicate.category(raw/scale):raise ValueError('Invalid verified S')
        if c['K_status']=='completion_bound_verified':
            lo,hi=z['K']['actual_score_interval']
            if not math.isfinite(lo) or not math.isfinite(hi) or lo>hi or z['K']['counterexamples'] or max(abs(lo-raw/scale),abs(hi-raw/scale))>s['epsilon'] or predicate.category(lo)!=predicate.category(raw/scale) or predicate.category(hi)!=predicate.category(raw/scale):raise ValueError('Invalid verified K')
        if c['D_status']=='minimum_cardinality_verified':
            if not z['D_solver_minimum_matches_exhaustive'] or not z['D_witness_valid'] or not math.isfinite(z['D_native_score']) or len(c['D'])!=z['D_exhaustive_minimum_cardinality'] or len(c['D'])>=x['units_present'] or predicate.category(z['D_native_score'])==predicate.category(raw/scale):raise ValueError('Invalid verified D')
        if ds=='MOSI':
            std=lambda v:int(np.rint(np.clip(v,-1.,1.)))
            if c['S_status']=='point_verified' and std(z['S_native_score']*3)!=std(raw):raise ValueError('S differs under standard Acc3')
            if c['K_status']=='completion_bound_verified':
                lo,hi=z['K']['actual_score_interval']
                if std(lo*3)!=std(raw) or std(hi*3)!=std(raw):raise ValueError('K differs under standard Acc3')
            if c['D_status']=='minimum_cardinality_verified' and std(z['D_native_score']*3)==std(raw):raise ValueError('D differs under standard Acc3')
    return s,cases,ref

def pack(out,config):
    target=out/'DA_GSCE_ManuscriptReady_review.tar.gz';temp=target.with_name(target.name+'.tmp')
    allowed={'.py','.sh','.json','.jsonl','.csv','.log','.md','.tex','.bib','.txt','.yaml','.yml','.diff'}
    members={}
    for p in out.rglob('*'):
        if p.is_file() and p.name!='COLLECTION_RECEIPT.json' and p.suffix.lower() in allowed and not p.name.endswith('.tmp'):
            members['outputs/manuscript_ready_v2/'+str(p.relative_to(out)).replace('\\','/')]=p
    for name in ('registered_loader_v2.py','evidence_adapter_v2.py','diagnosis_protocol_v2.py','explain_receiver_v2.py','training_registry_v2.py','workflow_support_v2.py','collect_manuscript_ready_v2.py','run_manuscript_ready_v2.py'):
        p=ROOT/'code'/name
        if p.is_file():members['code/'+name]=p
    for p in (ROOT/'manuscript').glob('*v2*'):
        if p.is_file() and p.suffix in allowed:members['manuscript/'+p.name]=p
    for name in ('attach_case_text.py','model.py','receiver_complete.py','hierarchy.py','explain_complete.py'):
        p=ROOT/'code'/name
        if p.is_file():members['code/'+name]=p
    for p in (ROOT/'vendor/gscd_core').glob('*.py'):
        members['vendor/gscd_core/'+p.name]=p
    members['configs/manuscript_ready_v2.json']=config
    with tarfile.open(temp,'w:gz') as t:
        for name,p in sorted(members.items()):t.add(p,arcname=name,recursive=False)
    temp.replace(target)
    return dict(path=str(target),bytes=target.stat().st_size,SHA256=sha(target),files=len(members),weights_original_data_cache_excluded=True)

def collect(out,registration_path,config):
    out=Path(out);reg=read(registration_path);result=[];fail=[];case_rows=[];effects=[];predicate_rows=[];example_rows=[]
    for r in reg['jobs']:
        folder=out/'jobs'/r['job_id']
        try:
            s,cases,ref=validate_job(folder,r,registration_path)
            ds=r['task']['dataset'];seed=r['task']['seed'];arm=r['task']['arm'];y=np.asarray([float(x['y']) for x in ref]);p=np.asarray([float(x['prediction']) for x in ref])
            row=dict(dataset=ds,arm=arm,seed=seed,N=len(y),MAE=float(abs(y-p).mean()),Corr=float(np.corrcoef(y,p)[0,1]),Acc3=float((np.rint(np.clip(y,-1,1))==np.rint(np.clip(p,-1,1))).mean()) if ds=='MOSI' else float((np.searchsorted([-.1,.1],y,side='left')==np.searchsorted([-.1,.1],p,side='left')).mean()),slot_count=s['slot_count'],seconds=s['seconds'],checkpoint_SHA256=s['pins']['checkpoint_SHA256'],max_native_trace_gap=s['max_fine_native_trace_gap'],S_point_verified=s['S_status_counts'].get('point_verified',0),K_bound_verified=s['K_status_counts'].get('completion_bound_verified',0),D_min_verified=s['D_status_counts'].get('minimum_cardinality_verified',0),D_unknown=sum(v for k,v in s['D_status_counts'].items() if k not in ('minimum_cardinality_verified','absence_verified','feasible_witness')),coarse_K_fine_counterexamples=s['coarse_K_with_fine_counterexample'],coupled_K_fraction=s['coupled_K_mean_fraction'],independent_K_fraction=s['independent_K_mean_fraction'])
            for x in s['functional_metrics']:row[x['method']+'_replay_MAE_q']=x['score_MAE']
            result.append(row)
            selected=list(cases[:2])
            selected += [x for x in cases if x['coarse_K_verified'] and x['coarse_K_in_fine_backgrounds']['counterexamples']][:2]
            selected += [x for x in cases if x['fine_certificate']['D_status']=='minimum_cardinality_verified' and len(x['fine_certificate']['D'])>=2][:2]
            unique={}
            for example in selected:unique[example['id']]=example
            example_rows.extend(dict(example,dataset=ds,receiver_arm=arm,seed=seed,job_id=r['job_id']) for example in unique.values())
            # Immutable small artifacts for independent review, including the historical reuse.
            target=out/'reference_training'/r['job_id'];target.mkdir(parents=True,exist_ok=True)
            for name in ('complete.json','protocol.json','valid_predictions.csv'):
                source=Path(r['source_folder'])/name;(target/name).write_bytes(source.read_bytes())
            pr=dict(dataset=ds,arm=arm,seed=seed,N=len(cases),verified_S=row['S_point_verified'],verified_K=row['K_bound_verified'],verified_D=row['D_min_verified'],standard_class_violation_count=0)
            if ds=='MOSI':predicate_rows.append(pr)
            for i,x in enumerate(cases):
                c=x['fine_certificate'];z=x['finite_check'];w=x['coarse_K_in_fine_backgrounds']['witness'];sc=x['description_state_predictions_raw']
                case_rows.append(dict(dataset=ds,arm=arm,seed=seed,id=x['id'],raw_text=x['raw_text'],y=float(y[i]),prediction=float(p[i]),S_size=len(c['S']),K_size=len(c['K']),D_size=len(c['D']),D_status=c['D_status'],D_minimum=z['D_exhaustive_minimum_cardinality'],coupled_K_size=x['K_bound_control']['coupled']['size'],independent_K_size=x['K_bound_control']['independent_neuron']['size'],coarse_K_fine_refuted=bool(x['coarse_K_verified'] and x['coarse_K_in_fine_backgrounds']['counterexamples']),coarse_K_first_witness_raw=None if w is None else w['native_raw_score']))
                for channel,key,avail in [('GA','without_GA',x['description_GA_available']),('GV','without_GV',x['description_GV_available']),('GA_GV','without_both',x['description_GA_available'] or x['description_GV_available'])]:
                    delta=abs(float(sc[key])-y[i])-abs(float(sc['both'])-y[i])
                    effects.append(dict(dataset=ds,arm=arm,seed=seed,id=x['id'],channel=channel,available=bool(avail),y=float(y[i]),with_prediction=sc['both'],without_prediction=sc[key],error_change_without_minus_with=float(delta),interpretation='fixed-model intervention, not retraining ablation or factual truth'))
        except Exception as exc:fail.append(dict(job_id=r['job_id'],error=repr(exc)))
    attachments=[];attachment_status=[]
    try:
        import attach_case_text as attach
        for ds in COUNTS:
            chosen=[x for x in example_rows if x['dataset']==ds]
            if not chosen:continue
            try:
                prepared,attempts=attach.resolve_prepared(ds)
                attached,provenance=attach.attach_rows(chosen,prepared,ds)
                attachments.extend(attached)
                attachment_status.append(dict(dataset=ds,prepared_candidates=attempts,source_identity=provenance,status_counts=dict(collections.Counter(x['case_text_status'] for x in attached))))
            except Exception as exc:
                attachments.extend(dict(x,case_text_status='unavailable',case_text_error=repr(exc)) for x in chosen)
                attachment_status.append(dict(dataset=ds,status='unavailable',error=repr(exc)))
    except ImportError as exc:
        attachments=[dict(x,case_text_status='unavailable',case_text_error=repr(exc)) for x in example_rows]
        attachment_status.append(dict(status='unavailable',error=repr(exc)))
    with (out/'CASES_WITH_SOURCE_TEXT.jsonl').open('w',encoding='utf8') as f:
        for x in attachments:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
    write(out/'CASE_TEXT_PROVENANCE.json',dict(status='optional_attachment_completed',datasets=attachment_status,numeric_results_changed=False,generated_text_is_verified_fact=False,word_level_alignment_claim=False,TEST_arrays_materialized=False))
    csvwrite(out/'PREDICTION_AND_DIAGNOSIS_PER_RUN.csv',result);csvwrite(out/'CASES_INDEX.csv',case_rows);csvwrite(out/'DESCRIPTION_FIXED_MODEL_EFFECTS.csv',effects);csvwrite(out/'MOSI_PREDICATE_CONSISTENCY.csv',predicate_rows)
    groups=collections.defaultdict(list)
    for r in result:groups[(r['dataset'],r['arm'])].append(r)
    aggregated=[]
    for (ds,arm),rr in sorted(groups.items()):
        d=dict(dataset=ds,arm=arm,n_seeds=len(rr),N_per_seed=rr[0]['N'])
        for k in ('MAE','Corr','Acc3','coupled_K_fraction','independent_K_fraction','SCD_replay_MAE_q','LOO_additive_replay_MAE_q','score_IG_additive_replay_MAE_q'):
            values=[x[k] for x in rr];d[k+'_mean']=float(np.mean(values));d[k+'_sample_SD']=float(np.std(values,ddof=1)) if len(values)>1 else None
        d['coarse_K_fine_counterexamples']=sum(x['coarse_K_fine_counterexamples'] for x in rr);d['D_unknown']=sum(x['D_unknown'] for x in rr);aggregated.append(d)
    csvwrite(out/'MEAN_SD.csv',aggregated)
    ready=len(result)==18 and not fail
    report=dict(status='completed_development_diagnosis_final_TEST_pending' if ready else 'partial_or_failed',verified_jobs=len(result),expected_jobs=18,issues=fail,training_performed=False,TEST_used=False,TEST_locked=True,primary_receiver_candidate='plain_concat',selection_scope=reg['selection_scope'],same_receiver_no_description_retraining_done=False,external_TEST_benchmark_complete=False,scope='No new predictive training; existing predictions retained. Final TEST and external comparison remain separate.')
    write(out/'FINAL_STATUS.json',report)
    report['archive']=pack(out,Path(config));write(out/'COLLECTION_RECEIPT.json',dict(status=report['status'],archive=report['archive'],verified_jobs=len(result),training_performed=False,TEST_locked=True))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--registration',required=True);p.add_argument('--config',required=True);a=p.parse_args()
    r=collect(a.out,a.registration,a.config);print(json.dumps(r,ensure_ascii=False),flush=True);raise SystemExit(0 if r['verified_jobs']==18 and not r['issues'] else 1)
