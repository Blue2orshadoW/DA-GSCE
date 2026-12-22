"""Unified prediction-preserving diagnosis for frozen existing 3/5-slot heads."""
import argparse,csv,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import audit_receivers as assets
from explain_complete import states,one_record,CountingTrace,independent_interval,summarize
from explain_complete import map_tensors
from evidence_adapter_v2 import EvidenceAdapterV2
from diagnosis_protocol_v2 import get_predicate,explain_trace,certificate_accepts,_q_bounds
from registered_loader_v2 import load_matrix_record_v2
ROOT=Path(__file__).resolve().parents[1]
GUARD=2e-5

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    temp.replace(path)

def sha(path):return assets.sha256(path)

def native_scores(model,adapter,e,masks,coarse=False,chunk=512):
    result=[]
    with torch.no_grad():
        for start in range(0,len(masks),chunk):
            keep=torch.as_tensor(masks[start:start+chunk],device=e['vectors'].device)
            out=adapter.read_coarse_evidence(e,keep) if coarse else adapter.read_evidence(e,keep)
            result.append(out['prediction'].cpu().double().numpy()/model.scale)
    values=np.concatenate(result)
    if not np.isfinite(values).all():raise assets.AuditBlocked('Nonfinite native head replay')
    return values

def trace_scores_q(trace,masks,chunk=2048):
    values=np.concatenate([trace.scores(masks[i:i+chunk])/trace.scale for i in range(0,len(masks),chunk)])
    if not np.isfinite(values).all():raise assets.AuditBlocked('Nonfinite exhaustive trace')
    return values

def greedy_K_v2(trace,epsilon,predicate,kind):
    factual=float(trace.scores(np.ones(trace.n,bool))/trace.scale)
    order=np.argsort(abs(factual-trace.scores(~np.eye(trace.n,dtype=bool))/trace.scale),kind='stable')
    keep=np.ones(trace.n,bool);queries=0;changed=True
    bound=trace.completion_interval if kind=='coupled' else lambda k:independent_interval(trace,k)
    while changed:
        changed=False
        for j in order:
            if not keep[j]:continue
            candidate=keep.copy();candidate[j]=False;queries+=1
            if certificate_accepts(bound(candidate),factual,epsilon,guard=GUARD,predicate=predicate):
                keep=candidate;changed=True
    interval=_q_bounds(bound(keep));queries+=1
    return {'indices':np.flatnonzero(keep).tolist(),'size':int(keep.sum()),'fraction':float(keep.mean()) if trace.n else 0.,
            'score_interval':interval.tolist(),'completion_bound_queries':queries,'minimum_cardinality_claim':False,
            'order':'same fixed full-minus-single-deletion order','predicate':predicate.metadata()}

def completion_check_v2(keep,masks,scores,factual,epsilon,predicate):
    take=np.all(masks[:,keep],axis=1) if keep.any() else np.ones(len(masks),bool)
    current=scores[take]
    bad=(abs(current-factual)>epsilon)|np.asarray([predicate.category(float(x))!=predicate.category(factual) for x in current])
    ix=np.flatnonzero(take);witness=None
    if bad.any():
        j=int(ix[np.flatnonzero(bad)[0]])
        witness={'keep_compact':masks[j].astype(int).tolist(),'score':float(scores[j]),'class':predicate.category(float(scores[j])),'score_change':float(scores[j]-factual)}
    return dict(completion_count=int(take.sum()),counterexamples=int(bad.sum()),witness=witness,actual_score_interval=[float(current.min()),float(current.max())])


def empty_evidence_case(model,adapter,e,record,epsilon,predicate):
    """Keep the prediction and row; make no nontrivial explanatory guarantee."""
    started=time.perf_counter();mask=np.ones((1,adapter.n),bool)
    q=float(native_scores(model,adapter,e,mask)[0]);trace=adapter.extract_trace(e,compact=True,trace_class=CountingTrace)
    tq=float(trace.scores(np.zeros(0,bool))/model.scale);gap=abs(tq-q)
    if gap>GUARD:raise assets.AuditBlocked('Empty-evidence trace mismatch')
    status='unresolved_no_available_evidence'
    check=dict(completion_count=1,counterexamples=0,witness=None,actual_score_interval=[tq,tq])
    cert=dict(prediction=tq,category=predicate.category(tq),S=[],K=[],D=[],S_status=status,K_status=status,D_status=status,
        S_score=tq,K_score_interval=[tq,tq],S_minimum_cardinality_claim=False,S_inclusion_minimal_claim=False,
        D_solver_result=dict(found=False,removed=[],after=None,minimum_cardinality_proved=False,budget_exhausted=False,
        counts=dict(readouts=0,bound_evaluations=0,pruned_subtrees=0)),epsilon=epsilon,numerical_guard=GUARD)
    control=dict(indices=[],size=0,fraction=0.,score_interval=[tq,tq],completion_bound_queries=0,
        minimum_cardinality_claim=False,exhaustive_completion_check=check)
    methods=[]
    for name,error in [('SCD',gap),('LOO_additive',0.),('score_IG_additive',0.)]:
        methods.append(dict(id=record['id'],method=name,native_states=1,sum_abs_error=error,score_MAE=error,max_abs_error=error,
            native_raw_score_MAE=error*model.scale,native_scale=model.scale,error_units='q',reference='empty evidence singleton; not a substantive explanation'))
    return dict(record,units_registered=adapter.n,units_present=0,epsilon=epsilon,numerical_guard=GUARD,
        prediction_native=q*model.scale,prediction_trace=tq*model.scale,prediction_q_native=q,prediction_q_trace=tq,native_scale=float(model.scale),
        predicate_score=predicate.metadata(),receiver_arm=getattr(model,'arm','full'),readout_slots=adapter.slot_count,
        coarse_lift_states=0,coarse_lift_max_abs_gap=gap,fine_native_reference_states=1,fine_native_trace_max_abs_gap=gap,
        alpha=e['alpha'][0].cpu().tolist(),description_vectors_preserved=True,source_hook_calls=e['formation_hook_calls'],
        unit_registry=adapter.registry(e),trace_unit_indices=[],trace_unit_ids=[],fine_certificate=cert,
        solver_query_counts=dict(score_states=0,score_calls=0,completion_bounds=0,removal_bounds=0),
        native_query_counts=dict(singleton_no_evidence=1),finite_check=dict(states=1,S_point_ok=True,K=check,S_native_score=q,D_native_score=q,
        S_native_trace_abs_gap=gap,D_native_trace_abs_gap=gap,D_witness_valid=False,D_solver_found=False,D_exhaustive_minimum_cardinality=None,
        D_solver_minimum_matches_exhaustive=True,scope='no nonempty retained subset exists'),
        K_bound_control=dict(coupled=control,independent_neuron=control),coarse_certificate=cert,coarse_K_verified=False,
        coarse_K_in_fine_backgrounds=check,K_retained_positions={m:dict(positions_total=0,positions_retained=0,fraction=0.) for m in ('T','A','V')},
        K_GA_retained=False,K_GV_retained=False,methods=methods,IG_path_intervals=0,
        description_state_predictions_raw={name:q*model.scale for name in ('both','without_GA','without_GV','without_both')},
        description_GA_available=False,description_GV_available=False,no_evidence_fallback=True,seconds=time.perf_counter()-started)

def evaluate_case_v2(model,adapter,e,record,epsilon,row_seed,max_units,predicate):
    started=time.perf_counter();n_total=adapter.n
    if not bool(e['present'].any()):return empty_evidence_case(model,adapter,e,record,epsilon,predicate)
    # Original coarse masks are all checked, including masks of absent units.
    coarse_masks=states(8)
    coarse_native=native_scores(model,adapter,e['coarse_evidence'],coarse_masks,coarse=True)
    lifted=adapter.lift_coarse_mask(torch.from_numpy(coarse_masks)).numpy()
    fine_lifted=native_scores(model,adapter,e,lifted)
    lift_gap=float(abs(coarse_native-fine_lifted).max())
    if lift_gap>GUARD:raise assets.AuditBlocked('coarse/fine native mismatch for '+record['id'])
    t=adapter.extract_trace(e,compact=True,trace_class=CountingTrace)
    # Preserve native trace.scale; all predicates and comparisons below use q.
    if not all(np.isfinite(np.asarray(x)).all()for x in(t.c,t.b,t.w,t.o)):
        raise assets.AuditBlocked('Nonfinite SCD coefficients for '+record['id'])
    if t.n>max_units:raise assets.AuditBlocked('Exhaustive fine domain has %d units; explicit cap=%d. Use split-factor=2.'%(t.n,max_units))
    # Native reference contains every coarse lift, all single deletions, and 128
    # fixed-RNG fine masks. Rank/additive methods are approximations, not certifiers.
    rng=np.random.RandomState(row_seed)
    random=rng.randint(0,2,size=(128,n_total)).astype(bool)
    random&=e['present'][0].cpu().numpy()[None,:]
    single=np.ones((t.n,n_total),bool)
    single[:,~e['present'][0].cpu().numpy()]=False
    single[np.arange(t.n),t.unit_indices]=False
    reference=np.unique(np.concatenate((lifted,random,single),0),axis=0)
    reference&=e['present'][0].cpu().numpy()[None,:]
    reference=np.unique(reference,axis=0)
    native=native_scores(model,adapter,e,reference)
    compact=reference[:,t.unit_indices]
    scd=np.asarray(t.scores(compact),np.float64)/model.scale
    if not np.isfinite(scd).all():raise assets.AuditBlocked('Nonfinite SCD score for '+record['id'])
    gap=float(abs(native-scd).max())
    if gap>GUARD:raise assets.AuditBlocked('fine native/trace mismatch for '+record['id'])
    full=float(coarse_native[-1]);empty=float(coarse_native[0])
    def native_lookup(mask):
        indices=np.flatnonzero(np.all(reference==mask,axis=1))
        if not len(indices):raise RuntimeError('Missing native reference mask')
        return float(native[int(indices[0])])
    delta=np.array([full-native_lookup(single[j])for j in range(t.n)])
    ig,ig_intervals=t.score_ig();ig=ig/model.scale
    approx={'SCD':scd,'LOO_additive':full-(~compact)@delta,
            'score_IG_additive':empty+compact@ig}
    metrics=[]
    for name,p in approx.items():
        if not np.isfinite(p).all():raise assets.AuditBlocked('Nonfinite additive score: '+name)
        error=abs(np.asarray(p)-native)
        metrics.append({'id':record['id'],'method':name,'native_states':len(native),
            'sum_abs_error':float(error.sum()),'score_MAE':float(error.mean()),
            'max_abs_error':float(error.max()),'native_raw_score_MAE':float(error.mean()*model.scale),
            'native_scale':float(model.scale),'error_units':'normalized q; native_raw_score_MAE reported separately',
            'reference':'same independent FP32 native fine-state library',
            'formula':{'SCD':'tanh(o+w ReLU(b+k c))','LOO_additive':'native_full - sum_removed(native_full-native_single_delete)',
                       'score_IG_additive':'native_empty + sum_retained(exact score-path IG)'}[name]})
    # Run original searches first; independent exhaustive checks never upgrade a
    # solver's unknown/feasible status or become uncharged solver calls.
    t.reset();certificate=explain_trace(t,epsilon=epsilon,numerical_guard=GUARD,predicate=predicate)
    solver_queries=dict(t.counts)
    coupled=greedy_K_v2(t,epsilon,predicate,'coupled');independent=greedy_K_v2(t,epsilon,predicate,'independent')
    all_masks=states(t.n);all_scores=trace_scores_q(t,all_masks)
    trace_full=float(all_scores[-1]);cls=predicate.category(trace_full)
    s=np.zeros(t.n,bool);s[certificate['S']]=True
    s_score=float(t.scores(s))/model.scale;s_ok=predicate.category(s_score)==cls and abs(s_score-trace_full)<=epsilon
    k=np.zeros(t.n,bool);k[certificate['K']]=True
    k_check=completion_check_v2(k,all_masks,all_scores,trace_full,epsilon,predicate)
    for entry in(coupled,independent):
        keep=np.zeros(t.n,bool);keep[entry['indices']]=True
        entry['exhaustive_completion_check']=completion_check_v2(keep,all_masks,all_scores,trace_full,epsilon,predicate)
        if entry['exhaustive_completion_check']['counterexamples']:
            raise assets.AuditBlocked('K bound counterexample: '+record['id'])
    if certificate['S_status']=='point_verified' and not s_ok:
        raise assets.AuditBlocked('S point certificate violated: '+record['id'])
    if certificate['K_status']=='completion_bound_verified' and k_check['counterexamples']:
        raise assets.AuditBlocked('Fine K certificate violated: '+record['id'])
    # Exhaustive minimum removal is independent of the branch-and-bound budget.
    retained=all_masks.sum(1);flips=np.asarray([predicate.category(float(x))!=cls for x in all_scores])&(retained>0)
    removed=t.n-retained;minimum=int(removed[flips].min())if flips.any()else None
    d=np.ones(t.n,bool);d[certificate['D']]=False
    d_score=float(t.scores(d))/model.scale;d_found=bool(certificate['D_solver_result']['found'])
    d_valid=bool(d_found and d.any()and predicate.category(d_score)!=cls)
    d_min_ok=(d_valid and len(certificate['D'])==minimum)if d_found else minimum is None
    if certificate['D_status']=='minimum_cardinality_verified'and not d_min_ok:
        raise assets.AuditBlocked('D minimum certificate violated: '+record['id'])
    # Direct native replay of returned S/D is additional to the common reference.
    sd=np.zeros((2,n_total),bool)
    sd[0,t.unit_indices]=s;sd[1,t.unit_indices]=d
    sd_native=native_scores(model,adapter,e,sd)
    if abs(float(sd_native[0])-s_score)>GUARD or abs(float(sd_native[1])-d_score)>GUARD:
        raise assets.AuditBlocked('S/D native witness trace mismatch: '+record['id'])
    # Coarse K is reinterpreted only as a forced-parent condition, then tested
    # against ALL fine backgrounds, including partial activations of other parents.
    ct=adapter.extract_coarse_trace(e['coarse_evidence'],compact=True,trace_class=CountingTrace)
    coarse_cert=explain_trace(ct,epsilon=epsilon,numerical_guard=GUARD,predicate=predicate)
    coarse_K_original={int(ct.unit_indices[j])for j in coarse_cert['K']}
    forced=np.asarray([adapter.fine_to_coarse[int(j)]in coarse_K_original for j in t.unit_indices],bool)
    coarse_in_fine=completion_check_v2(forced,all_masks,all_scores,trace_full,epsilon,predicate)
    if coarse_in_fine['witness']is not None:
        wc=np.asarray(coarse_in_fine['witness']['keep_compact'],bool)
        expanded=np.zeros(n_total,bool);expanded[t.unit_indices]=wc
        actual=float(native_scores(model,adapter,e,expanded[None])[0])
        coarse_in_fine['witness']['native_score']=actual
        coarse_in_fine['witness']['native_raw_score']=actual*model.scale
        coarse_in_fine['witness']['fine_keep_full']=expanded.astype(int).tolist()
        coarse_in_fine['witness']['retained_unit_ids']=[adapter.unit_ids[i]for i in np.flatnonzero(expanded)]
        coarse_in_fine['witness']['native_trace_abs_gap']=abs(actual-coarse_in_fine['witness']['score'])
        if coarse_in_fine['witness']['native_trace_abs_gap']>GUARD:
            raise assets.AuditBlocked('Coarse-K fine witness native/trace mismatch: '+record['id'])
        coarse_in_fine['witness']['native_refutes']=bool(abs(actual-full)>epsilon or predicate.category(actual)!=predicate.category(full))
    description_masks=np.ones((4,n_total),bool)
    description_masks[1,n_total-2]=False
    description_masks[2,n_total-1]=False
    description_masks[3,n_total-2:]=False
    description_values=native_scores(model,adapter,e,description_masks)*model.scale
    description_states=dict(zip(('both','without_GA','without_GV','without_both'),map(float,description_values)))
    registry=adapter.registry(e)
    present=e['present'][0].cpu().numpy()
    kept_original_indices={int(t.unit_indices[j])for j in certificate['K']}
    coverage={}
    for m in('T','A','V'):
        rows=[r for r in registry if r['source']==m]
        total=sum(r['retained_position_count']for r in rows)
        kept=sum(r['retained_position_count']for r in rows if r['index']in kept_original_indices)
        coverage[m]={'positions_total':total,'positions_retained':kept,'fraction':float(kept/max(1,total))}
    return dict(record,units_registered=n_total,units_present=t.n,epsilon=epsilon,numerical_guard=GUARD,
        prediction_native=full*model.scale,prediction_trace=trace_full*model.scale,
        prediction_q_native=full,prediction_q_trace=trace_full,native_scale=float(model.scale),
        predicate_score=predicate.metadata(),receiver_arm=getattr(model,'arm','full'),readout_slots=adapter.slot_count,
        coarse_lift_states=256,coarse_lift_max_abs_gap=lift_gap,
        fine_native_reference_states=len(reference),fine_native_trace_max_abs_gap=gap,
        alpha=e['alpha'][0].cpu().tolist(),description_vectors_preserved=True,
        description_state_predictions_raw=description_states,
        description_GA_available=bool(e['description_available'][0,0]),description_GV_available=bool(e['description_available'][0,1]),
        source_hook_calls=e['formation_hook_calls'],unit_registry=registry,
        trace_unit_indices=t.unit_indices.tolist(),trace_unit_ids=list(t.unit_ids),
        fine_certificate=certificate,solver_query_counts=solver_queries,
        native_query_counts={'coarse_8bit_states':256,'fine_lifted_states':256,
            'shared_fine_reference':len(reference),'S_D_witnesses':2,
            'coarse_K_fine_counterexample':int(coarse_in_fine['witness']is not None),'description_state_replays':4},
        finite_check={'states':len(all_masks),'S_point_ok':bool(s_ok),'K':k_check,
            'S_native_score':float(sd_native[0]),'D_native_score':float(sd_native[1]),
            'S_native_trace_abs_gap':abs(float(sd_native[0])-s_score),
            'D_native_trace_abs_gap':abs(float(sd_native[1])-d_score),
            'D_witness_valid':d_valid,'D_solver_found':d_found,'D_exhaustive_minimum_cardinality':minimum,
            'D_solver_minimum_matches_exhaustive':bool(d_min_ok),
            'scope':'independent exhaustive float64 trace, not new solver work or directed rounding'},
        K_bound_control={'coupled':coupled,'independent_neuron':independent},
        coarse_certificate=coarse_cert,coarse_K_verified=coarse_cert['K_status']=='completion_bound_verified',
        coarse_K_in_fine_backgrounds=coarse_in_fine,
        K_retained_positions=coverage,
        K_GA_retained=bool((n_total-2)in kept_original_indices),
        K_GV_retained=bool((n_total-1)in kept_original_indices),
        methods=metrics,IG_path_intervals=int(ig_intervals),seconds=time.perf_counter()-started)


@torch.no_grad()
def run(a):
    started=time.perf_counter();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    registration=json.loads(Path(a.registration).read_text(encoding='utf8'))
    record=next((r for r in registration['jobs'] if r['job_id']==a.job_id),None)
    if record is None:raise assets.AuditBlocked('Unknown registered job_id')
    task=record['task'];model,store,collate,profile,reference,pins=load_matrix_record_v2(record,a.device,a.base_root)
    if pins['checkpoint_SHA256']!=record['complete']['checkpoint_SHA256']:raise assets.AuditBlocked('Registered checkpoint differs')
    if task['arm']!=getattr(model,'arm','full'):raise assets.AuditBlocked('Loaded receiver arm differs')
    dataset=store.dataset('valid');n=profile['VALID_N']
    if len(dataset)!=n:raise assets.AuditBlocked('Full VALID required')
    folder=Path(a.out)
    if folder.exists() and any(folder.iterdir()):raise assets.AuditBlocked('Preserve nonempty output; orchestrator must select a fresh directory')
    folder.mkdir(parents=True,exist_ok=True)
    predicate=get_predicate(task['dataset']);adapter=EvidenceAdapterV2(model,split_factor=2)
    loader=DataLoader(dataset,batch_size=4,shuffle=False,num_workers=0,collate_fn=collate)
    cached=[];offset=0;max_native_gap=0.;max_fine_gap=0.;first_normal_gap=0.
    for batch in loader:
        features={k:v for k,v in batch.items() if k not in ('y','unimodal_y','indices','ids','raw_text')}
        features=assets.move_features(features,a.device)
        e=adapter.form_evidence(features);size=len(batch['ids'])
        normal=e['original_forward_prediction'].cpu().double().numpy()
        fine=adapter.read_evidence(e)['prediction'].cpu().double().numpy()
        if offset==0:
            actual=model(features)['prediction'].cpu().double().numpy()
            first_normal_gap=float(abs(actual-normal).max()/model.scale)
            if first_normal_gap>GUARD:raise assets.AuditBlocked('Independent normal forward disagrees')
        max_fine_gap=max(max_fine_gap,float(abs(fine-normal).max()/model.scale))
        for j in range(size):
            i=offset+j
            if str(batch['ids'][j])!=reference['ids'][i]:raise assets.AuditBlocked('VALID IDs/order changed')
            max_native_gap=max(max_native_gap,abs(float(normal[j])-float(reference['prediction'][i]))/model.scale)
            metadata=dict(index=i,id=str(batch['ids'][j]),raw_text=str(batch['raw_text'][j]),target_y=float(reference['y'][i]),
                description_source='frozen independent GA/GV128 banks; raw description text not reconstructed',receiver_arm=task['arm'])
            cached.append((metadata,map_tensors(one_record(e,j,size),'cpu')))
        offset+=size
        print(json.dumps(dict(event='normal_replay_progress',job=a.job_id,rows=offset,N=n)),flush=True)
    if max(max_native_gap,max_fine_gap,first_normal_gap)>GUARD:raise assets.AuditBlocked('Normal/fine/saved prediction replay gate failed')
    gate=dict(status='passed',N=n,expected_VALID_N=n,full_VALID=True,TEST_used=False,
        max_saved_prediction_normalized_gap=max_native_gap,max_fine_all_open_normalized_gap=max_fine_gap,
        first_batch_independent_normal_forward_gap=first_normal_gap,predicate=predicate.metadata(),
        receiver_arm=task['arm'],slot_count=adapter.slot_count,encoding='one pass per record for all gate states; separate first-batch normal check')
    write(folder/'VALID_REPLAY_GATE.json',gate)
    pins.update(receiver_arm=task['arm'],dataset=task['dataset'],seed=task['seed'],registration_SHA256=sha(a.registration))
    pins['diagnosis_code_SHA256']={name:sha(ROOT/'code'/name) for name in ('registered_loader_v2.py','evidence_adapter_v2.py','diagnosis_protocol_v2.py','explain_receiver_v2.py')}
    pins['shared_legacy_code_SHA256']={name:sha(ROOT/'code'/name) for name in ('explain_complete.py','hierarchy.py','model.py','receiver_complete.py','audit_receivers.py','checkpoint_io.py','dataio.py','profile_data.py','profiles.py')}
    pins['diagnostic_core_SHA256']={name:sha(ROOT/'vendor/gscd_core'/name) for name in ('scd.py','ccd_search.py','ccd_chinese.py','sensitivity.py','certificate.py')}
    rows=[];methods=[];examples=[];predictions=[]
    with (folder/'per_example.jsonl').open('w',encoding='utf8') as stream:
        for metadata,cpu in cached:
            e=map_tensors(cpu,a.device)
            r=evaluate_case_v2(model,adapter,e,metadata,.05,20261000+metadata['index'],18,predicate)
            r['locked_saved_prediction_normalized_gap']=abs(r['prediction_native']-float(reference['prediction'][metadata['index']]))/model.scale
            stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
            rows.append(r);methods.extend(r['methods'])
            if len(examples)<5 or (r['coarse_K_in_fine_backgrounds']['counterexamples'] and len(examples)<10):examples.append(r)
            predictions.append(dict(id=r['id'],y=r['target_y'],locked_prediction=float(reference['prediction'][r['index']]),replayed_prediction=r['prediction_native'],absolute_error=abs(float(reference['prediction'][r['index']])-r['target_y'])))
            print(json.dumps(dict(event='explained',job=a.job_id,index=r['index'],id=r['id'],seconds=r['seconds'],N=n)),flush=True)
    summary,functional=summarize(rows,'existing frozen receiver; unified v2 full VALID diagnosis',pins,time.perf_counter()-started,n,n)
    summary.update(dataset=task['dataset'],seed=task['seed'],receiver_arm=task['arm'],slot_count=adapter.slot_count,
        protocol_version='source_separated_v2',predicate=predicate.metadata(),predicate_units='q=f/native_scale; class exactly matches the registered per-dataset prediction metric',VALID_replay_gate=gate)
    for name,data in [('functional_metrics.csv',functional),('functional_per_example.csv',methods),('valid_predictions.csv',predictions)]:
        with (folder/name).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
    with (folder/'cases.jsonl').open('w',encoding='utf8') as f:
        for x in examples:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
    write(folder/'summary.json',summary)
    print(json.dumps(dict(event='diagnosis_complete',job=a.job_id,N=n,status='completed')),flush=True)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',required=True);p.add_argument('--job-id',required=True)
    p.add_argument('--out',required=True);p.add_argument('--base-root',default='/root/DA_GSCE_ChineseFrontend_20261209');p.add_argument('--device',default='cuda:0');a=p.parse_args()
    try:run(a)
    except Exception as exc:
        Path(a.out).mkdir(parents=True,exist_ok=True)
        write(Path(a.out)/'FAILURE.json',dict(status='failed',error=repr(exc),training_performed=False,TEST_used=False));raise
