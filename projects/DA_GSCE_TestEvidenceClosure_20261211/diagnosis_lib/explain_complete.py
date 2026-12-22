# -*- coding: utf-8 -*-
"""Frozen B, full VALID hierarchical SCD/CCE evaluation; no fitting or TEST.

Default: all 647 accepted VALID records, 14 fine formed-evidence units.
--mechanism-qa uses real cached rows + RANDOM tiny BERT, never research metrics.
"""
import argparse, csv, itertools, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
from hierarchy import HierarchicalEvidence
import audit_receivers as assets
from vendor.gscd_core.scd import SourceNeuronTrace
from vendor.gscd_core.ccd_chinese import explain_trace
from vendor.gscd_core.certificate import category,certificate_accepts
GUARD=2e-5

class CountingTrace(SourceNeuronTrace):
    def reset(self):self.counts={'score_states':0,'score_calls':0,'completion_bounds':0,'removal_bounds':0}
    def scores(self,keep):
        if not hasattr(self,'counts'):self.reset()
        k=np.asarray(keep);self.counts['score_states']+=1 if k.ndim==1 else len(k)
        self.counts['score_calls']+=1
        return super().scores(keep)
    def completion_interval(self,keep):
        if not hasattr(self,'counts'):self.reset()
        self.counts['completion_bounds']+=1
        return super().completion_interval(keep)
    def removal_cardinality_interval(self,*args):
        if not hasattr(self,'counts'):self.reset()
        self.counts['removal_bounds']+=1
        return super().removal_cardinality_interval(*args)

def one_record(value,row,batch_n):
    if isinstance(value,torch.Tensor):return value[row:row+1] if value.ndim and len(value)==batch_n else value
    if isinstance(value,dict):return {k:one_record(v,row,batch_n)for k,v in value.items()}
    if isinstance(value,tuple):return tuple(one_record(v,row,batch_n)for v in value)
    return value

def states(n):
    codes=np.arange(1<<n,dtype=np.uint32)
    return ((codes[:,None]>>np.arange(n-1,-1,-1,dtype=np.uint32)[None,:])&1).astype(bool)

def trace_scores(t,masks,chunk=2048):
    values=np.concatenate([t.scores(masks[i:i+chunk])for i in range(0,len(masks),chunk)])
    if not np.isfinite(values).all():raise assets.AuditBlocked('Nonfinite exhaustive trace scores')
    return values

def native_scores(model,adapter,e,masks,coarse=False,chunk=512):
    out=[]
    with torch.no_grad():
        for i in range(0,len(masks),chunk):
            keep=torch.as_tensor(masks[i:i+chunk],device=e['vectors'].device)
            p=model.read_evidence(e,keep)if coarse else adapter.read_evidence(e,keep)
            out.append(p['prediction'].float().cpu().numpy().astype(np.float64))
    values=np.concatenate(out)/float(model.scale)
    if not np.isfinite(values).all():raise assets.AuditBlocked('Nonfinite independent native scores')
    return values

def independent_interval(t,keep):
    keep=np.asarray(keep,bool);base=t.b+t.c[keep].sum(0);c=t.c[~keep]
    return t._output_bound(base+np.minimum(c,0).sum(0),base+np.maximum(c,0).sum(0))

def greedy_K(t,epsilon,kind):
    factual=float(t.scores(np.ones(t.n,bool)))
    order=np.argsort(abs(factual-t.scores(~np.eye(t.n,dtype=bool))),kind='stable')
    k=np.ones(t.n,bool);queries=0;changed=True
    bound=t.completion_interval if kind=='coupled' else lambda z:independent_interval(t,z)
    while changed:
        changed=False
        for j in order:
            if not k[j]:continue
            candidate=k.copy();candidate[j]=False;queries+=1
            if certificate_accepts(bound(candidate),factual,epsilon,t.scale,guard=GUARD):
                k=candidate;changed=True
    interval=np.tanh(bound(k))*t.scale;queries+=1
    return {'indices':np.flatnonzero(k).tolist(),'size':int(k.sum()),'fraction':float(k.mean()),
        'score_interval':[float(x)for x in interval],'completion_bound_queries':queries,
        'order':'same frozen full-minus-single-deletion absolute score order',
        'minimum_cardinality_claim':False}

def completion_check(keep,masks,scores,factual,epsilon):
    take=np.all(masks[:,keep],axis=1) if np.any(keep) else np.ones(len(masks),bool)
    current=scores[take]
    bad=(abs(current-factual)>epsilon)|np.asarray([category(float(x))!=category(factual)for x in current])
    ix=np.flatnonzero(take);witness=None
    if bad.any():
        j=int(ix[np.flatnonzero(bad)[0]])
        witness={'keep_compact':masks[j].astype(int).tolist(),'score':float(scores[j]),
                 'class':category(float(scores[j])),'score_change':float(scores[j]-factual)}
    return {'completion_count':int(take.sum()),'counterexamples':int(bad.sum()),'witness':witness,
            'actual_score_interval':[float(current.min()),float(current.max())]}

def evaluate_case(model,adapter,e,record,epsilon,row_seed,max_units):
    started=time.perf_counter();n_total=adapter.n
    # Original coarse masks are all checked, including masks of absent units.
    coarse_masks=states(8)
    coarse_native=native_scores(model,adapter,e['coarse_evidence'],coarse_masks,coarse=True)
    lifted=adapter.lift_coarse_mask(torch.from_numpy(coarse_masks)).numpy()
    fine_lifted=native_scores(model,adapter,e,lifted)
    lift_gap=float(abs(coarse_native-fine_lifted).max())
    if lift_gap>GUARD:raise assets.AuditBlocked('coarse/fine native mismatch for '+record['id'])
    t=adapter.extract_trace(e,compact=True,trace_class=CountingTrace)
    t.scale=1. # q=f/native_scale; original model weights/output scale stay unchanged.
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
    scd=np.asarray(t.scores(compact),np.float64)
    if not np.isfinite(scd).all():raise assets.AuditBlocked('Nonfinite SCD score for '+record['id'])
    gap=float(abs(native-scd).max())
    if gap>GUARD:raise assets.AuditBlocked('fine native/trace mismatch for '+record['id'])
    full=float(coarse_native[-1]);empty=float(coarse_native[0])
    def native_lookup(mask):
        indices=np.flatnonzero(np.all(reference==mask,axis=1))
        if not len(indices):raise RuntimeError('Missing native reference mask')
        return float(native[int(indices[0])])
    delta=np.array([full-native_lookup(single[j])for j in range(t.n)])
    ig,ig_intervals=t.score_ig()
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
    t.reset();certificate=explain_trace(t,epsilon=epsilon,numerical_guard=GUARD)
    solver_queries=dict(t.counts)
    coupled=greedy_K(t,epsilon,'coupled');independent=greedy_K(t,epsilon,'independent')
    all_masks=states(t.n);all_scores=trace_scores(t,all_masks)
    trace_full=float(all_scores[-1]);cls=category(trace_full)
    s=np.zeros(t.n,bool);s[certificate['S']]=True
    s_score=float(t.scores(s));s_ok=category(s_score)==cls and abs(s_score-trace_full)<=epsilon
    k=np.zeros(t.n,bool);k[certificate['K']]=True
    k_check=completion_check(k,all_masks,all_scores,trace_full,epsilon)
    for entry in(coupled,independent):
        keep=np.zeros(t.n,bool);keep[entry['indices']]=True
        entry['exhaustive_completion_check']=completion_check(keep,all_masks,all_scores,trace_full,epsilon)
        if entry['exhaustive_completion_check']['counterexamples']:
            raise assets.AuditBlocked('K bound counterexample: '+record['id'])
    if certificate['S_status']=='point_verified' and not s_ok:
        raise assets.AuditBlocked('S point certificate violated: '+record['id'])
    if certificate['K_status']=='completion_bound_verified' and k_check['counterexamples']:
        raise assets.AuditBlocked('Fine K certificate violated: '+record['id'])
    # Exhaustive minimum removal is independent of the branch-and-bound budget.
    retained=all_masks.sum(1);flips=np.asarray([category(float(x))!=cls for x in all_scores])&(retained>0)
    removed=t.n-retained;minimum=int(removed[flips].min())if flips.any()else None
    d=np.ones(t.n,bool);d[certificate['D']]=False
    d_score=float(t.scores(d));d_found=bool(certificate['D_solver_result']['found'])
    d_valid=bool(d_found and d.any()and category(d_score)!=cls)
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
    ct=model.extract_trace(e['coarse_evidence'],compact=True,trace_class=SourceNeuronTrace)
    ct.scale=1.
    coarse_cert=explain_trace(ct,epsilon=epsilon,numerical_guard=GUARD)
    coarse_K_original={int(ct.unit_indices[j])for j in coarse_cert['K']}
    forced=np.asarray([adapter.fine_to_coarse[int(j)]in coarse_K_original for j in t.unit_indices],bool)
    coarse_in_fine=completion_check(forced,all_masks,all_scores,trace_full,epsilon)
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
        coarse_in_fine['witness']['native_refutes']=bool(abs(actual-full)>epsilon or category(actual)!=category(full))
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
        predicate_score='q=prediction/native_scale; class boundaries minus0.1/plus0.1, epsilon in q units',
        coarse_lift_states=256,coarse_lift_max_abs_gap=lift_gap,
        fine_native_reference_states=len(reference),fine_native_trace_max_abs_gap=gap,
        alpha=e['alpha'][0].cpu().tolist(),description_vectors_preserved=True,
        source_hook_calls=e['formation_hook_calls'],unit_registry=registry,
        trace_unit_indices=t.unit_indices.tolist(),trace_unit_ids=list(t.unit_ids),
        fine_certificate=certificate,solver_query_counts=solver_queries,
        native_query_counts={'coarse_8bit_states':256,'fine_lifted_states':256,
            'shared_fine_reference':len(reference),'S_D_witnesses':2,
            'coarse_K_fine_counterexample':int(coarse_in_fine['witness']is not None)},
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

def summarize(rows,scope,pins,seconds,requested_n,expected_n):
    methods=[]
    for name in('SCD','LOO_additive','score_IG_additive'):
        selected=[m for r in rows for m in r['methods']if m['method']==name]
        n=sum(m['native_states']for m in selected)
        methods.append({'method':name,'examples':len(rows),'native_states':n,
            'score_MAE':sum(m['sum_abs_error']for m in selected)/n,
            'max_abs_error':max(m['max_abs_error']for m in selected),
            'native_raw_score_MAE':sum(m['sum_abs_error']for m in selected)/n*rows[0]['native_scale'],
            'native_scale':rows[0]['native_scale'],'error_units':'normalized q; raw metric separate',
            'reference':'identical independent native state library; additive methods do not claim certification'})
    result={'status':'completed','scope':scope,'N':len(rows),'requested_N':requested_n,
        'expected_VALID_N':expected_n,'full_VALID':len(rows)==expected_n and not pins['model_is_random_tiny'],
        'full_VALID_647':len(rows)==647 and expected_n==647 and not pins['model_is_random_tiny'],
        'native_scale':rows[0]['native_scale'],'predicate_units':'q=f/native_scale, class thresholds plus/minus0.1',
        'training_performed':False,'TEST_used':False,'epsilon':rows[0]['epsilon'],'numerical_guard':GUARD,
        'coarse_mask_checks':sum(r['coarse_lift_states']for r in rows),
        'max_coarse_lift_gap':max(r['coarse_lift_max_abs_gap']for r in rows),
        'native_fine_states':sum(r['fine_native_reference_states']for r in rows),
        'all_native_queries_including_separate_QA':sum(sum(r['native_query_counts'].values())for r in rows),
        'exhaustive_trace_states':sum(r['finite_check']['states']for r in rows),
        'max_fine_native_trace_gap':max(r['fine_native_trace_max_abs_gap']for r in rows),
        'fine_S_point_ok':sum(r['finite_check']['S_point_ok']for r in rows),
        'fine_K_all_completion_counterexamples':sum(r['finite_check']['K']['counterexamples']for r in rows),
        'coarse_K_verified_count':sum(r['coarse_K_verified']for r in rows),
        'coarse_K_with_fine_counterexample':sum(r['coarse_K_verified']and r['coarse_K_in_fine_backgrounds']['counterexamples']>0 for r in rows),
        'coarse_K_native_refuted':sum(r['coarse_K_verified']and bool((r['coarse_K_in_fine_backgrounds']['witness']or{}).get('native_refutes'))for r in rows),
        'D_solver_minimum_exhaustive_match':sum(r['finite_check']['D_solver_minimum_matches_exhaustive']for r in rows),
        'coupled_K_mean_fraction':float(np.mean([r['K_bound_control']['coupled']['fraction']for r in rows])),
        'independent_K_mean_fraction':float(np.mean([r['K_bound_control']['independent_neuron']['fraction']for r in rows])),
        'functional_metrics':methods,'pins':pins,'seconds':seconds,
        'query_accounting':'solver counts, 256 coarse lift checks, native reference queries and exhaustive verification are separate; no equal-budget ranking claim',
        'description_text':'not reconstructed from 128-d vectors; GA/GV origin recorded without invented wording'}
    for key in('S_status','K_status','D_status'):
        result[key+'_counts']={v:sum(r['fine_certificate'][key]==v for r in rows)
                              for v in sorted({r['fine_certificate'][key]for r in rows})}
    return result,methods

def map_tensors(value,device):
    if isinstance(value,torch.Tensor):return value.detach().to(device)
    if isinstance(value,dict):return {k:map_tensors(v,device)for k,v in value.items()}
    if isinstance(value,tuple):return tuple(map_tensors(v,device)for v in value)
    return value

def csv_full_reference(path,expected_n):
    with Path(path).open('r',encoding='utf-8-sig',newline='')as f:rows=list(csv.DictReader(f))
    ids=[r['id']for r in rows]
    if len(rows)!=expected_n or len(set(ids))!=expected_n:raise assets.AuditBlocked('Wrong full VALID reference count/IDs')
    y=np.asarray([float(r['y'])for r in rows]);p=np.asarray([float(r['prediction'])for r in rows])
    if not np.isfinite(y).all()or not np.isfinite(p).all():raise assets.AuditBlocked('Nonfinite VALID CSV')
    return {'ids':ids,'y':y,'prediction':p,'SHA256':assets.sha256(path)}

def load_complete_run(folder,device):
    from profiles import get_profile
    from profile_data import prepare_profile_data,collate_batch
    from receiver_complete import make_receiver
    from checkpoint_io import restore_checkpoint
    folder=Path(folder).resolve()
    for name in('best.pt','protocol.json','complete.json','valid_predictions.csv'):
        if not(folder/name).is_file():raise assets.AuditBlocked('Completed run artifact missing: '+str(folder/name))
    protocol=assets.read_json(folder/'protocol.json');complete=assets.read_json(folder/'complete.json')
    if protocol.get('arm')!='full' or complete.get('arm')!='full':
        raise assets.AuditBlocked('--run-dir currently permits the full three-slot receiver only')
    profile=get_profile(protocol['dataset']);n=profile['VALID_N']
    if complete.get('status')!='completed' or complete.get('TEST_used')is not False or protocol.get('TEST_used')is not False:
        raise assets.AuditBlocked('Formal completed TRAIN/VALID run required')
    if protocol.get('smoke')or protocol.get('numeric_precision')!='FP32' or protocol.get('TF32_enabled')is not False:
        raise assets.AuditBlocked('Only accepted full FP32 TF32-off runs can be evaluated')
    if(protocol.get('train_N'),protocol.get('valid_N'))!=(profile['TRAIN_N'],n):
        raise assets.AuditBlocked('Run/profile counts differ')
    if protocol.get('model_config',{}).get('bert_injected'):
        raise assets.AuditBlocked('Random/tiny injected encoder is not a formal model')
    names={Path(k).name for k in protocol['code_SHA256']}
    required={'model.py','train_complete.py','receiver_complete.py','profile_data.py','profiles.py','dataio.py'}
    if 'checkpoint_storage'in protocol:required.add('checkpoint_io.py')
    if not required.issubset(names):raise assets.AuditBlocked('Run lacks its actual complete-model source provenance')
    for name,expected in protocol['code_SHA256'].items():
        source=ROOT/'code'/Path(name).name
        if not source.is_file()or assets.sha256(source)!=expected:
            raise assets.AuditBlocked('Training source snapshot changed: '+str(source))
    cp_path=folder/'best.pt';cp_sha=assets.sha256(cp_path)
    if cp_sha!=complete.get('checkpoint_SHA256'):raise assets.AuditBlocked('Run checkpoint SHA differs')
    import dataio
    bert=dataio.resolve_path(protocol['bert'],'directory')
    for rel,h in protocol['pretrained_bert_files_SHA256'].items():
        if not(bert/rel).is_file()or assets.sha256(bert/rel)!=h:raise assets.AuditBlocked('Pretrained BERT asset differs: '+rel)
    if not protocol['pretrained_bert_files_SHA256']:raise assets.AuditBlocked('No pretrained BERT resource registry')
    store=prepare_profile_data(protocol['dataset'],protocol['data'],protocol['descriptions'],protocol['cache'])
    manifest_sha=assets.sha256(store.path/'manifest.json')
    if manifest_sha!=protocol['data_manifest_SHA256']:raise assets.AuditBlocked('Run cache manifest differs')
    cp=torch.load(cp_path,map_location='cpu')
    if cp.get('checkpoint_format')is not None:
        storage=protocol.get('checkpoint_storage',{})
        if storage.get('helper_SHA256')!=assets.sha256(ROOT/'code/checkpoint_io.py')or 'checkpoint_io.py'not in names:
            raise assets.AuditBlocked('Checkpoint storage helper SHA is not registered/matched')
        if storage.get('format')!=cp['checkpoint_format']:
            raise assets.AuditBlocked('Checkpoint format differs from training protocol')
        if storage.get('frozen_bert_registry')!=cp.get('frozen_bert_registry'):
            raise assets.AuditBlocked('Checkpoint omission registry differs from training protocol')
    if cp.get('arm')!='full'or cp.get('seed')!=protocol['seed']or cp.get('epoch')!=complete.get('selected_epoch'):
        raise assets.AuditBlocked('Checkpoint identity differs from run')
    for key in('dataset','arm','seed','head_width','initial_state_SHA256','data_manifest_SHA256','code_SHA256','checkpoint_storage'):
        if cp['config'].get(key)!=protocol.get(key):raise assets.AuditBlocked('Checkpoint protocol field differs: '+key)
    if not all(not torch.is_floating_point(v)or bool(torch.isfinite(v).all())for v in cp['state'].values()):
        raise assets.AuditBlocked('Nonfinite checkpoint tensors')
    model=make_receiver(str(bert),protocol['dataset'],'full',head_width=int(protocol['head_width']))
    checkpoint_restore=restore_checkpoint(model,cp,bert_dir=str(bert))
    if complete.get('full_state_SHA256')is not None and complete['full_state_SHA256']!=checkpoint_restore['full_state_SHA256']:
        raise assets.AuditBlocked('Reconstructed full state differs from complete marker')
    model.requires_grad_(False);model.eval().to(device)
    ref=csv_full_reference(folder/'valid_predictions.csv',n);valid=store.dataset('valid')
    if valid.ids.astype(str).tolist()!=ref['ids']or not np.array_equal(np.asarray(valid.y).reshape(-1).astype(np.float64),ref['y']):
        raise assets.AuditBlocked('Run VALID IDs/labels do not match its registered cache')
    mae=float(abs(ref['y']-ref['prediction']).mean())
    if abs(mae-complete['VALID']['MAE'])>1e-12:raise assets.AuditBlocked('Saved VALID MAE differs from complete marker')
    corr=float(np.corrcoef(ref['y'],ref['prediction'])[0,1])if np.std(ref['y'])>0 and np.std(ref['prediction'])>0 else None
    recorded=complete['VALID']['Corr']
    if not((corr is None and recorded is None)or(corr is not None and recorded is not None and abs(corr-recorded)<=1e-12)):
        raise assets.AuditBlocked('Saved VALID Corr differs from complete marker')
    return model,store,collate_batch,profile,ref,{'checkpoint_SHA256':cp_sha,'run_protocol_SHA256':assets.sha256(folder/'protocol.json'),
        'cache_manifest_SHA256':manifest_sha,'saved_VALID_CSV_SHA256':ref['SHA256'],
        'training_code_SHA256':protocol['code_SHA256'],'checkpoint_restore':checkpoint_restore,
        'model_is_random_tiny':False,'run_dir':str(folder)}

@torch.no_grad()
def run(a):
    started=time.perf_counter();torch.set_num_threads(a.cpu_threads)
    if a.batch_size<1 or (a.limit is not None and a.limit<1):raise ValueError('Positive batch size and limit required')
    if not 1<=a.max_exhaustive_units<=20:raise ValueError('Explicit exhaustive cap must be1..20; default14unit domain fits18')
    if a.epsilon<=2*GUARD:raise ValueError('epsilon must exceed twice the numerical guard')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.mechanism_qa:
        from transformers import BertConfig,BertModel
        from profiles import get_profile
        import dataio
        from profile_data import ProfileStore,collate_batch
        if not a.qa_cache_dir:raise assets.AuditBlocked('--mechanism-qa requires --qa-cache-dir')
        profile=get_profile(a.qa_dataset)
        store=dataio.PreparedData(a.qa_cache_dir)if profile['dataset']=='CH_SIMSV2'else ProfileStore(a.qa_cache_dir,profile)
        pins={k.replace(chr(92),'/'):v for k,v in store.manifest['cache_files_SHA256'].items()}
        for name in('audio','vision','audio_mask','vision_mask','text_bert','description','description_available','ids','raw_text'):
            rel='valid/'+name+'.npy'
            if assets.sha256(Path(a.qa_cache_dir)/rel)!=pins[rel]:raise assets.AuditBlocked('QA input SHA differs: '+rel)
        from receiver_complete import make_receiver
        torch.manual_seed(2026)
        tiny=BertModel(BertConfig(vocab_size=profile['bert_vocab_size'],hidden_size=32,num_hidden_layers=2,
            num_attention_heads=4,intermediate_size=64,max_position_embeddings=512))
        model=make_receiver(None,profile['dataset'],'full',bert=tiny).eval().to(a.device)
        scope='real cached VALID inputs + RANDOM tiny BERT mechanism QA; not model performance'
        count=min(a.limit or 2,profile['VALID_N']);ref=None
        source_pins={'cache_manifest_SHA256':assets.sha256(Path(a.qa_cache_dir)/'manifest.json'),
                     'model_is_random_tiny':True,'dataset':profile['dataset']}
    elif a.run_dir:
        model,store,collate_batch,profile,ref,source_pins=load_complete_run(a.run_dir,a.device)
        scope='completed full receiver exploratory VALID';count=a.limit or profile['VALID_N']
    else:
        from profiles import get_profile
        ctx=assets.load_locked_context(a.base_root,check_cache=True)
        model=assets.load_locked_model(ctx,'tuned_global',a.device);store=ctx['store']
        collate_batch=ctx['dataio'].collate_batch;profile=get_profile('CH_SIMSV2')
        scope='locked pretrained B exploratory VALID';count=a.limit or 647
        ref=ctx['references']['tuned_global']
        source_pins={'checkpoint_SHA256':assets.sha256(ctx['checkpoints']['tuned_global']),
                     'cache_manifest_SHA256':ctx['cache_manifest_SHA256'],
                     'FINAL_STATUS_SHA256':ctx['final_SHA256'],
                     'saved_VALID_CSV_SHA256':ref['SHA256'],'model_is_random_tiny':False}
    if not 1<=count<=profile['VALID_N']:raise ValueError('--limit outside full profile VALID count')
    dataset=store.dataset('valid')
    if len(dataset)!=profile['VALID_N']:raise assets.AuditBlocked('VALID profile count differs')
    loader=DataLoader(Subset(dataset,list(range(count))),batch_size=a.batch_size,shuffle=False,
        num_workers=0,collate_fn=collate_batch)
    adapter=HierarchicalEvidence(model,a.split_factor);rows=[];all_metrics=[]
    # Cache only the small formed evidence on CPU. This permits a complete
    # saved-prediction replay gate before any certificate, without encoding twice.
    cached=[];offset=0;max_saved_gap=0.;max_fine_gap=0.
    for batch in loader:
        e=adapter.form_evidence(assets.move_features(batch,a.device));current=len(batch['ids'])
        raw=model.read_evidence(e['coarse_evidence'])['prediction'].cpu().double().numpy()
        fine=adapter.read_evidence(e)['prediction'].cpu().double().numpy()
        max_fine_gap=max(max_fine_gap,float(abs(raw-fine).max()/model.scale))
        if max_fine_gap>GUARD:raise assets.AuditBlocked('All-open fine/native mismatch before certificate generation')
        for j in range(current):
            k=offset+j
            if ref is not None:
                if str(batch['ids'][j])!=ref['ids'][k]:raise assets.AuditBlocked('VALID replay ID/order differs')
                gap=abs(float(raw[j])-float(ref['prediction'][k]))/model.scale
                max_saved_gap=max(max_saved_gap,gap)
                if gap>GUARD:raise assets.AuditBlocked('VALID saved-prediction mismatch before certificate generation')
            metadata={'index':k,'id':str(batch['ids'][j]),'raw_text':str(batch['raw_text'][j]),
                'description_source':'independent existing GA/GV128 frozen encodings; raw description strings unavailable here'}
            cached.append((metadata,map_tensors(one_record(e,j,current),'cpu')))
        offset+=current
    gate={'status':'passed','N':count,'expected_VALID_N':profile['VALID_N'],
        'full_VALID':count==profile['VALID_N']and not a.mechanism_qa,'mechanism_qa':a.mechanism_qa,
        'max_saved_prediction_normalized_gap':max_saved_gap if ref is not None else None,
        'max_fine_all_open_normalized_gap':max_fine_gap,'native_scale':model.scale,
        'encoder_passes_per_record':1,'TEST_used':False}
    assets.write_json(out/'VALID_REPLAY_GATE.json',gate)
    examples=[]
    with(out/'per_example.jsonl').open('w',encoding='utf8')as stream:
        for metadata,e_cpu in cached:
            e=map_tensors(e_cpu,a.device)
            row=evaluate_case(model,adapter,e,metadata,a.epsilon,20261000+metadata['index'],a.max_exhaustive_units)
            if ref is not None:row['locked_saved_prediction_normalized_gap']=abs(row['prediction_native']-float(ref['prediction'][metadata['index']]))/model.scale
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
            rows.append(row);all_metrics.extend(row['methods'])
            if len(examples)<5 or(row['coarse_K_in_fine_backgrounds']['counterexamples']and len(examples)<10):examples.append(row)
            print(json.dumps({'event':'explained','index':metadata['index'],'id':metadata['id'],
                'units':row['units_present'],'native_states':row['fine_native_reference_states'],
                'fine_trace_states':row['finite_check']['states'],'coarse_K_refuted_in_fine':
                row['coarse_K_in_fine_backgrounds']['counterexamples']>0,'seconds':row['seconds']}),flush=True)
    source_pins.update({p.name:assets.sha256(p)for p in(Path(__file__),Path(__file__).with_name('hierarchy.py'))})
    source_pins['diagnostic_core']={name:assets.sha256(ROOT/'vendor/gscd_core'/name)for name in
        ('scd.py','ccd_search.py','ccd_chinese.py','sensitivity.py','certificate.py')}
    summary,methods=summarize(rows,scope,source_pins,time.perf_counter()-started,count,profile['VALID_N'])
    summary['VALID_replay_gate']=gate;summary['dataset']=profile['dataset']
    for filename,items in(('functional_metrics.csv',methods),('functional_per_example.csv',all_metrics)):
        with(out/filename).open('w',encoding='utf8',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
    assets.write_json(out/'summary.json',summary)
    assets.write_json(out/'example_records.json',examples)
    with(out/'cases.jsonl').open('w',encoding='utf8')as f:
        for row in examples:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'event':'explanations_complete','N':len(rows),'status':summary['status'],
        'full_VALID':summary['full_VALID'],'full_VALID_647':summary['full_VALID_647'],
        'summary':str(out/'summary.json')}),flush=True)
    return summary

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-root',default='/root/DA_GSCE_ChineseFrontend_20261209')
    p.add_argument('--run-dir',help='Completed train_complete full-arm seed directory; overrides --base-root')
    p.add_argument('--out',required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--batch-size',type=int,default=4);p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--split-factor',type=int,choices=(1,2,4),default=2)
    p.add_argument('--epsilon',type=float,default=.05);p.add_argument('--limit',type=int)
    p.add_argument('--max-exhaustive-units',type=int,default=18)
    p.add_argument('--mechanism-qa',action='store_true');p.add_argument('--qa-cache-dir')
    p.add_argument('--qa-dataset',choices=('CH_SIMS','CH_SIMSV2','MOSI'),default='CH_SIMSV2')
    return p

if __name__=='__main__':
    a=parser().parse_args()
    try:run(a)
    except Exception as exc:
        Path(a.out).mkdir(parents=True,exist_ok=True)
        assets.write_json(Path(a.out)/'FAILURE.json',{'status':'blocked'if isinstance(exc,assets.AuditBlocked)else'failed',
            'error':type(exc).__name__+': '+str(exc),'TEST_used':False,'training_performed':False})
        raise
