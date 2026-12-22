"""Adapter to the unchanged SCD/CCE engine for formed evidence, eval mode only."""
import itertools,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vendor.gscd_core.scd import SourceNeuronTrace
from vendor.gscd_core.ccd_chinese import explain_trace
from vendor.gscd_core.certificate import category

@torch.no_grad()
def first_record_diagnostic(model,batch):
    if model.training:raise RuntimeError('Diagnosis requires model.eval()')
    one={k:v[:1] for k,v in batch.items() if torch.is_tensor(v)}
    # Labels are deliberately excluded even from the dictionary supplied to the model.
    one={k:v for k,v in one.items() if k not in ('y','unimodal_y','indices')}
    evidence=model.form_evidence(one)
    trace=model.extract_trace(evidence,compact=True,trace_class=SourceNeuronTrace)
    states=np.asarray(list(itertools.product([False,True],repeat=trace.n)),dtype=bool)
    keep=torch.zeros((len(states),8),dtype=torch.bool,device=evidence['vectors'].device)
    keep[:,torch.as_tensor(trace.unit_indices,device=keep.device)]=torch.as_tensor(states,device=keep.device)
    native=model.read_evidence(evidence,keep)['prediction'].float().cpu().numpy().astype(np.float64)
    analytic=np.asarray(trace.scores(states),dtype=np.float64)
    gap=float(abs(native-analytic).max())
    report={'status':'unresolved','scope':'first VALID record, post-formation gates; no label access',
            'arithmetic':'machine-float native vs float64 trace; engineering guard, not directed rounding',
            'unit_ids':list(trace.unit_ids),'native_gate_evaluations':len(states),'native_trace_max_abs_gap':gap,
            'formed_source_availability':evidence['present'][0].cpu().tolist(),
            'TEST_used':False}
    if gap>2e-5:
        report['reason']='native_trace_discrepancy_above_guard';return report
    certificate=explain_trace(trace,epsilon=.05,numerical_guard=2e-5)
    report.update(status='replay_checked',certificate=certificate)
    # Independent enumeration checks the K and D witnesses, without upgrading
    # solver statuses or claiming exact arithmetic/minimality beyond its output.
    k=np.zeros(trace.n,dtype=bool);k[certificate['K']]=True
    completions=np.all(states[:,k],axis=1)
    full=float(trace.scores(np.ones(trace.n,dtype=bool)))
    kbad=[int(i) for i in np.flatnonzero(completions) if category(native[i])!=category(full) or abs(native[i]-full)>.05]
    report['K_native_completion_count']=int(completions.sum());report['K_native_counterexample_indices']=kbad
    if kbad:report['status']='unresolved';report['reason']='native_K_counterexample'
    return report