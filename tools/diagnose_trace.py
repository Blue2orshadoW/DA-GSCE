"""Run accepted CCV on one user-supplied frozen trace; no labels or native model."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,choices=['CH_SIMS','CH_SIMSV2','MOSI'])
    p.add_argument('--trace',required=True);p.add_argument('--output',required=True)
    p.add_argument('--epsilon',type=float,default=.05);p.add_argument('--guard',type=float,default=2e-5)
    p.add_argument('--readout-budget',type=int,default=512);p.add_argument('--bound-budget',type=int,default=4096);a=p.parse_args()
    out=Path(a.output)
    if out.exists():raise FileExistsError('Refuse to overwrite diagnosis: '+str(out))
    import numpy as np
    # This class supplies the accepted nonlinear score and coupled-bound methods;
    # its constructor is not called because no predictor is being formed here.
    code=ROOT/'projects/DA_GSCE_CompleteModel_20261210'
    lib=ROOT/'projects/DA_GSCE_TestEvidenceClosure_20261211/diagnosis_lib'
    sys.path[:0]=[str(lib),str(code)]
    from vendor.gscd_core.scd import SourceNeuronTrace
    from diagnosis_protocol_v2 import explain_trace, get_predicate
    with np.load(a.trace,allow_pickle=False)as z:
        req={'c','b','w','o','available','scale'}
        if not req.issubset(z.files):raise ValueError('Single-case NPZ requires '+','.join(sorted(req)))
        c=np.asarray(z['c'],np.float64);b=np.asarray(z['b'],np.float64);w=np.asarray(z['w'],np.float64)
        avail=np.asarray(z['available'])
        if c.ndim!=2 or b.shape!=(c.shape[1],)or w.shape!=b.shape or avail.shape!=(c.shape[0],):raise ValueError('Expected c[units,hidden], b/w[hidden], available[units]')
        if not np.isin(avail,[0,1]).all():raise ValueError('Availability must be binary')
        avail=avail.astype(bool)
        if not avail.any():raise ValueError('At least one available evidence unit required')
        scalar=np.asarray(z['o']);scale=np.asarray(z['scale'])
        if scalar.size!=1 or scale.size!=1:raise ValueError('o and scale must be scalar')
        trace=SourceNeuronTrace.__new__(SourceNeuronTrace)
        trace.c=c[avail];trace.b=b;trace.w=w;trace.o=float(scalar.item());trace.scale=float(scale.item());trace.n=int(avail.sum())
        if not all(np.isfinite(t).all()for t in (c,b,w,scalar,scale)):raise ValueError('Nonfinite trace')
        if 'unit_ids'in z.files:
            names=np.asarray(z['unit_ids'])
            if names.shape!=avail.shape:raise ValueError('unit_ids shape mismatch')
            unit_ids=[str(v)for v in names[avail]]
        else:unit_ids=[str(v)for v in np.flatnonzero(avail)]
    result=explain_trace(trace,epsilon=a.epsilon,numerical_guard=a.guard,predicate=get_predicate(a.dataset),readout_budget=a.readout_budget,bound_budget=a.bound_budget)
    mapping=np.flatnonzero(avail).tolist()
    result.update(scope='frozen supplied numerical trace only; not independent original-head fidelity or raw-input intervention',
                  original_unit_indices=mapping,available_unit_ids=unit_ids,native_model_calls=0,labels_used=False)
    for name in ('S','K','D'):
        result[name+'_original_indices']=[mapping[k]for k in result[name]]
        result[name+'_unit_ids']=[unit_ids[k]for k in result[name]]
    def convert(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2,default=convert,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'status':'completed','output':str(out),'scope':result['scope'],'native_model_calls':0},indent=2))
if __name__=='__main__':main()
