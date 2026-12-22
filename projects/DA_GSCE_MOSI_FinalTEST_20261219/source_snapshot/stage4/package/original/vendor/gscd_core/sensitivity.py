import numpy as np

def sensitivity(trace,readout_budget=512,bound_budget=4096):
    from .ccd_chinese import category
    import time
    t0=time.perf_counter();n=trace.n;ones=np.ones(n,bool);factual=float(trace.scores(ones));cls=category(factual)
    cutlo=np.arctanh(-.1);cuthi=np.arctanh(.1)
    counts=dict(readouts=0,bound_evaluations=0,pruned_subtrees=0);values={};inc=None;incscore=None;stopped=False;closed=0
    def observe(chosen):
        nonlocal inc,incscore,stopped
        code=tuple(sorted(chosen))
        if code not in values:
            if counts['readouts']>=readout_budget:stopped=True;return None
            keep=ones.copy();keep[list(code)]=False
            values[code]=float(trace.scores(keep));counts['readouts']+=1
        val=values[code]
        if category(val)!=cls and len(code)<n and (inc is None or len(code)<len(inc)):
            inc=code;incscore=val
        return val
    # Static LOO ranking gives a cheap incumbent; every readout is paid.
    effects=[]
    for j in range(n):
        val=observe([j]);effects.append(0 if val is None else factual-val)
    if inc is None:
        for direction in ((1,) if cls>0 else ((-1,) if cls<0 else (1,-1))):
            chosen=[]
            for j in sorted(range(n),key=lambda j:-direction*effects[j]):
                if len(chosen)>=n-1:break
                chosen.append(j);val=observe(chosen)
                if stopped or (val is not None and category(val)!=cls):break
    def dfs(chosen,remaining,k):
        nonlocal stopped
        r=k-len(chosen)
        if r==0:observe(chosen);return
        if len(remaining)<r:return
        if counts['bound_evaluations']>=bound_budget:stopped=True;return
        counts['bound_evaluations']+=1
        lo,hi=trace.removal_cardinality_interval(chosen,remaining,r)
        possible=hi>cutlo-2e-7 if cls<0 else (lo<=cuthi+2e-7 if cls>0 else (lo<=cutlo+2e-7 or hi>cuthi-2e-7))
        if not possible:counts['pruned_subtrees']+=1;return
        if r==len(remaining):observe(chosen+remaining);return
        j=remaining[0];rest=remaining[1:]
        dfs(chosen+[j],rest,k)
        if stopped or (inc is not None and len(inc)==k):return
        dfs(chosen,rest,k)
    order=sorted(range(n),key=lambda j:-abs(effects[j]))
    for k in range(1,n):
        if inc is not None and k>=len(inc):break
        dfs([],order,k)
        if stopped or (inc is not None and len(inc)==k):break
        closed=k
    return dict(removed=list(inc or []),after=incscore,found=inc is not None,
        minimum_cardinality_proved=inc is not None and len(inc)==closed+1,
        cardinality_lower_bound=closed+1,cardinality_upper_bound=None if inc is None else len(inc),
        budget_exhausted=stopped,counts=counts,seconds=time.perf_counter()-t0,
        readout_budget=readout_budget,bound_budget=bound_budget)

