import numpy as np
from .sensitivity import sensitivity
from .certificate import category,certificate_accepts

def solve_sets(t,eps=.05):
    one=np.ones(t.n,bool);f=float(t.scores(one));cls=category(f)
    vals=t.scores(np.eye(t.n,dtype=bool)==False)
    order=np.argsort(abs(f-vals),kind='stable');s=one.copy();k=one.copy()
    changed=True
    while changed:
        changed=False
        for j in order:
            if not s[j]:continue
            c=s.copy();c[j]=False;v=float(t.scores(c))
            if abs(v-f)<=eps and category(v)==cls:s=c;changed=True
    changed=True
    while changed:
        changed=False
        for j in order:
            if not k[j]:continue
            c=k.copy();c[j]=False
            if certificate_accepts(t.completion_interval(c),f,eps,t.scale):k=c;changed=True
    d=sensitivity(t)
    dm=np.zeros(t.n,bool);dm[d['removed']]=True
    return dict(S=s,K=k,D=dm,S_score=float(t.scores(s)),K_score=float(t.scores(k)),D_result=d,full=f)

