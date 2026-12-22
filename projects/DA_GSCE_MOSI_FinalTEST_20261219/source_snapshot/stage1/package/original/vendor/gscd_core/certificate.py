import numpy as np

def category(v,scale=1.):
    return -1 if v<=-.1*scale else (0 if v<=.1*scale else 1)

def certificate_accepts(bounds,factual,epsilon,scale,guard=2e-5):
    lo,hi=np.tanh(bounds)*scale
    lo-=guard;hi+=guard
    return bool(lo>=factual-epsilon and hi<=factual+epsilon and
                category(lo,scale)==category(factual,scale)==category(hi,scale))

