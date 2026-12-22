"""Exact segment-to-hidden-unit contribution decomposition."""
import numpy as np

class SourceNeuronTrace:
    def __init__(self,model,out,n):
        if model.config['readout']!='blackbox':raise ValueError('Pooled ReLU MLP required')
        first,act,drop,last=list(model.blackbox)
        if type(act).__name__!='ReLU' or type(drop).__name__!='Dropout':raise ValueError('Unrecognized head')
        h=out['h'][0,:n].detach().cpu().numpy().astype(np.float64)
        weight=out['unit_weight'][0,:n].detach().cpu().numpy().astype(np.float64)
        mi=out['unit_modality'][0,:n].detach().cpu().numpy()
        vectors=np.zeros((n,3*model.h),np.float64)
        for i in range(n):vectors[i,int(mi[i])*model.h:(int(mi[i])+1)*model.h]=h[i]*weight[i]
        self.c=vectors@first.weight.detach().cpu().numpy().astype(np.float64).T
        self.b=first.bias.detach().cpu().numpy().astype(np.float64)
        self.w=last.weight.detach().cpu().numpy().astype(np.float64).ravel()
        self.o=float(last.bias.detach().cpu())+float(out['intercept'][0])
        self.n=n;self.scale=model.scale

    def logits(self,keep):
        k=np.asarray(keep,dtype=np.float64)
        return np.maximum(self.b+k@self.c,0)@self.w+self.o

    def scores(self,keep):return np.tanh(self.logits(keep))*self.scale

    def completion_interval(self,keep):
        k=np.asarray(keep,bool);fixed=self.b+self.c[k].sum(0);optional=self.c[~k]
        lo=fixed+np.minimum(optional,0).sum(0);hi=fixed+np.maximum(optional,0).sum(0)
        return self._coupled_bound(fixed,optional,lo,hi,None)

    def _output_bound(self,lo,hi):
        a=np.maximum(lo,0);b=np.maximum(hi,0);pos=np.maximum(self.w,0);neg=np.minimum(self.w,0)
        return float(self.o+pos@a+neg@b),float(self.o+pos@b+neg@a)

    def _coupled_bound(self,base,changes,lo,hi,r):
        """Source-space affine ReLU relaxation plus the neuron interval bound.

        Standard linear ReLU envelopes are summed BEFORE extremizing source
        variables. This preserves cancellations shared by hidden neurons.
        For D, exactly-r extremization is used; for K, binary box extrema.
        """
        iblo,ibhi=self._output_bound(lo,hi)
        active=lo>=0;uncertain=(lo<0)&(hi>0)
        chord=np.zeros_like(lo);shift=np.zeros_like(lo);chord[active]=1.
        chord[uncertain]=hi[uncertain]/(hi[uncertain]-lo[uncertain])
        shift[uncertain]=-lo[uncertain]*chord[uncertain]
        bestlo,besthi=iblo,ibhi
        for mode in ('adaptive','zero','one'):
            lower=active.astype(float)
            lower[uncertain]=(hi[uncertain]>=-lo[uncertain]).astype(float) if mode=='adaptive' else (1. if mode=='one' else 0.)
            lw=np.where(self.w>=0,lower,chord)*self.w
            uw=np.where(self.w>=0,chord,lower)*self.w
            lc=self.o+float(base@lw+(np.minimum(self.w,0)*shift).sum())
            uc=self.o+float(base@uw+(np.maximum(self.w,0)*shift).sum())
            sl=changes@lw;su=changes@uw
            if r is None:
                lb=lc+np.minimum(sl,0).sum();ub=uc+np.maximum(su,0).sum()
            elif r==0:lb,ub=lc,uc
            else:lb=lc+np.sort(sl)[:r].sum();ub=uc+np.sort(su)[-r:].sum()
            bestlo=max(bestlo,float(lb));besthi=min(besthi,float(ub))
        return bestlo,besthi

    def removal_cardinality_interval(self,chosen,remaining,r):
        # For exactly r more removals, bound every hidden preactivation using
        # source-wise sums, preserving all within-source feature correlations.
        base=self.b+self.c.sum(0)-self.c[chosen].sum(0)
        changes=-self.c[remaining]
        if r:
            ordered=np.sort(changes,axis=0)
            lo=base+ordered[:r].sum(0);hi=base+ordered[-r:].sum(0)
        else:lo=hi=base
        return self._coupled_bound(base,changes,lo,hi,r)

    def source_ig(self):
        """Exact integrated gradients along the shared zero-to-full source gate.

        Each neuron's affine preactivation crosses zero at most once on that
        path. This yields exact latent-score completeness, not score Shapley.
        """
        slope=self.c.sum(0);a=self.b;b=a+slope
        occupancy=np.zeros_like(a)
        constant=np.abs(slope)<1e-14;occupancy[constant]=(a[constant]>0)
        crossing=np.clip(-a[~constant]/slope[~constant],0,1)
        occupancy[~constant]=np.where(slope[~constant]>0,1-crossing,crossing)
        per_neuron=self.c*(self.w*occupancy)[None,:]
        phi=per_neuron.sum(1)
        return phi,per_neuron,occupancy

    def score_ig(self):
        """Exact source-gate IG through ReLU AND final tanh, in score units."""
        slope=self.c.sum(0);valid=np.abs(slope)>1e-14
        crossings=-self.b[valid]/slope[valid]
        cuts=np.unique(np.r_[0.,crossings[(crossings>0)&(crossings<1)],1.])
        phi=np.zeros(self.n)
        for left,right in zip(cuts[:-1],cuts[1:]):
            active=(self.b+(left+right)*.5*slope)>0
            slopes=self.c@(self.w*active)
            total=float(slopes.sum())
            zl=float(np.maximum(self.b+left*slope,0)@self.w+self.o)
            zr=float(np.maximum(self.b+right*slope,0)@self.w+self.o)
            integral=(np.tanh(zr)-np.tanh(zl))/total if abs(total)>1e-12 else (right-left)*(1-np.tanh(zl)**2)
            phi+=slopes*integral*self.scale
        return phi,len(cuts)-1

