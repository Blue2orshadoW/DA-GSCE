"""Readout-faithful three/five-slot formed-evidence adapter.

No parameter or predictor forward method is changed. The existing source encoders
run once through the old hierarchical formation code. For plain_concat only, GA
and GV are routed into their actual separate fourth/fifth readout blocks instead
of the legacy A/V blocks. These are post-formation masks, not raw-input edits.
Python 3.8 / Torch 1.9 compatible.
"""
import numpy as np
import torch
from torch import nn
from hierarchy import HierarchicalEvidence
from model import UNIT_IDS
from vendor.gscd_core.scd import SourceNeuronTrace


class EvidenceAdapterV2(HierarchicalEvidence):
    """Same eight coarse/fourteen fine units, actual receiver readout layout."""
    def __init__(self, model, split_factor=2):
        super().__init__(model, split_factor=split_factor)
        first,act,drop,last=self._head()
        arm=getattr(model,'arm',None)
        if arm=='plain_concat':
            self.slot_names=('T','A','V','GA','GV')
            if first.in_features!=5*self.h:
                raise ValueError('plain_concat must expose its genuine five-slot head')
        else:
            self.slot_names=('T','A','V')
            if first.in_features!=3*self.h:
                raise ValueError('Unsupported receiver layout; expected the registered three-slot head')
        self.slot_count=len(self.slot_names)
        self.readout_width=first.in_features
        self.config.update(adapter='EvidenceAdapterV2',slot_names=list(self.slot_names),
            slot_count=self.slot_count,readout_input_width=self.readout_width,
            prediction_parameters_added=0,predictor_forward_changed=False,
            description_rule='plain_concat uses its unweighted projected description; native three-slot keeps formed alpha',
            native_default_reference='original receiver factual readout formula, formed with one source encoding pass')

    def _head(self):
        parts=list(self.model.blackbox)
        if len(parts)!=4:raise ValueError('One-hidden-layer registered head required')
        first,act,drop,last=parts
        if not (isinstance(first,nn.Linear) and isinstance(act,nn.ReLU) and
                isinstance(drop,nn.Dropout) and isinstance(last,nn.Linear)):
            raise ValueError('Linear/ReLU/Dropout/Linear head required')
        if last.out_features!=1 or last.in_features!=first.out_features:
            raise ValueError('Registered scalar regression readout required')
        return first,act,drop,last

    def _slot_indices(self,coarse=False):
        raw_repeats=2 if coarse else 2*self.split_factor
        indices=[m for m in range(3) for _ in range(raw_repeats)]
        indices.extend([3,4] if self.slot_count==5 else [1,2])
        return indices

    def _remap(self,evidence,coarse=False):
        e=dict(evidence)
        n=8 if coarse else self.n
        h=e['h'];weight=e['unit_weight'];present=e['present']
        if h.ndim!=3 or h.shape[1:]!=(n,self.h) or tuple(weight.shape)!=tuple(h.shape[:2]):
            raise ValueError('Formed source-unit shape differs')
        if self.slot_count==5:
            # Plain forward reads description itself, not the legacy alpha-weighted
            # source block. This distinction is essential even if alpha happens1.
            desc=e['description']
            if tuple(desc.shape)!=(len(h),2,self.h):raise ValueError('Projected descriptions differ')
            h=torch.cat((h[:,:n-2],desc),1)
            weight=torch.cat((weight[:,:n-2],torch.ones_like(weight[:,-2:])),1)
        slots=torch.tensor(self._slot_indices(coarse),device=h.device,dtype=torch.long)
        routing=torch.eye(self.slot_count,device=h.device,dtype=h.dtype)[slots]
        vectors=((h*weight[...,None])[:,:,None,:]*routing[None,:,:,None]).reshape(len(h),n,self.readout_width)
        e.update(vectors=vectors,vertices=vectors,h=h,weights=weight,unit_weight=weight,
                 present=present,readout_slot_indices=slots[None].expand(len(h),-1),
                 readout_slot_names=self.slot_names,slot_count=self.slot_count,
                 readout_input_width=self.readout_width)
        return e

    @torch.no_grad()
    def form_evidence(self,batch,force_alpha=None):
        self._eval()
        formed=super().form_evidence(batch,force_alpha=force_alpha)
        original_coarse=formed['coarse_evidence']
        if self.slot_count==5:
            original_input=torch.cat((original_coarse['source_pooled'].flatten(1),
                                      original_coarse['description'].flatten(1)),-1)
            original_logit=self.model.blackbox(original_input).squeeze(-1)+self.model.bias
            original_prediction=original_logit.tanh()*self.model.scale
        else:
            factual=self.model.read_evidence(original_coarse)
            original_input=factual['readout_input'];original_prediction=factual['prediction']
        coarse=self._remap(original_coarse,coarse=True)
        fine=self._remap(formed,coarse=False)
        coarse.update(unit_ids=UNIT_IDS,original_forward_readout_input=original_input,
                      original_forward_prediction=original_prediction)
        fine.update(coarse_evidence=coarse,original_forward_readout_input=original_input,
                    original_forward_prediction=original_prediction,
                    hierarchy_config=dict(self.config))
        return fine

    def _read(self,evidence,keep,n):
        self._eval()
        v=evidence['vectors'];present=evidence['present']
        if v.ndim!=3 or tuple(v.shape[1:])!=(n,self.readout_width):
            raise ValueError('Evidence does not match this readout layout')
        if tuple(present.shape)!=tuple(v.shape[:2]) or present.dtype!=torch.bool:
            raise ValueError('Availability mask differs')
        if not torch.isfinite(v).all():raise ValueError('Nonfinite formed evidence')
        if keep is None:current=present
        else:
            keep=torch.as_tensor(keep,device=v.device)
            if keep.ndim==1:keep=keep[None]
            if keep.ndim!=2 or keep.shape[1]!=n:raise ValueError('Gate width differs')
            if not torch.isfinite(keep).all() or not ((keep==0)|(keep==1)).all():
                raise ValueError('Masks must be binary and finite')
            if len(keep)==1 and len(v)>1:keep=keep.expand(len(v),-1)
            if len(v)==1 and len(keep)>1:
                v=v.expand(len(keep),-1,-1);present=present.expand(len(keep),-1)
            if len(keep)!=len(v):raise ValueError('Evidence/gate batch sizes differ')
            current=present & keep.bool()
        x=(v*current[...,None].to(v.dtype)).sum(1)
        logit=self.model.blackbox(x).squeeze(-1)+self.model.bias
        return dict(prediction=logit.tanh()*self.model.scale,logit=logit,
                    readout_input=x,pooled=x.reshape(len(x),self.slot_count,self.h),
                    evidence=evidence,keep=current)

    def read_evidence(self,evidence,keep=None):return self._read(evidence,keep,self.n)

    def read_coarse_evidence(self,evidence,keep=None):return self._read(evidence,keep,8)

    # Explicit alias used by some callers for the independent torch readout.
    native_coarse=read_coarse_evidence

    def _extract(self,evidence,row,compact,trace_class,n):
        self._eval()
        first,act,drop,last=self._head()
        if drop.training:raise RuntimeError('Dropout must be disabled during diagnosis')
        if not 0<=row<len(evidence['vectors']):raise IndexError('Trace row outside batch')
        if tuple(evidence['vectors'].shape[1:])!=(n,self.readout_width):raise ValueError('Trace layout differs')
        indices=np.flatnonzero(evidence['present'][row].detach().cpu().numpy()) if compact else np.arange(n)
        vectors=evidence['vectors'][row,indices].detach().cpu().numpy().astype(np.float64)
        cls=SourceNeuronTrace if trace_class is None else trace_class
        t=cls.__new__(cls)
        t.c=vectors@first.weight.detach().cpu().numpy().astype(np.float64).T
        t.b=first.bias.detach().cpu().numpy().astype(np.float64)
        t.w=last.weight.detach().cpu().numpy().astype(np.float64).ravel()
        t.o=float(last.bias.detach().cpu())+float(self.model.bias.detach().cpu())
        t.n=len(indices);t.scale=float(self.model.scale);t.unit_indices=indices
        ids=UNIT_IDS if n==8 and evidence.get('unit_ids')==UNIT_IDS else self.unit_ids
        t.unit_ids=tuple(ids[int(i)] for i in indices)
        t.slot_count=self.slot_count;t.slot_names=self.slot_names;t.readout_input_width=self.readout_width
        return t

    def extract_trace(self,evidence,row=0,compact=True,trace_class=None):
        return self._extract(evidence,row,compact,trace_class,self.n)

    def extract_coarse_trace(self,evidence,row=0,compact=True,trace_class=None):
        return self._extract(evidence,row,compact,trace_class,8)

    def registry(self,evidence,row=0):
        entries=super().registry(evidence,row=row)
        for entry,slot in zip(entries,self._slot_indices(False)):
            entry.update(readout_slot=slot,readout_slot_name=self.slot_names[slot])
        return entries

    def coarse_registry(self,evidence,row=0):
        entries=[]
        for mi,name in enumerate(('T','A','V')):
            for local in range(2):
                i=2*mi+local
                positions=torch.nonzero(evidence['segment_position_masks'][mi][row,local],as_tuple=False).flatten().cpu().tolist()
                entries.append(dict(index=i,unit_id=UNIT_IDS[i],parent_id=UNIT_IDS[i],source=name,
                    available=bool(evidence['present'][row,i]),input_positions=positions,
                    retained_position_count=len(positions),weight=float(evidence['unit_weight'][row,i].cpu()),
                    semantic_status='contextualized input-position unit; not an isolated semantic event'))
        for j,name in enumerate(('GA','GV')):
            i=6+j;entries.append(dict(index=i,unit_id=name,parent_id=name,source=name,
                available=bool(evidence['present'][row,i]),input_positions=None,
                weight=float(evidence['unit_weight'][row,i].cpu()),
                semantic_status='unchanged generated whole-description atom'))
        for entry,slot in zip(entries,self._slot_indices(True)):
            entry.update(readout_slot=slot,readout_slot_name=self.slot_names[slot])
        return entries
