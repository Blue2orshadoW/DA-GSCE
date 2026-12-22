# -*- coding: utf-8 -*-
"""SourceContextGSCE: contextual source encoders and fixed formed-evidence gates.
Python3.8/Torch1.9 compatible. BERT injection is explicitly for mechanism testing.
No downloads or dataset access. Masks use True=valid. Labels/IDs are never read.
"""
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import BertModel

SOURCE_ORDER=("T","A","V","GA","GV")
UNIT_IDS=("T0","T1","A0","A1","V0","V1","GA","GV")

class SourceContextTrace:
    def logits(self,keep):
        k=np.asarray(keep,dtype=np.float64)
        if k.shape[-1]!=self.n:raise ValueError("Trace gate width differs")
        return np.maximum(self.b+k@self.c,0.)@self.w+self.o
    def scores(self,keep):return np.tanh(self.logits(keep))*self.scale
    def as_dict(self):
        return {k:getattr(self,k)for k in("c","b","w","o","n","scale","unit_indices","unit_ids")}

def _mask(value,shape,name,device):
    if tuple(value.shape)!=tuple(shape):raise ValueError(name+" shape differs")
    if value.device!=device:raise ValueError(name+" device differs")
    if value.dtype!=torch.bool:
        if not torch.isfinite(value).all()or not ((value==0)|(value==1)).all():
            raise ValueError(name+" must be binary and finite")
    return value.bool()

def _finite_valid(x,valid,name):
    if not torch.is_floating_point(x):raise ValueError(name+" must be floating point")
    if valid.any()and not torch.isfinite(x[valid]).all():
        raise ValueError(name+" has nonfinite values at a valid position")
    return torch.where(valid[...,None],x,torch.zeros_like(x))

def two_segment_pool(hidden,valid):
    """Split valid chronological ranks; length weights restore full-source mean."""
    b,length,h=hidden.shape;counts=valid.long().sum(-1);split=torch.div(counts+1,2,rounding_mode="floor")
    ranks=valid.long().cumsum(-1)-1
    units=torch.stack((valid&(ranks<split[:,None]),valid&(ranks>=split[:,None])),1)
    n=units.long().sum(-1)
    values=torch.where(units[...,None],hidden[:,None],torch.zeros_like(hidden[:,None])).sum(2)/n.clamp_min(1).to(hidden.dtype)[...,None]
    weights=n.to(hidden.dtype)/counts.clamp_min(1).to(hidden.dtype)[:,None]
    return values,weights,n>0,units

class SourceContextGSCE(nn.Module):
    def __init__(self,bert_dir=None,bert_trainable="last4",fusion="global",bert=None,
                 audio_dim=25,vision_dim=177,hidden=64,use_av_transformer=True,
                 gradient_checkpointing=False):
        super().__init__()
        if bert_trainable not in("frozen","last4"):raise ValueError("Unknown BERT scope")
        if fusion not in("global","attention"):raise ValueError("Unknown fusion mode")
        if hidden!=64:raise ValueError("This fixed prototype uses hidden64")
        if min(audio_dim,vision_dim)<1:raise ValueError("Invalid source dimension")
        injected=bert is not None
        loading_audit={"scope":"explicit injected BERT for mechanism QA", "pretrained_loading_performed":False}
        if bert is None:
            if bert_dir is None or not Path(bert_dir).is_dir():
                raise FileNotFoundError("A real local Chinese BertModel directory is required")
            bert,info=BertModel.from_pretrained(str(bert_dir),local_files_only=True,output_loading_info=True)
            def is_pooler(name):
                name=str(name)
                return (name[5:]if name.startswith("bert.")else name).startswith("pooler.")
            active_missing=[k for k in info.get("missing_keys",[])if not is_pooler(k)]
            mismatch=[k for k in info.get("mismatched_keys",[])if not is_pooler(k[0]if isinstance(k,(tuple,list))else k)]
            if active_missing or mismatch or info.get("error_msgs",[]):
                raise ValueError("Incomplete or incompatible active BERT backbone: "+str({"missing":active_missing,"mismatched":mismatch,"errors":info.get("error_msgs",[])}))
            loading_audit=dict(scope="strict local pretrained BertModel",pretrained_loading_performed=True,local_files_only=True,
                missing_keys=info.get("missing_keys",[]),unexpected_keys=info.get("unexpected_keys",[]),
                mismatched_keys=info.get("mismatched_keys",[]),error_msgs=info.get("error_msgs",[]),active_missing=active_missing,active_mismatched=mismatch)
        if not hasattr(bert,"encoder")or not hasattr(bert.encoder,"layer"):
            raise TypeError("Expected a genuine BertModel-compatible encoder")
        nonfinite=[name for name,p in bert.named_parameters()if not torch.isfinite(p.detach()).all()]
        if nonfinite:raise ValueError("Nonfinite BERT parameters: "+str(nonfinite))
        loading_audit["all_parameter_tensors_finite"]=True
        loading_audit["parameter_tensors_checked"]=sum(1 for _ in bert.parameters())
        self.bert=bert;self.h=hidden;self.scale=1.
        self.audio_dim=int(audio_dim);self.vision_dim=int(vision_dim)
        self.fusion=fusion;self.bert_trainable=bert_trainable
        self.use_av_transformer=bool(use_av_transformer)
        self.gradient_checkpointing=bool(gradient_checkpointing and bert_trainable=="last4")
        width=int(bert.config.hidden_size)
        self.text_project=nn.Sequential(nn.Linear(width,hidden),nn.GELU())
        self.audio_project=nn.Sequential(nn.Linear(audio_dim,hidden),nn.GELU())
        self.vision_project=nn.Sequential(nn.Linear(vision_dim,hidden),nn.GELU())
        self.audio_context=self._context(hidden)if use_av_transformer else nn.Identity()
        self.vision_context=self._context(hidden)if use_av_transformer else nn.Identity()
        self.register_buffer("av_frequency",torch.exp(torch.arange(0,hidden,2,dtype=torch.float32)*(-math.log(10000.)/hidden)))
        self.description_project=nn.ModuleList([nn.Sequential(nn.LayerNorm(128),nn.Linear(128,hidden),nn.GELU())for _ in range(2)])
        self.blackbox=nn.Sequential(nn.Linear(3*hidden,128),nn.ReLU(),nn.Dropout(.15),nn.Linear(128,1))
        self.bias=nn.Parameter(torch.zeros(()))
        # Identical registered modules and initialization in ALL formal arms.
        self.global_acceptance_logits=nn.Parameter(torch.zeros(2))
        self.attention_queries=nn.ModuleList([nn.Linear(2*hidden,hidden,bias=False)for _ in range(2)])
        self.attention_keys=nn.ModuleList([nn.Linear(hidden,hidden,bias=False)for _ in range(2)])
        self.attention_bias=nn.Parameter(torch.zeros(2))
        for query in self.attention_queries:nn.init.zeros_(query.weight)
        self.register_buffer("unit_sources",torch.tensor([0,0,1,1,2,2,1,2],dtype=torch.long))
        self.register_buffer("source_slots",torch.eye(3)[self.unit_sources])
        self.config=dict(model="SourceContextGSCE",bert_dir=str(bert_dir)if bert_dir is not None else None,
            bert_injected=injected,bert_config=bert.config.to_dict(),bert_loading_audit=loading_audit,
            bert_hidden_size=width,bert_layers=len(bert.encoder.layer),
            bert_trainable=bert_trainable,gradient_checkpointing=self.gradient_checkpointing,
            frozen_BERT_prefix_eval=True,audio_dim=self.audio_dim,vision_dim=self.vision_dim,
            hidden=hidden,head_hidden=128,readout="blackbox",scale=1.,fusion=fusion,
            use_av_transformer=bool(use_av_transformer),av_transformer_layers=1 if use_av_transformer else 0,
            av_transformer_heads=4,av_transformer_FF=128,av_transformer_dropout=.1,
            av_position_encoding="fixed sinusoidal actual sequence indices, only with AV context; masked padding0",
            head_dropout=.15,description_width=128,raw_units=6,unit_ids=list(UNIT_IDS),GR_used=False,
            unit_rule="first ceil(n_valid/2) valid positions then remaining positions; empty half absent",
            text_unit_mask="text_content_mask preferred, compatible text_evidence_mask alias; fallback attention_mask",
            attention_gate="sigmoid(query([pooledT,pooledSource]) dot key(description)/sqrt64 + bias)",
            attention_initialization="zero query, ordinary key, zero bias; initial alpha0.5",
            intervention="binary masks on formed weighted evidence; no encoding or gate recomputation",
            input_values="finite A/V at valid positions; external TRAIN-only normalization",
            semantic_guarantee="source use under declared masks, not physical truth or reliability")
        self._configure_trainability();self._input_grad_handle=None
        if self.gradient_checkpointing:
            if not hasattr(self.bert,"gradient_checkpointing_enable"):
                raise RuntimeError("This BertModel has no gradient-checkpointing API")
            self.bert.gradient_checkpointing_enable()
            def input_grad_hook(module,inputs,output):
                if self.training and torch.is_grad_enabled():output.requires_grad_(True)
            self._input_grad_handle=self.bert.get_input_embeddings().register_forward_hook(input_grad_hook)
        elif hasattr(self.bert,"gradient_checkpointing_disable"):
            self.bert.gradient_checkpointing_disable()
        self.train(True)

    @staticmethod
    def _context(hidden):
        layer=nn.TransformerEncoderLayer(hidden,nhead=4,dim_feedforward=128,dropout=.1,activation="gelu",batch_first=True)
        return nn.TransformerEncoder(layer,num_layers=1)

    def _configure_trainability(self):
        for p in self.bert.parameters():p.requires_grad_(False)
        layers=list(self.bert.encoder.layer)
        self.last_trainable_layers=min(4,len(layers))if self.bert_trainable=="last4"else 0
        if self.last_trainable_layers:
            for layer in layers[-self.last_trainable_layers:]:
                for p in layer.parameters():p.requires_grad_(True)
        self.global_acceptance_logits.requires_grad_(self.fusion=="global")
        self.attention_bias.requires_grad_(self.fusion=="attention")
        for module in list(self.attention_queries)+list(self.attention_keys):
            for p in module.parameters():p.requires_grad_(self.fusion=="attention")

    def train(self,mode=True):
        super().train(mode)
        if self.bert_trainable=="frozen":self.bert.eval()
        else:
            self.bert.embeddings.eval()
            layers=list(self.bert.encoder.layer)
            for layer in layers[:-self.last_trainable_layers]:layer.eval()
            if getattr(self.bert,"pooler",None)is not None:self.bert.pooler.eval()
        return self

    def _text(self,batch):
        ids=batch["text_ids"];mask=batch["attention_mask"]
        if ids.ndim!=2:raise ValueError("text_ids must be[B,L]")
        if ids.dtype not in(torch.int64,torch.int32):raise ValueError("text_ids must be integer")
        valid=_mask(mask,ids.shape,"attention_mask",ids.device)
        if "text_content_mask"in batch and "text_evidence_mask"in batch:
            if not torch.equal(batch["text_content_mask"].bool(),batch["text_evidence_mask"].bool()):raise ValueError("Conflicting text content/evidence masks")
        content=batch.get("text_content_mask",batch.get("text_evidence_mask",valid))
        evidence_valid=_mask(content,ids.shape,"text_content_mask",ids.device)&valid
        tt=batch.get("token_type_ids",torch.zeros_like(ids))
        if tt.shape!=ids.shape:raise ValueError("token_type_ids shape differs")
        if tt.dtype not in(torch.int64,torch.int32):raise ValueError("token_type_ids must be integer")
        if ids.shape[1]==0:return self.text_project[0].weight.new_zeros((len(ids),0,self.h)),evidence_valid
        vocab=int(self.bert.config.vocab_size);types=int(getattr(self.bert.config,"type_vocab_size",2))
        if valid.any()and ((ids[valid]<0)|(ids[valid]>=vocab)).any():raise ValueError("Valid token ID outside BERT vocabulary")
        if valid.any()and ((tt[valid]<0)|(tt[valid]>=types)).any():raise ValueError("Valid token type outside BERT vocabulary")
        safe_ids=torch.where(valid,ids,torch.zeros_like(ids)).long()
        safe_types=torch.where(valid,tt,torch.zeros_like(tt)).long()
        safe_mask=valid.clone();empty=~safe_mask.any(-1);safe_mask[empty,0]=True
        encoded=self.bert(input_ids=safe_ids,attention_mask=safe_mask.long(),token_type_ids=safe_types,return_dict=True).last_hidden_state
        projected=self.text_project(encoded)
        return torch.where(evidence_valid[...,None],projected,torch.zeros_like(projected)),evidence_valid

    def _av(self,value,mask,name):
        dim=self.audio_dim if name=="audio"else self.vision_dim
        if value.ndim!=3 or value.shape[-1]!=dim:raise ValueError(name+" must be[B,L,D]")
        valid=_mask(mask,value.shape[:2],name+"_mask",value.device)
        projected=getattr(self,name+"_project")(_finite_valid(value,valid,name))
        projected=torch.where(valid[...,None],projected,torch.zeros_like(projected))
        if self.use_av_transformer and value.shape[1]>0:
            position=torch.arange(value.shape[1],device=projected.device,dtype=torch.float32)[:,None]
            angle=position*self.av_frequency.float()[None,:]
            pe=projected.new_zeros((value.shape[1],self.h))
            pe[:,0::2]=angle.sin().to(projected.dtype);pe[:,1::2]=angle.cos().to(projected.dtype)
            projected=torch.where(valid[...,None],projected+pe[None],torch.zeros_like(projected))
            safe=valid.clone();empty=~safe.any(-1);safe[empty,0]=True
            projected=getattr(self,name+"_context")(projected,src_key_padding_mask=~safe)
            projected=torch.where(valid[...,None],projected,torch.zeros_like(projected))
        return projected,valid

    def _alpha(self,pooled,description,available,force_alpha):
        if force_alpha is not None:
            force=torch.as_tensor(force_alpha,dtype=pooled.dtype,device=pooled.device)
            if force.ndim==0:force=force.expand(len(pooled),2)
            elif force.shape==(2,):force=force[None].expand(len(pooled),-1)
            elif tuple(force.shape)!=(len(pooled),2):raise ValueError("force_alpha needs scalar,[2],or[B,2]")
            if not torch.isfinite(force).all()or not((force>=0)&(force<=1)).all():raise ValueError("force_alpha must lie in[0,1]")
            unmasked=force
        elif self.fusion=="global":
            unmasked=self.global_acceptance_logits.sigmoid()[None].expand(len(pooled),-1)
        else:
            gates=[]
            for j in range(2):
                query=self.attention_queries[j](torch.cat((pooled[:,0],pooled[:,j+1]),-1))
                key=self.attention_keys[j](description[:,j])
                gates.append(((query*key).sum(-1)/math.sqrt(self.h)+self.attention_bias[j]).sigmoid())
            unmasked=torch.stack(gates,1)
        return unmasked*available.to(unmasked.dtype),unmasked

    def form_evidence(self,batch,force_alpha=None):
        # Read input fields explicitly: labels and IDs never enter prediction.
        text,tm=self._text(batch)
        audio,am=self._av(batch["audio"],batch["audio_mask"],"audio")
        vision,vm=self._av(batch["vision"],batch["vision_mask"],"vision")
        if not(len(text)==len(audio)==len(vision)):raise ValueError("Source batch sizes differ")
        pools=[two_segment_pool(z,v)for z,v in((text,tm),(audio,am),(vision,vm))]
        h=torch.cat([p[0]for p in pools],1);weights=torch.cat([p[1]for p in pools],1)
        present=torch.cat([p[2]for p in pools],1)
        pooled=torch.stack([(p[0]*p[1][...,None]).sum(1)for p in pools],1)
        d=batch["description"]
        if tuple(d.shape)!=(len(h),2,128):raise ValueError("Independent GA/GV must be[B,2,128]")
        avail=_mask(batch["description_available"],(len(h),2),"description_available",d.device)
        if d.device!=h.device:raise ValueError("Description device differs")
        clean=_finite_valid(d,avail,"description")
        desc=torch.stack([self.description_project[j](clean[:,j])for j in range(2)],1)
        desc=torch.where(avail[...,None],desc,torch.zeros_like(desc))
        alpha,alpha_raw=self._alpha(pooled,desc,avail,force_alpha)
        h=torch.cat((h,desc*alpha[...,None]),1)
        weights=torch.cat((weights,torch.ones_like(alpha)),1);present=torch.cat((present,avail),1)
        vectors=((h*weights[...,None])[:,:,None,:]*self.source_slots[None,:,:,None]).reshape(len(h),8,3*self.h)
        return dict(vectors=vectors,h=h,unit_weight=weights,weights=weights,present=present,
            unit_modality=self.unit_sources[None].expand(len(h),-1),unit_source=self.unit_sources[None].expand(len(h),-1),
            unit_ids=UNIT_IDS,alpha=alpha,alpha_raw=alpha_raw,description=desc,description_available=avail,
            source_pooled=pooled,source_position_masks=(tm,am,vm),segment_position_masks=tuple(p[3]for p in pools))

    def read_evidence(self,evidence,keep=None):
        vectors=evidence["vectors"];present=evidence["present"]
        if vectors.ndim!=3 or tuple(vectors.shape[1:])!=(8,3*self.h):raise ValueError("Evidence shape differs")
        if keep is None:keep=present
        else:
            keep=torch.as_tensor(keep,device=vectors.device)
            if keep.ndim==1:keep=keep[None]
            if keep.ndim!=2 or keep.shape[1]!=8:raise ValueError("Gate width must be8")
            if len(keep)==1 and len(vectors)>1:keep=keep.expand(len(vectors),-1)
            if len(vectors)==1 and len(keep)>1:vectors=vectors.expand(len(keep),-1,-1);present=present.expand(len(keep),-1)
            if len(keep)!=len(vectors):raise ValueError("Evidence/gate batches differ")
            keep=_mask(keep,present.shape,"keep",vectors.device)
        current=present&keep.bool()
        formed_sum=(vectors*current[...,None].to(vectors.dtype)).sum(1)
        logit=self.blackbox(formed_sum).squeeze(-1)+self.bias
        def widen(t):return t.expand((len(logit),)+tuple(t.shape[1:]))if len(t)==1 and len(logit)>1 else t
        return dict(prediction=logit.tanh()*self.scale,logit=logit,alpha=widen(evidence["alpha"]),
            readout_input=formed_sum,pooled=formed_sum.reshape(len(logit),3,self.h),evidence=evidence,keep=current,
            source_pooled=widen(evidence["source_pooled"]),h=widen(evidence["h"]),
            unit_weight=widen(evidence["unit_weight"])*current.to(logit.dtype),
            unit_modality=widen(evidence["unit_modality"]),present=current,intercept=self.bias.expand(len(logit)))

    def forward(self,batch,keep=None,force_alpha=None):
        return self.read_evidence(self.form_evidence(batch,force_alpha=force_alpha),keep)

    def extract_trace(self,evidence,row=0,compact=False,trace_class=None):
        """trace_class=unchanged SourceNeuronTrace gives its original CCE bound methods."""
        if self.training or any(isinstance(module,nn.Dropout)and module.training for module in self.blackbox):
            raise RuntimeError("Exact trace extraction requires eval-mode readout; training Dropout is stochastic")
        if not 0<=row<len(evidence["vectors"]):raise IndexError("Trace row outside batch")
        slots=np.flatnonzero(evidence["present"][row].detach().cpu().numpy())if compact else np.arange(8)
        vectors=evidence["vectors"][row,slots].detach().cpu().numpy().astype(np.float64)
        first,act,drop,last=list(self.blackbox)
        if not isinstance(act,nn.ReLU)or not isinstance(drop,nn.Dropout):raise RuntimeError("Readout contract changed")
        cls=SourceContextTrace if trace_class is None else trace_class;t=cls.__new__(cls)
        t.c=vectors@first.weight.detach().cpu().numpy().astype(np.float64).T
        t.b=first.bias.detach().cpu().numpy().astype(np.float64)
        t.w=last.weight.detach().cpu().numpy().astype(np.float64).ravel()
        t.o=float(last.bias.detach().cpu())+float(self.bias.detach().cpu())
        t.n=len(slots);t.scale=self.scale;t.unit_indices=slots;t.unit_ids=tuple(UNIT_IDS[i]for i in slots)
        return t

    def parameter_report(self):
        return dict(registered=sum(p.numel()for p in self.parameters()),trainable=sum(p.numel()for p in self.parameters()if p.requires_grad),
            BERT_registered=sum(p.numel()for p in self.bert.parameters()),BERT_trainable=sum(p.numel()for p in self.bert.parameters()if p.requires_grad),
            BERT_actual_trainable_layers=self.last_trainable_layers,fusion=self.fusion,bert_trainable=self.bert_trainable,
            gradient_checkpointing=self.gradient_checkpointing,bert_injected=self.config["bert_injected"])




