"""Finite, preregistered ablations around the accepted B predictor.
The complete model uses global description weights. No failed dynamic gate is promoted.
"""
import torch
from torch import nn
from model import SourceContextGSCE
from profiles import get_profile
ARMS=('full','frozen_text','no_description','no_av_context','plain_concat','no_T','no_A_GA','no_V_GV','no_GA','no_GV')

def input_ablation(batch,arm):
    if arm in ('full','frozen_text','no_av_context','plain_concat'):return batch
    b=dict(batch)
    for source,trigger in [('text','no_T'),('audio','no_A_GA'),('vision','no_V_GV')]:
        if arm!=trigger:continue
        if source=='text':
            b['attention_mask']=torch.zeros_like(batch['attention_mask'])
            for key in ('text_content_mask','text_evidence_mask'):
                if key in b:b[key]=torch.zeros_like(batch[key])
        else:b[source+'_mask']=torch.zeros_like(batch[source+'_mask'])
    if arm in ('no_description','no_A_GA','no_V_GV','no_GA','no_GV'):
        b['description_available']=batch['description_available'].clone()
        if arm=='no_description':b['description_available'][:]=False
        elif arm in ('no_A_GA','no_GA'):b['description_available'][:,0]=False
        else:b['description_available'][:,1]=False
    return b

class CompleteReceiver(SourceContextGSCE):
    def __init__(self,bert_dir,dataset='CH_SIMSV2',arm='full',head_width=128,bert=None,gradient_checkpointing=True):
        if arm not in ARMS:raise ValueError('Unknown ablation arm '+str(arm))
        p=get_profile(dataset);mode='frozen'if arm in ('frozen_text','no_T')else'last4'
        # Always create common modules first: same seed gives identical encoder tensors.
        super().__init__(bert_dir=bert_dir,bert_trainable=mode,fusion='global',bert=bert,
            audio_dim=p['audio_dim'],vision_dim=p['vision_dim'],use_av_transformer=True,
            gradient_checkpointing=gradient_checkpointing)
        self.arm=arm;self.scale=float(p['scale'])
        self.config.update(dataset=p['dataset'],scale=self.scale,ablation_arm=arm,
            head_width=int(head_width),complete_model='DA-GSCE: DAF + hierarchical SCD + CCE',
            source_absence_interpretation='declared encoded-input channel intervention, not absence of all semantic information about the modality',
            generated_text_conditions='upstream generator context not independently pinned; GA/GV identity retained, no pure-source semantic claim')
        if head_width!=128:
            self.blackbox=nn.Sequential(nn.Linear(192,head_width),nn.ReLU(),nn.Dropout(.15),nn.Linear(head_width,1))
        if arm=='no_av_context':
            self.use_av_transformer=False;self.config['use_av_transformer']=False
            self.config['av_transformer_layers_active']=0
            for module in (self.audio_context,self.vision_context):
                for v in module.parameters():v.requires_grad_(False)
        if arm=='no_description':
            for v in self.description_project.parameters():v.requires_grad_(False)
            self.global_acceptance_logits.requires_grad_(False)
        if arm=='no_T':
            for v in self.text_project.parameters():v.requires_grad_(False)
        for channel,label in [('audio','no_A_GA'),('vision','no_V_GV')]:
            if arm==label:
                for module in (getattr(self,channel+'_project'),getattr(self,channel+'_context')):
                    for v in module.parameters():v.requires_grad_(False)
        for j,names in [(0,('no_A_GA','no_GA')),(1,('no_V_GV','no_GV'))]:
            if arm in names:
                for v in self.description_project[j].parameters():v.requires_grad_(False)
        if arm=='plain_concat':
            if head_width!=128:raise ValueError('Plain control has a preregistered width77, not a tunable sensitivity arm')
            # 320*77+77+77+1=24795 vs native 24833 head parameters: 38 fewer.
            self.blackbox=nn.Sequential(nn.Linear(320,77),nn.ReLU(),nn.Dropout(.15),nn.Linear(77,1))
            self.global_acceptance_logits.requires_grad_(False)
            self.config.update(readout='plain_concat_predictive_control',head_width=77,
                plain_inputs='T/A/V pooled64 each and the same independent GA/GV projected64 each; original available descriptions fully exposed',
                head_parameter_matching='native24833 vs plain24795, approximate matching not exact')
        self.train(True)

    def form_evidence(self,batch,force_alpha=None):
        b=input_ablation(batch,self.arm)
        if self.arm=='plain_concat':force_alpha=[1.,1.]
        return super().form_evidence(b,force_alpha=force_alpha)

    def forward(self,batch,keep=None,force_alpha=None):
        if self.arm!='plain_concat':return super().forward(batch,keep=keep,force_alpha=force_alpha)
        if keep is not None:raise ValueError('Plain five-slot control does not use the native three-slot diagnostic adapter')
        e=self.form_evidence(batch);x=torch.cat([e['source_pooled'].flatten(1),e['description'].flatten(1)],-1)
        score=(self.blackbox(x).squeeze(-1)+self.bias).tanh()*self.scale
        return {'prediction':score,'alpha':e['alpha'],'evidence':e,'source_pooled':e['source_pooled']}

def make_receiver(bert_dir,dataset,arm,head_width=128,bert=None):
    return CompleteReceiver(bert_dir,dataset,arm,head_width,bert=bert,gradient_checkpointing=True)

@torch.no_grad()
def coarse_diagnostic(model,batch):
    if model.arm=='plain_concat':return {'status':'not_applicable_predictive_control','reason':'different five-slot head; no certificate transfer'}
    from vendor.gscd_core.scd import SourceNeuronTrace
    from vendor.gscd_core.ccd_chinese import explain_trace
    from diagnostic import first_record_diagnostic
    if model.scale==1.:return first_record_diagnostic(model,batch)
    # The same original predicate is evaluated on q=f/scale, never raw MOSI score.
    import itertools,numpy as np
    one={k:v[:1]for k,v in batch.items()if torch.is_tensor(v)and k not in ('y','unimodal_y','indices')}
    e=model.form_evidence(one);t=model.extract_trace(e,compact=True,trace_class=SourceNeuronTrace);scale=t.scale;t.scale=1.
    states=np.asarray(list(itertools.product([False,True],repeat=t.n)),bool)
    keep=torch.zeros((len(states),8),dtype=torch.bool,device=e['vectors'].device)
    keep[:,torch.tensor(t.unit_indices,device=keep.device)]=torch.tensor(states,device=keep.device)
    native=model.read_evidence(e,keep)['prediction'].cpu().double().numpy()/scale;gap=float(abs(native-t.scores(states)).max())
    if gap>2e-5:return {'status':'unresolved','native_trace_normalized_gap':gap}
    return {'status':'replay_checked','normalization_scale':scale,'native_trace_normalized_gap':gap,
        'certificate':explain_trace(t,epsilon=.05,numerical_guard=2e-5),'scope':'first VALID formed-evidence query only','TEST_used':False}