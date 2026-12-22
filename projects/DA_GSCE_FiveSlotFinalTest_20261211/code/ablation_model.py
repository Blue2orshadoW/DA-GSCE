"""Exact five-slot tensor model; only availability changes. No new parameters."""
import torch

def make_masked_receiver_class(parent):
 class FiveSlotNoDescription(parent):
  def __init__(self,*args,**kwargs):
   super().__init__(*args,**kwargs)
   if self.arm!='plain_concat':raise ValueError('Only five-slot plain_concat is allowed')
   self.config.update(input_variant='five_slot_without_GA_GV',same_registered_parameters=True,
    effective_description_available=[False,False],
    description_masking='before form_evidence; all description paths masked; original T/A/V unchanged',
    comparison_scope='same-five-slot training ablation; not old three-slot no_description')
  def form_evidence(self,batch,force_alpha=None):
   b=dict(batch);b['description_available']=torch.zeros_like(batch['description_available'],dtype=torch.bool)
   return super().form_evidence(b,force_alpha=force_alpha)
 return FiveSlotNoDescription
