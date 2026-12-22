"""Isolated changes to the final five-slot receiver, not the historical three-slot model."""
import torch
from torch import nn
from common import ROOT
from receiver_complete import CompleteReceiver
class PositionedIdentity(nn.Module):
 def forward(self,x,src_key_padding_mask=None):return x
class SupplementReceiver(CompleteReceiver):
 def __init__(self,bert_dir,dataset,arm='baseline',actual_head_width=77,bert=None):
  if arm not in ('baseline','no_local_AV_identity','linear_readout'):raise ValueError('Unknown arm')
  # Construct exactly the accepted final receiver first, preserving shared initialization.
  super().__init__(bert_dir,dataset,'plain_concat',head_width=128,bert=bert,gradient_checkpointing=True)
  self.experiment_arm=arm
  if actual_head_width!=77:
   self.blackbox=nn.Sequential(nn.Linear(320,actual_head_width),nn.ReLU(),nn.Dropout(.15),nn.Linear(actual_head_width,1))
  if arm=='no_local_AV_identity':
   # Keep use_av_transformer=True so _av still adds the original sinusoidal positions.
   self.audio_context=PositionedIdentity();self.vision_context=PositionedIdentity()
  if arm=='linear_readout':
   # Same two affine layers, parameters and dropout; remove only the parameter-free ReLU.
   self.blackbox[1]=nn.Identity()
  self.config.update(experiment_arm=arm,actual_head_width=int(actual_head_width),head_width=int(actual_head_width),head_hidden=int(actual_head_width),av_transformer_layers_active=0 if arm=='no_local_AV_identity' else 1,av_transformer_layers=0 if arm=='no_local_AV_identity' else 1,AV_position_encoding_kept=True,AV_context_operator='positioned_identity' if arm=='no_local_AV_identity' else 'TransformerEncoder',readout_activation='identity' if arm=='linear_readout' else 'ReLU',
    ablation_definition={'baseline':'accepted final five-slot architecture',
      'no_local_AV_identity':'remove AV self-attention/FFN/norm, retain projections and sinusoidal positions',
      'linear_readout':'same two affine layers and dropout; ReLU replaced by identity (affine before final tanh)'}[arm])
  self.train(True)
