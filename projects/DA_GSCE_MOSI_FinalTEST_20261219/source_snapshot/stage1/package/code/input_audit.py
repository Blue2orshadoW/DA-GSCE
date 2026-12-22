"""Audits permitted TRAIN/VALID inputs and label-free prediction invariance."""
import numpy as np
import torch

def base_dataset(ds):
 while hasattr(ds,'dataset'):ds=ds.dataset
 return ds

def audit_inputs(train,valid,smoke=False):
 tr=base_dataset(train);va=base_dataset(valid)
 ids=[list(map(str,ds.a['ids']))for ds in (tr,va)]
 if len(set(ids[0]))!=1284 or len(set(ids[1]))!=229:raise ValueError('Official TRAIN/VALID count mismatch')
 if set(ids[0])&set(ids[1]):raise ValueError('TRAIN/VALID segment IDs overlap')
 report=dict(TRAIN_N=1284,VALID_N=229,TRAIN_VALID_ID_disjoint=True,smoke_subset=bool(smoke),TEST_read=False,GR_used=False,output_scale=3.,loss_scale='native L1',splits={})
 for name,ds,ii in [('train',tr,ids[0]),('valid',va,ids[1])]:
  y=np.asarray(ds.a['y']).reshape(-1)
  if not np.isfinite(y).all()or np.any(abs(y)>3.000001):raise ValueError('Native label outside [-3,3]')
  report['splits'][name]=dict(N=len(y),source_videos=len(set(x.split('$_$')[0]for x in ii)),label_min=float(y.min()),label_max=float(y.max()),label_dtype=str(y.dtype),audio_shape=list(ds.a['audio'].shape),vision_shape=list(ds.a['vision'].shape),text_shape=list(ds.a['text_bert'].shape),description_available=np.asarray(ds.a['description_available']).sum(0).tolist(),all_audio_absent=int((~np.asarray(ds.a['audio_mask']).any(1)).sum()),all_visual_absent=int((~np.asarray(ds.a['vision_mask']).any(1)).sum()))
 return report

def audit_forward(model,batch):
 was=model.training;model.eval()
 with torch.no_grad():
  p=model(batch)['prediction'];other=dict(batch);other['y']=torch.flip(batch['y'],[0])+10
  if 'ids'in other:other['ids']=list(reversed(other['ids']))
  q=model(other)['prediction'];gap=float(abs(p-q).max())
  one={k:(v[:1]if torch.is_tensor(v)else v[:1]if isinstance(v,list)else v)for k,v in batch.items()}
  single_gap=float(abs(model(one)['prediction'][0]-p[0]))
 model.train(was)
 if gap!=0:raise ValueError('Prediction changed when labels/IDs changed')
 if single_gap>2e-5:raise ValueError('Batch dependence above tolerance')
 return dict(labels_and_IDs_do_not_enter_forward=True,label_ID_change_max_gap=gap,single_vs_batch_first_prediction_gap=single_gap,scale3=model.scale==3.,head_input320=model.blackbox[0].in_features==320,head_hidden77=model.blackbox[0].out_features==77)
