"""One frozen checkpoint: exact VALID replay, then label-free full TEST forward."""
from pathlib import Path
import sys,json,csv,hashlib,argparse,time,os,traceback
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def csvwrite(p,rs):
 with Path(p).open('w',encoding='utf-8',newline='')as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def event(n,**kw):print(json.dumps(dict(event=n,**kw),ensure_ascii=False),flush=True)
def main(a):
 reg=read(ROOT/'FINAL_TEST_REGISTRATION.json');rh=sha(ROOT/'FINAL_TEST_REGISTRATION.json')
 j=next(j for j in reg['jobs']if j['preset']==a.preset and j['seed']==a.seed)
 out=ROOT/'runs'/(a.preset+'_seed'+str(a.seed));out.mkdir(parents=True,exist_ok=True)
 if(out/'INFERENCE_COMPLETE.json').is_file():
  old=read(out/'INFERENCE_COMPLETE.json')
  assert old['registration_SHA256']==rh and old['predictions_SHA256']==sha(out/'predictions.csv')
  event('inference_reused',preset=a.preset,seed=a.seed);return
 assert not(out/'predictions.csv').exists(),'Preserve partial prediction file; inspect before resuming'
 for path,h in reg['source_files_SHA256'].items():assert sha(path)==h,'Source drift '+path
 for path,h in reg['asset_files_SHA256'].items():assert sha(path)==h,'Asset drift '+path
 assert sha(j['local_checkpoint'])==j['checkpoint_SHA256']
 assert sha(j['config'])==j['config_SHA256']and sha(j['complete'])==j['complete_SHA256']
 package=Path(j['package']);sys.path.insert(0,str(package/'code'))
 from common import runtime,seed
 import torch,numpy as np
 from torch.utils.data import DataLoader
 from receiver_complete import CompleteReceiver
 from modality_model import make_modality_receiver_class
 from checkpoint_io import restore_checkpoint,state_sha
 from data_cache import CachedDataset,collate_batch
 from final_input import InferenceFeatures,full_valid_transform_check
 runtime(4);assert torch.__version__.startswith('2.8.')and torch.cuda.is_available()
 cfg=read(j['config']);seed(a.seed);start=time.perf_counter()
 cls=make_modality_receiver_class(CompleteReceiver)
 model=cls(reg['assets']['bert'],dataset='MOSI',arm='plain_concat',head_width=128,modality_variant='all_sources',gradient_checkpointing=True).to('cuda:0')
 model.blackbox[2].p=cfg['dropout']
 if a.preset=='last12_blocks':
  from last12_scope_policy import apply_last12_blocks
  scope=apply_last12_blocks(model)
 else:scope=dict(trainable_encoder_blocks=4,embeddings_frozen_eval=True,pooler_frozen_eval=True)
 assert state_sha(model.state_dict())==j['initial_state_SHA256'],'Initial state drift'
 cp=restore_checkpoint(model,j['local_checkpoint'],bert_dir=reg['assets']['bert'])
 assert cp['full_state_SHA256']==j['full_state_SHA256'],'Restored weights differ'
 before=state_sha(model.state_dict());model.eval()
 for p in model.parameters():p.requires_grad_(False)
 assert not any(p.requires_grad for p in model.parameters())
 allowed=('text_ids','attention_mask','token_type_ids','text_content_mask','audio','audio_mask','vision','vision_mask','description','description_available')
 def predict(dataset,label):
  result=[];loader=DataLoader(dataset,batch_size=4,shuffle=False,num_workers=0,collate_fn=collate_batch)
  with torch.no_grad():
   for bi,b in enumerate(loader):
    x={k:b[k].to('cuda:0')for k in allowed};p=model(x)['prediction'].detach().cpu().float().numpy()
    assert np.isfinite(p).all()
    for i,idvalue in enumerate(b['ids']):
     result.append(dict(id=str(idvalue),source_id=str(idvalue).split('$_$')[0],index=int(b['indices'][i]),prediction=float(p[i]),description_fallback=not bool(b['description_available'][i].any())))
    if bi%25==0 or len(result)==len(dataset):event('prediction_progress',stage=label,preset=a.preset,seed=a.seed,rows_done=len(result),N=len(dataset))
  return result
 va=CachedDataset(reg['assets']['cache'],'valid','MOSI')
 transform=full_valid_transform_check(reg['assets'],reg['assets']['cache'])
 vr=predict(va,'valid')
 with Path(j['valid_predictions']).open(encoding='utf-8-sig',newline='')as f:old=list(csv.DictReader(f))
 assert [r['id']for r in vr]==[r['id']for r in old]
 gap=max(abs(r['prediction']-float(o['prediction']))for r,o in zip(vr,old))
 assert gap<=1e-6,('VALID replay differs',gap)
 csvwrite(out/'valid_replay_predictions.csv',vr)
 write(out/'VALID_REPLAY.json',dict(status='passed',N=229,max_abs_prediction_gap=gap,full_transform=transform,registration_SHA256=rh,labels_passed_to_model=False))
 # Only after exact input and numerical replay gate; no TEST labels here.
 ds=InferenceFeatures(reg['assets'],'test')
 tr=predict(ds,'test');assert len(tr)==686 and len({r['id']for r in tr})==686
 after=state_sha(model.state_dict());assert before==after
 csvwrite(out/'predictions.csv',tr)
 report=dict(status='inference_completed_labels_not_materialized',preset=a.preset,seed=a.seed,N=686,checkpoint_SHA256=j['checkpoint_SHA256'],full_state_SHA256=before,state_after_SHA256=after,selected_epoch=j['selected_epoch'],epochs_trained=j['epochs_trained'],registration_SHA256=rh,predictions_SHA256=sha(out/'predictions.csv'),VALID_replay_max_gap=gap,TEST_inputs_used=True,TEST_labels_materialized=False,training_performed=False,labels_passed_to_model=False,model_selection_performed=False,batch_size=4,precision='FP32; TF32 off',scope_policy=scope,seconds=time.perf_counter()-start,peak_GPU_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
 write(out/'INFERENCE_COMPLETE.json',report);event('inference_completed',**report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--preset',choices=['lower_head','last12_blocks'],required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
 try:main(a)
 except Exception as e:
  d=ROOT/'runs'/(a.preset+'_seed'+str(a.seed));d.mkdir(parents=True,exist_ok=True);write(d/'INFERENCE_FAILED.json',dict(error=repr(e),traceback=traceback.format_exc(),training_performed=False));raise
