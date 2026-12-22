"""Actual Torch1.9 normal-entry CPU loop QA with RANDOM BERT/SYNTHETIC data.

No research scores are retained.  The synthetic resources are deliberately
constructed inside TEMP_OUTPUTS_NOT_RESEARCH and cannot pass formal preflight.
Run using the existing Python3.8/Torch1.9 CPU QA environment.  Production source
is not modified; a test-only metadata writer labels every JSON artifact.
"""
import argparse,contextlib,csv,gzip,hashlib,io,json,os,shutil,sys,time,traceback,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'QA/TEMP_OUTPUTS_NOT_RESEARCH'
os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.path.insert(0,str(ROOT/'code'))
import numpy as np
import torch
from transformers import BertConfig,BertModel
import train
import resources

SCOPE='SYNTHETIC_QA_NOT_RESEARCH: random local BertModel, short synthetic arrays with full-count headers; CPU training-entry/reload/export test only'

def inside(path):
 p=Path(path).resolve();base=BASE.resolve()
 if p==base:raise RuntimeError('Refuse removal of the common QA parent')
 try:p.relative_to(base)
 except ValueError:raise RuntimeError('QA target is outside its registered F-drive parent: '+str(p))
 return p

def fixture(folder):
 rng=np.random.RandomState(20261217);cache=folder/'cache';bert=folder/'random_bert_NOT_PRETRAINED'
 cache.mkdir();bert.mkdir()
 torch.manual_seed(31017)
 cfg=BertConfig(vocab_size=128,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,intermediate_size=64,max_position_embeddings=32,hidden_dropout_prob=.1,attention_probs_dropout_prob=.1)
 BertModel(cfg).save_pretrained(str(bert),safe_serialization=False)
 (bert/'vocab.txt').write_text('\n'.join('[QA_TOKEN_%d]'%i for i in range(128))+'\n',encoding='utf-8')
 for split,n in [('train',1284),('valid',229)]:
  p=cache/split;p.mkdir();tokens=rng.randint(5,95,size=(n,8)).astype(np.int64);tokens[:,0]=101;tokens[:,-1]=102
  att=np.ones((n,8),np.int64);tt=np.zeros((n,8),np.int64);text=np.stack([tokens,att,tt],axis=1)
  arrays=dict(text_bert=text,description=rng.normal(0,.5,size=(n,2,128)).astype(np.float32),description_available=np.ones((n,2),bool),audio=rng.normal(0,.5,size=(n,4,5)).astype(np.float32),vision=rng.normal(0,.5,size=(n,3,20)).astype(np.float32),audio_mask=np.ones((n,4),bool),vision_mask=np.ones((n,3),bool),y=rng.uniform(-2.5,2.5,size=n).astype(np.float32),ids=np.array(['QA_RANDOM_VIDEO_%03d$_$%05d'%(i//20,i)for i in range(n)]),raw_text=np.array(['SYNTHETIC QA ONLY']*n))
  arrays['description_available'][0,0]=False;arrays['description_available'][1,1]=False
  # Include legitimate missing inputs in a real mini-batch to exercise guards.
  arrays['audio_mask'][0]=False;arrays['audio'][0]=0;arrays['vision_mask'][1]=False;arrays['vision'][1]=0
  for key,value in arrays.items():np.save(str(p/(key+'.npy')),value,allow_pickle=False)
 manifest=dict(status='SYNTHETIC_QA_NOT_RESEARCH',dataset='MOSI',N={'train':1284,'valid':229},synthetic_QA_not_research=True,scope=SCOPE,TEST_used=False)
 resources.write(cache/'manifest.json',manifest)
 pin=resources.read(ROOT/'configs/resource_pins.json')['datasets']['MOSI']
 if resources.sha(cache/'manifest.json')==pin['cache_manifest_SHA256']:raise AssertionError('A synthetic cache must not match the pinned formal manifest')
 try:resources.audit_bert(bert,'MOSI',resources.read(ROOT/'configs/resource_pins.json'))
 except (ValueError,FileNotFoundError):bert_rejected=True
 else:raise AssertionError('Synthetic BERT unexpectedly passed official pinned asset audit')
 # This report is supplied only directly to the in-process unit test.  The
 # actual workflow always runs strict preflight before producing this status.
 report=dict(status='ready_for_real_smoke',synthetic_QA_not_research=True,scope=SCOPE,TEST_used=False,datasets={'MOSI':dict(cache={'path':str(cache)},bert={'directory':str(bert),'files_SHA256':{p.name:resources.sha(p)for p in bert.iterdir()if p.is_file()} })})
 rp=folder/'SYNTHETIC_RESOURCES_DO_NOT_USE_FOR_RESEARCH.json';resources.write(rp,report)
 return rp,bert_rejected

def main():
 if sys.version_info[:2]!=(3,8) or not torch.__version__.startswith('1.9.'):raise RuntimeError('Use genuine Python3.8/Torch1.9 for this compatibility QA')
 BASE.mkdir(parents=True,exist_ok=True);folder=inside(BASE/('cpu_loop_'+uuid.uuid4().hex[:12]));folder.mkdir()
 outreport=ROOT/'QA/TRAIN_LOOP_CPU_QA.json';log=io.StringIO();t0=time.perf_counter();details=[];status='failed';error=None
 source_files=['code/train.py','code/common.py','code/modality_model.py','code/data_cache.py','original/code/model.py','original/code/receiver_complete.py','original/code/checkpoint_io.py']
 source_before={rel:resources.sha(ROOT/rel)for rel in source_files}
 original_write,original_event=train.write,train.event
 def marked_write(path,value):
  if isinstance(value,dict) and Path(path).name in ('config.json','SMOKE_COMPLETE.json','initial_state.json','FAILED.json'):value.update(synthetic_QA_not_research=True,QA_scope=SCOPE)
  return original_write(path,value)
 def labelled_event(name,**kw):
  # Retain only execution progress; synthetic MAE/Corr/loss are not published.
  keep={k:kw[k]for k in ['job_id','dataset','arm','seed','epoch','batch','batches']if k in kw}
  print('[SYNTHETIC_QA_NOT_RESEARCH]',name,json.dumps(keep,sort_keys=True))
 try:
  rp,rejected=fixture(folder)
  train.write,train.event=marked_write,labelled_event
  for arm in train.ARMS:
   path=inside(folder/'runs'/arm);start=time.perf_counter()
   args=train.parser().parse_args(['--resources',str(rp),'--dataset','MOSI','--arm',arm,'--seed','2026','--job-id','SYNTHETIC_QA__'+arm,'--output',str(path),'--device','cpu','--smoke','--cpu-threads','1'])
   with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):train.main(args)
   marker=resources.read(path/'SMOKE_COMPLETE.json');config=resources.read(path/'config.json');init=resources.read(path/'initial_state.json');gradient=resources.read(path/'first_gradient.json');checks=resources.read(path/'first_batch_path_check.json')
   assert marker['status']=='smoke_passed'and marker['smoke']and marker['TEST_used']is False and marker['synthetic_QA_not_research']
   assert config['synthetic_QA_not_research']and config['QA_scope']==SCOPE
   assert marker['selected_reload_MAE_gap']<=1e-6 and marker['selected_reload_prediction_max_gap']<=1e-6
   assert all(checks.values())and checks['head_input320']and checks['head_hidden77']
   assert all(x['finite']for x in gradient.values())
   if arm=='without_T':assert gradient['bert.']['absolute_sum']==0 and not gradient['bert.']['expected_active']
   assert gradient['blackbox.']['absolute_sum']>0
   epoch_files=list((path/'epochs').glob('valid_epoch_*.csv.gz'));assert len(epoch_files)==1
   with gzip.open(str(epoch_files[0]),'rt',encoding='utf-8')as f:assert len(list(csv.DictReader(f)))==8
   for key in ['train_predictions.csv','valid_predictions.csv']:
    with (path/key).open(encoding='utf-8')as f:assert len(list(csv.DictReader(f)))==8
   with np.load(str(path/'valid_representations.npz'),allow_pickle=False)as z:assert z['z320'].shape==(8,320)and z['hidden77'].shape==(8,77)
   # Check the saved checkpoint was also marked by the test-only metadata adapter.
   cp=torch.load(str(path/'best.pt'),map_location='cpu');assert cp['config']['synthetic_QA_not_research']
   details.append(dict(arm=arm,smoke_marker=True,finite_gradients=True,masked_slot_checks=True,no_T_inactive_BERT_gradient_allowed=(arm!='without_T'or gradient['bert.']['absolute_sum']==0),head_320_to_77=True,selected_reload_MAE_gap_ok=True,selected_reload_per_example_gap_ok=True,one_epoch_VALID_gzip=True,TRAIN_VALID_CSV_export=True,representations_export=True,metadata_SYNTHETIC_marked=True,initial_SHA=init['initial_state_SHA256'],parameters=init['parameters'],seconds=time.perf_counter()-start))
  assert len({x['initial_SHA']for x in details})==1
  assert len({json.dumps(x['parameters'],sort_keys=True)for x in details})==1
  assert len(details)==4
  status='passed'
 except Exception as e:
  error=repr(e);log.write('\nSYNTHETIC QA ERROR\n'+traceback.format_exc())
 finally:
  train.write,train.event=original_write,original_event
  (ROOT/'QA/TRAIN_LOOP_CPU_QA.log').write_text(SCOPE+'\n'+log.getvalue(),encoding='utf-8')
  # Delete only this test's own fully resolved subtree, after verifying scope.
  cleanup_target=inside(folder)
  shutil.rmtree(str(cleanup_target))
  source_after={rel:resources.sha(ROOT/rel)for rel in source_files}
  if source_after!=source_before:status='failed';error='Production source changed during the QA run'
  report=dict(status=status,tested_sources_SHA256=source_after,production_source_stable_during_QA=source_after==source_before,scope=SCOPE,python=sys.version.split()[0],torch=torch.__version__,transformers=__import__('transformers').__version__,numpy=np.__version__,genuine_normal_training_entry=True,real_BertModel_save_load=True,random_BERT_shape={'vocab':128,'hidden':32,'layers':2,'heads':4,'FF':64},full_count_headers={'train':1284,'valid':229},actual_QA_subset_per_arm={'train':8,'valid':8},arms_exercised=len(details),all_initial_SHA_equal=len({x['initial_SHA']for x in details})==1 if details else False,all_parameter_counts_equal=len({json.dumps(x['parameters'],sort_keys=True)for x in details})==1 if details else False,synthetic_BERT_rejected_by_formal_preflight_pins=rejected if 'rejected'in locals()else None,details=details,total_seconds=time.perf_counter()-t0,error=error,fixture_removed=True,fixture_parent=str(BASE),research_training_performed=False,real_dataset_or_pretrained_weights_used=False,TEST_used=False)
  resources.write(outreport,report);print(json.dumps({'status':status,'arms':len(details),'seconds':report['total_seconds'],'report':str(outreport),'error':error},ensure_ascii=False))
 if status!='passed':raise RuntimeError('Training-loop QA failed; see '+str(outreport))
if __name__=='__main__':main()
